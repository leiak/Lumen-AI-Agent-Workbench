"""本地 skill 库：把 markdown 技能文件变成模型可调用的工具。

**与 Claude Code 的做法一致**（参见 Claude Agent SDK / Claude Code 的 Skill 工具）：

1. harness 扫描 skill 目录，读出每个 skill 的 ``name`` 与 ``description``，
   写进「skill 工具」的描述里——模型因此知道**有哪些技能可用、各自干什么**；
2. 模型调用 ``skill("pdf-extract")`` 时，harness 这才去读对应的 SKILL.md
   正文，把正文作为观察回灌给模型。技能是**懒加载**的：没被调用就不占上下文。

skill 文件有两种形态，都支持::

    skills/
      pdf-extract/
        SKILL.md      # 目录形态：名字取目录名（除非 frontmatter 里写了 name）
      sql-review.md   # 单文件形态：名字取文件名

SKILL.md 的开头可以带一段 frontmatter（只解析 ``key: value`` 这种最简形式，
不引入 yaml 依赖）::

    ---
    name: pdf-extract
    description: 从 PDF 中抽取文本与表格
    ---

    # 正文……

没有 frontmatter 时，退化成「取第一个一级标题当名字、其后第一段当描述」。

**信任边界**：skill 正文是本地、开发者自己写的静态资产，信任级别等同于系统提示，
所以它回灌时标 ``trust="trusted"``——这跟工具返回值（外部数据，``trust="untrusted"``）
是两回事。代价是：**别把抓取来的内容直接粘进 SKILL.md**，那部分仍是不可信数据。
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .tools import Tool, ToolRegistry

# frontmatter：文件开头被 --- 夹住的一段 key: value
_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n?(.*)\Z", re.S)
_HEADING_RE = re.compile(r"^#{1,3}\s+(.*\S)\s*$", re.M)

# skill 自带工具模块的文件名
_BUNDLED_TOOLS_FILENAME = "tools.py"


class SkillLoadError(RuntimeError):
    """skill 自带工具模块加载失败（配置错误，要立刻看见，不静默跳过）。"""


def _import_module(path: Path) -> Any:
    """按文件路径 import 一个 Python 模块（不依赖 sys.path）。"""
    module_name = "agent_workbench_skill_tools_" + re.sub(r"\W+", "_", str(path))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise SkillLoadError(f"无法加载自带工具模块：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - 转成配置错误
        raise SkillLoadError(
            f"自带工具模块 {path} 导入失败：{type(exc).__name__}: {exc}"
        ) from exc
    return module


@dataclass
class Skill:
    """一个技能：名字、描述、正文（懒加载）、来源路径、可选的自带工具模块。"""

    name: str
    description: str
    path: Path
    _body: str | None = field(default=None, repr=False, compare=False)
    # 自带工具的模块路径（skills/<name>/tools.py 或 <name>.tools.py）
    tools_path: Path | None = None
    # 这个 skill 实际注册进去的工具名（挂载后填充）
    bundled_tools: list[str] = field(default_factory=list, compare=False)

    def body(self) -> str:
        """读取正文。第一次调用时才真的读文件。"""
        if self._body is None:
            _, body = parse_skill_file(self.path.read_text(encoding="utf-8"))
            self._body = body.strip()
        return self._body

    def render(self, args: str | None = None) -> str:
        """渲染成回灌给模型的观察文本。"""
        try:
            rel = self.path.relative_to(self.path.parent.parent)
        except ValueError:  # pragma: no cover - 路径异常时的兜底
            rel = self.path
        parts = [
            f'<skill name="{self.name}" source="{rel}">',
            self.body(),
        ]
        if self.bundled_tools:
            parts.append(
                "<skill_tools>本技能自带的工具："
                + "、".join(self.bundled_tools)
                + "（它们已经出现在你的工具列表里，直接调用即可）</skill_tools>"
            )
        if args:
            parts.append("<skill_arguments>")
            parts.append(args.strip())
            parts.append("</skill_arguments>")
        parts.append("</skill>")
        parts.append("（以上是本地 skill 文件的正文，请按其中的步骤执行。）")
        return "\n".join(parts)


def parse_skill_file(text: str) -> tuple[dict[str, str], str]:
    """拆出 frontmatter 与正文。frontmatter 只支持 `key: value`。"""
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text.strip()
    meta: dict[str, str] = {}
    for raw in m.group(1).splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            meta[key] = value
    return meta, m.group(2).strip()


def derive_name_and_description(path: Path, meta: dict[str, str], body: str) -> tuple[str, str]:
    """frontmatter 优先；没有就从标题与首段推导。"""
    name = meta.get("name", "").strip()
    if not name:
        if path.name.lower() == "skill.md":
            name = path.parent.name
        else:
            name = path.stem
    description = meta.get("description", "").strip()
    if not description:
        heading = _HEADING_RE.search(body)
        if heading:
            description = heading.group(1).strip()
        else:
            first = next((ln.strip() for ln in body.splitlines() if ln.strip()), "")
            description = first[:120]
    return name, description


def default_skills_root() -> Path:
    """默认的 skill 目录：`code/skills/`（与 main.py 同级）。"""
    return Path(__file__).resolve().parent.parent / "skills"


class SkillRegistry:
    """扫描并索引本地 skill 文件。

    用法::

        skills = SkillRegistry()              # 默认扫 code/skills/
        skills = SkillRegistry("/path/to/skills")
        registry = ToolRegistry()
        skills.as_tool(registry)              # 把 skill 变成一个可调用的工具
    """

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self.root = Path(root) if root is not None else default_skills_root()
        self._skills: dict[str, Skill] | None = None

    # -- 发现 ---------------------------------------------------------------

    def discover(self, force: bool = False) -> dict[str, Skill]:
        """扫描目录，返回 {名字: Skill}。结果会缓存。"""
        if self._skills is not None and not force:
            return self._skills
        found: dict[str, Skill] = {}
        root = self.root
        if root.is_dir():
            for path in sorted(root.glob("*.md")):
                if path.name.lower() in {"readme.md", "index.md"}:
                    continue
                skill = self._load(path)
                if skill:
                    found.setdefault(skill.name, skill)
            for path in sorted(root.glob("*/SKILL.md")):
                skill = self._load(path)
                if skill:
                    found.setdefault(skill.name, skill)
        self._skills = found
        return found

    def _load(self, path: Path) -> Skill | None:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return None
        meta, body = parse_skill_file(text)
        name, description = derive_name_and_description(path, meta, body)
        if not name:
            return None
        return Skill(
            name=name,
            description=description,
            path=path,
            _body=body.strip() or None,
            tools_path=self._find_tools_module(path),
        )

    @staticmethod
    def _find_tools_module(path: Path) -> Path | None:
        """找 skill 自带的工具模块。

        两种形态::

            skills/pdf-extract/SKILL.md   ->  skills/pdf-extract/tools.py
            skills/sql-review.md          ->  skills/sql-review.tools.py
        """
        candidates = []
        if path.name.lower() == "skill.md":
            candidates.append(path.parent / _BUNDLED_TOOLS_FILENAME)
        else:
            candidates.append(path.parent / f"{path.stem}.tools.py")
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None

    # -- 自带工具 -----------------------------------------------------------

    def mount_tools(self, registry: ToolRegistry) -> list[Tool]:
        """把各 skill 自带的工具注册进 ``registry``。

        约定：skill 目录里的 ``tools.py`` 暴露一个 ``register(registry)`` 函数，
        在里面用 ``registry.tool(...)`` 注册工具。harness 负责 import 它并调用。

        **信任级别**：这个模块是**本地开发者自带的代码**，和 SKILL.md 同信任级别
        （导入时它会真的执行代码——所以只安装可信来源的 skill）。
        但它**返回的数据**另说：抓网页回来的数字仍是外部数据，工具默认
        ``trusted=False``，观察会标成 ``trust="untrusted"``。代码可信 ≠ 数据可信。

        模块加载失败会抛 :class:`SkillLoadError`（不静默跳过）——配置错了要立刻看见。
        """
        mounted: list[Tool] = []
        for name, skill in sorted(self.discover().items()):
            if skill.tools_path is None:
                continue
            module = _import_module(skill.tools_path)
            register = getattr(module, "register", None)
            if register is None or not callable(register):
                raise SkillLoadError(
                    f"{skill.tools_path} 里没有 register(registry) 函数，"
                    "自带工具模块必须暴露它"
                )
            before = set(registry.names())
            try:
                register(registry)
            except Exception as exc:  # noqa: BLE001 - 转成配置错误
                raise SkillLoadError(
                    f"skill {name!r} 的自带工具注册失败：{type(exc).__name__}: {exc}"
                ) from exc
            new_tools: list[Tool] = []
            for tool_name in registry.names():
                if tool_name in before:
                    continue
                tool = registry.get(tool_name)
                if tool is not None:
                    new_tools.append(tool)
            skill.bundled_tools = [t.name for t in new_tools]
            # 给自带工具的描述补一句「这是哪个 skill 提供的」，
            # 模型在工具列表里就能知道该按哪份说明使用它。
            for tool in new_tools:
                annotated = replace(
                    tool,
                    description=(
                        f"{tool.description}\n"
                        f"（该工具由 skill「{name}」提供，完整流程见 skill({name!r})）"
                    ),
                )
                registry.register(annotated, replace=True)
            mounted.extend(new_tools)
        return mounted

    # -- 查询 ---------------------------------------------------------------

    def get(self, name: str) -> Skill | None:
        return self.discover().get(self._normalize(name))

    def names(self) -> list[str]:
        return sorted(self.discover())

    def catalog(self) -> str:
        """给模型看的技能清单（写进工具描述里）。"""
        skills = self.discover()
        if not skills:
            return ""
        lines = []
        for name, skill in sorted(skills.items()):
            suffix = ""
            if skill.bundled_tools:
                suffix = "（自带工具：" + "、".join(skill.bundled_tools) + "）"
            lines.append(f"- {name}：{skill.description}{suffix}")
        return "\n".join(lines)

    @staticmethod
    def _normalize(name: str) -> str:
        return name.strip().lower().replace("_", "-")

    # -- 变成工具 -----------------------------------------------------------

    def as_tool(
        self,
        registry: ToolRegistry,
        tool_name: str = "skill",
        *,
        mount_bundled: bool = True,
    ) -> Tool | None:
        """把 skill 库注册成一个可调用的工具。

        工具描述里带上技能清单，模型才知道有哪些技能、什么时候该用。
        ``mount_bundled=True``（默认）时，先把各 skill 自带的工具注册进同一个
        registry——这样它们和 skill 一起出现在模型的工具列表里。
        找不到目录或没有技能时返回 None（调用方可以跳过）。
        """
        if mount_bundled:
            self.mount_tools(registry)
        catalog = self.catalog()
        if not catalog:
            return None

        description = (
            "调用一个本地技能（skill）：把该技能的操作说明读出来，按说明执行。"
            "可用技能：\n" + catalog
        )

        schema = {
            "type": "object",
            "properties": {
                "skill": {"type": "string", "description": "技能名，取自上面的清单"},
                "args": {"type": "string", "description": "传给该技能的参数（可选）"},
            },
            "required": ["skill"],
            "additionalProperties": False,
        }

        skills = self

        @registry.tool(tool_name, description, schema, trusted=True)
        def skill_tool(args: dict[str, Any]) -> str:
            requested = args["skill"]
            skill = skills.get(requested)
            if skill is None:
                # 抛出去由 ToolRegistry 捕获成一条**非空**的错误观察，
                # 模型看到「没有这个 skill + 可用清单」才能改对。
                raise KeyError(
                    f"没有名为 {requested!r} 的 skill；可用技能：{', '.join(skills.names()) or '（无）'}"
                )
            return skill.render(args.get("args"))

        return registry.get(tool_name)


def register_skill_tool(
    registry: ToolRegistry,
    root: str | os.PathLike[str] | None = None,
    tool_name: str = "skill",
    *,
    mount_bundled: bool = True,
) -> Tool | None:
    """便捷函数：扫目录 -> 注册成工具。返回 None 表示没有可用的 skill。"""
    return SkillRegistry(root).as_tool(
        registry, tool_name=tool_name, mount_bundled=mount_bundled
    )


__all__ = [
    "Skill",
    "SkillLoadError",
    "SkillRegistry",
    "default_skills_root",
    "derive_name_and_description",
    "parse_skill_file",
    "register_skill_tool",
]
