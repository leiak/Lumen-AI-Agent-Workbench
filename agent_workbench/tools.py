"""工具注册表：name -> callable 分发、输入校验、类型化结果。

关键约定：`ToolRegistry.call()` **永不抛异常**。未知工具、参数校验失败、
工具内部异常，一律变成 `is_error=True` 的 ToolResult，失败文本完整保留——
模型必须看到失败文本才能纠正。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .messages import ToolResult

# ---------------------------------------------------------------------------
# 2. 工具注册表
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Tool:
    """一个可注册的工具：名字、描述、输入 schema、可调用对象。"""

    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[[dict[str, Any]], Any]
    destructive: bool = False  # 破坏性工具需要人在环确认
    # trusted=True 表示这个工具返回的是**本地开发者自带的静态资产**（例如 skill 文件），
    # 信任级别等同于系统提示；默认 False，即工具返回值一律是不可信数据。
    trusted: bool = False
    # 命中注入护栏时怎么办（见 ADR-0017）：
    #   "stop"（默认）—— 停止循环。这是对**第三方内容**的默认口径。
    #   "warn"        —— 只警告、不停机。给「用户自己的工作区文件」用：
    #                    仓库自己的文档与源码里合法地引用着注入样例，
    #                    硬停会让「分析这个项目」根本跑不完。
    # 注意：warn 只影响**要不要停机**，不影响内容被标成不可信数据。
    guardrail_policy: str = "stop"
    # pure=True 表示「同样的参数再调一次，结果一模一样」——
    # 读文件、列目录、搜内容都属于这一类。
    #
    # 为什么要单独标出来：上下文窗口小的时候，模型很容易把同一件事
    # 反复做（`list_dir` → `read_file README` → `list_dir` → ……）。
    # 每一遍都把同样的内容再塞进上下文，窗口就满了，
    # 模型连自己做过什么都看不见了（见 ADR-0023）。
    #
    # **纯工具不等于无害工具**：破坏性与否看 `destructive`，
    # 这里说的是「结果可复现」。
    pure: bool = False
    # digest：把这次工具结果压成**一行**结构摘要，harness 把它钉在请求的尾巴上
    # （见 ADR-0026）。可选——不给就没有这一行。
    #
    # 为什么需要它：窗口一紧，服务端从开头砍（保尾），
    # 「这个仓库里有哪些文件」这种**地图性质**的信息最先被砍掉，
    # 于是模型在最后一轮开始凭空断言「项目里没有测试文件」——
    # 它不是没读过，是读过了但已经忘了。
    #
    # 摘要要短、要**只有结构**（路径、条目名、行数），
    # 不要塞大段正文——正文已经在观测里了，索引是给被砍掉时留底的。
    digest: Callable[[dict[str, Any], str], str] | None = None

    def to_anthropic_spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }

    def to_openai_spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


# ---------------------------------------------------------------------------
# 工具定义的瘦身（窗口紧的时候用）
# ---------------------------------------------------------------------------

#: 一句话说明最多留多少字符。
_COMPACT_DESC_LIMIT = 80


def _first_sentence(text: str, limit: int = _COMPACT_DESC_LIMIT) -> str:
    """取第一句话——工具说明通常第一句就是「它是干什么的」。

    找不到句号就按长度截断。
    """
    stripped = " ".join(text.split())
    if not stripped:
        return ""
    for mark in ("。", ". ", "；", ";"):
        index = stripped.find(mark)
        if 0 < index <= limit:
            return stripped[: index + (1 if mark == "。" else 0)].strip()
    return stripped if len(stripped) <= limit else stripped[:limit] + "…"


def _strip_descriptions(node: Any) -> Any:
    """把 schema 里的 ``description`` 去掉（属性名与类型留着）。

    **为什么**：参数说明是**给人看的**，模型照着类型填就行；
    而窗口小的时候，这些字每一个都要从内容里扣。
    """
    if isinstance(node, dict):
        return {k: _strip_descriptions(v) for k, v in node.items() if k != "description"}
    if isinstance(node, list):
        return [_strip_descriptions(v) for v in node]
    return node


def compact_tool_specs(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把工具定义压小：说明只留第一句，schema 里的属性说明去掉。

    **为什么这件事重要**：小窗口里，工具定义是**纯开销**——
    实测 10 个工具的完整定义要 2100 token，比读一份源码还多。
    模型能看见什么工具**不能删**（删了它就少一种能力），
    但每个工具**说多少字**可以商量：
    名字、参数名、参数类型留着（模型要照着填），
    说明文字砍到一句话。

    **两种 wire 形状都认**：Anthropic 的 ``input_schema``、
    OpenAI 的 ``function.parameters``。

    形状**不能变**：只动文字，不动结构——
    模型填参数靠的是 schema，不是说明有多长。
    """
    out: list[dict[str, Any]] = []
    for spec in specs:
        item = dict(spec)
        fn = item.get("function")
        if isinstance(fn, dict):  # OpenAI 形状
            item["function"] = {
                **fn,
                "description": _first_sentence(str(fn.get("description", ""))),
                "parameters": _strip_descriptions(fn.get("parameters", {})),
            }
        else:  # Anthropic 形状
            item["description"] = _first_sentence(str(item.get("description", "")))
            item["input_schema"] = _strip_descriptions(item.get("input_schema", {}))
        out.append(item)
    return out


class ToolValidationError(Exception):
    """输入校验失败。会被转成观察字符串，不会抛到循环外。"""


class ToolRegistry:
    """name -> callable 分发 + 输入校验 + 类型化结果。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._overview: Callable[[], str] | None = None
        self._unread_hint: Callable[[set[str]], str] | None = None

    def set_unread_hint(self, fn: Callable[[set[str]], str]) -> None:
        """登记一个「还没读过的文件」的来源（可选）。

        **为什么有这个东西**：模型卡在同一个调用上反复打转时，
        光说「换个文件看看」是不够的——它不知道换哪个。
        这个钩子让它能拿到**具体的文件名**，
        于是「别重复」变成「读这个」。

        入参是**已经读过的路径集合**，返回一句话（可能带行数）。
        """
        self._unread_hint = fn

    def unread_hint(self, read_paths: set[str]) -> str:
        """推荐一个还没读过的文件；没有就返回空串。"""
        if self._unread_hint is None:
            return ""
        try:
            return self._unread_hint(read_paths)
        except Exception:  # noqa: BLE001 - 推荐失败不该让整次运行挂掉
            return ""

    def set_overview(self, fn: Callable[[], str]) -> None:
        """登记一个「工作区概览」的来源（可选）。

        **为什么有这个东西**：窗口小的时候，模型要花三四轮
        ``list_dir`` / ``grep`` 才能摸清项目长什么样，
        而这几轮的观察加起来**比概览本身还贵**。
        概览是一段**数据**（不是指令），钉在请求的尾巴上——
        尾巴上的东西能活过服务端的截断（见 ADR-0029）。

        概览算不出来时返回空串就好——**概览失败不该让一次运行失败**。
        """

        self._overview = fn

    def overview(self) -> str:
        """工作区概览（一行紧凑文本）；没登记就返回空串。"""
        if self._overview is None:
            return ""
        try:
            return self._overview()
        except Exception:  # noqa: BLE001 - 概览失败不该让整次运行挂掉
            return ""

    def register(self, tool: Tool, *, replace: bool = False) -> Tool:
        """注册一个工具。默认不允许重名；``replace=True`` 时覆盖同名工具。"""
        if tool.name in self._tools and not replace:
            raise ValueError(f"工具名重复: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def tool(
        self,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        destructive: bool = False,
        trusted: bool = False,
        guardrail_policy: str = "stop",
        pure: bool = False,
        digest: Callable[[dict[str, Any], str], str] | None = None,
    ) -> Callable[[Callable[[dict[str, Any]], Any]], Callable[[dict[str, Any]], Any]]:
        """装饰器形式注册工具。"""

        def deco(fn: Callable[[dict[str, Any]], Any]):
            self.register(
                Tool(
                    name,
                    description,
                    input_schema,
                    fn,
                    destructive,
                    trusted,
                    guardrail_policy,
                    pure,
                    digest,
                )
            )
            return fn

        return deco

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def anthropic_specs(self) -> list[dict[str, Any]]:
        return [t.to_anthropic_spec() for t in self._tools.values()]

    def openai_specs(self) -> list[dict[str, Any]]:
        return [t.to_openai_spec() for t in self._tools.values()]

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        """分发一次工具调用。

        契约：**永不抛出**。未知工具、参数校验失败、工具内部异常，
        全部变成 `is_error=True` 的观察字符串，模型必须看到失败文本才能纠正。
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                tool_use_id="",
                name=name,
                content=f"工具错误：不存在名为 {name!r} 的工具。可用工具：{', '.join(self.names())}。",
                is_error=True,
            )

        try:
            validate_schema(args, tool.input_schema)
        except ToolValidationError as exc:
            return ToolResult(
                tool_use_id="",
                name=name,
                content=(
                    f"工具错误：参数校验失败（{exc}）。"
                    f"该工具要求 schema: {json.dumps(tool.input_schema, ensure_ascii=False)}"
                ),
                is_error=True,
            )

        try:
            value = tool.fn(args)
        except Exception as exc:  # noqa: BLE001 - 故意兜住一切
            return ToolResult(
                tool_use_id="",
                name=name,
                content=f"工具错误：{type(exc).__name__}: {exc}",
                is_error=True,
            )

        content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        return ToolResult(tool_use_id="", name=name, content=content, is_error=False, data=value)


# -- 最小 JSON Schema 校验器（只覆盖实际用到的关键字） ----------------------

_TYPE_MAP: dict[str, Any] = {
    "string": str,
    "number": (int, float),
    "integer": int,
    "boolean": bool,
    "object": dict,
    "array": list,
    "null": type(None),
}


def validate_schema(value: Any, schema: dict[str, Any], path: str = "参数") -> None:
    """校验 value 是否满足 schema；失败抛 ToolValidationError。"""
    expected = schema.get("type")
    if expected:
        types = _TYPE_MAP.get(expected)
        if types is None:
            raise ToolValidationError(f"{path}: 不支持的 schema 类型 {expected!r}")
        # bool 是 int 的子类，这里要排除掉
        if expected in ("number", "integer") and isinstance(value, bool):
            raise ToolValidationError(f"{path}: 期望 {expected}，实际是 boolean")
        if not isinstance(value, types):
            raise ToolValidationError(f"{path}: 期望 {expected}，实际是 {type(value).__name__}")

    if "enum" in schema and value not in schema["enum"]:
        raise ToolValidationError(f"{path}: 取值必须是 {schema['enum']} 之一，实际是 {value!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ToolValidationError(f"{path}: 不得小于 {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ToolValidationError(f"{path}: 不得大于 {schema['maximum']}")

    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise ToolValidationError(f"{path}.{key}: 缺少必填字段")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    raise ToolValidationError(f"{path}.{key}: 不在 schema 允许的字段中")
        for key, sub in props.items():
            if key in value:
                validate_schema(value[key], sub, f"{path}.{key}")

    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            validate_schema(item, schema["items"], f"{path}[{i}]")
