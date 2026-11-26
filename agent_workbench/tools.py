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


class ToolValidationError(Exception):
    """输入校验失败。会被转成观察字符串，不会抛到循环外。"""


class ToolRegistry:
    """name -> callable 分发 + 输入校验 + 类型化结果。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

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
    ) -> Callable[[Callable[[dict[str, Any]], Any]], Callable[[dict[str, Any]], Any]]:
        """装饰器形式注册工具。"""

        def deco(fn: Callable[[dict[str, Any]], Any]):
            self.register(Tool(name, description, input_schema, fn, destructive, trusted))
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
