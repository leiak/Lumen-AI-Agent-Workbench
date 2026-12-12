"""消息缓冲区：厂商中立的类型化表示 + 显式的厂商 schema 转换层。

内部表示对所有厂商统一（角色 user/assistant/tool/final），对外通过
`to_anthropic_messages()` / `to_openai_messages()` 两个**显式**方法转换。
绝不存在"默认转换"——混用厂商时必须由调用方明确选择。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

# ---------------------------------------------------------------------------
# 1. 消息缓冲区：类型化内部表示 + 显式的厂商 schema 转换层
# ---------------------------------------------------------------------------

ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_TOOL = "tool"
ROLE_FINAL = "final"

#: 助手这一轮**一个字都没说**的时候，序列里放的那句话。
#:
#: 不能是空的：Anthropic 不收空的 text 块，OpenAI 也不收
#: 「既没有内容也没有工具调用」的 assistant 消息。
#: 但这一轮又不能悄悄丢掉——模型得知道**自己没说话**，
#: 才能在下一轮把正文补上（见 ADR-0037）。
EMPTY_ASSISTANT_PLACEHOLDER = "（这一轮没有正文）"
ROLES = (ROLE_USER, ROLE_ASSISTANT, ROLE_TOOL, ROLE_FINAL)


@dataclass(frozen=True)
class ToolCall:
    """模型请求的一次工具调用。

    raw_arguments / parse_error 用于承载“厂商返回的参数不是合法 JSON”这种
    真实存在的失败（DeepSeek 等模型的 tool_calls.arguments 是字符串，
    偶发空串或非法 JSON）。此时 input 为空，parse_error 记录原因，
    循环会把它变成一条错误观察，而不是让 json.loads 崩掉整个循环。
    """

    id: str
    name: str
    input: dict[str, Any]
    raw_arguments: str = ""
    parse_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "input": dict(self.input),
            "raw_arguments": self.raw_arguments,
            "parse_error": self.parse_error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(
            id=data["id"],
            name=data["name"],
            input=dict(data.get("input") or {}),
            raw_arguments=data.get("raw_arguments", ""),
            parse_error=data.get("parse_error"),
        )


@dataclass(frozen=True)
class ToolResult:
    """一次工具执行的结果。失败时 is_error=True，且 content 保留失败文本。"""

    tool_use_id: str
    name: str
    content: str
    is_error: bool = False
    data: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_use_id": self.tool_use_id,
            "name": self.name,
            "content": self.content,
            "is_error": self.is_error,
            # data 拷贝一份：序列化结果是**快照**，不该和原对象共享引用
            "data": dict(self.data) if isinstance(self.data, dict) else self.data,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolResult":
        # is_error 必须是**真正的布尔**。
        # bool("false") 是 True——一条失败观察会在恢复后显示成成功，
        # 轨迹就开始撒谎了。坏数据要立刻炸，不要静默降级。
        is_error = data.get("is_error", False)
        if not isinstance(is_error, bool):
            raise ValueError(f"is_error 必须是布尔，得到 {is_error!r}")
        return cls(
            tool_use_id=data["tool_use_id"],
            name=data["name"],
            content=data["content"],
            is_error=is_error,
            data=data.get("data"),
        )


@dataclass
class Message:
    """消息缓冲区中的一条消息。

    role:
      user      —— 用户指令（唯一携带授权的通道）
      assistant —— 模型回合，可能含 thinking / 文本 / tool_calls
      tool      —— 一个回合里所有工具调用的观测结果（Anthropic 线上是 user 角色的 tool_result 块）
      final     —— 最终答案
    """

    role: str
    content: str = ""
    thinking: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    raw_blocks: list[dict[str, Any]] | None = None  # 厂商原始 content 块，回放时保持原样

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "content": self.content,
            "thinking": self.thinking,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "tool_results": [tr.to_dict() for tr in self.tool_results],
            # raw_blocks 原样保留：Anthropic 的 thinking 块带签名，
            # 一旦被改写，回放时会被校验拒绝。
            # 但要**拷贝一层**——序列化结果是快照，
            # 不能和运行中的消息共享同一个 list。
            "raw_blocks": [dict(b) for b in self.raw_blocks] if self.raw_blocks is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        return cls(
            role=data["role"],
            content=data.get("content") or "",
            thinking=data.get("thinking"),
            tool_calls=[ToolCall.from_dict(d) for d in data.get("tool_calls") or []],
            tool_results=[ToolResult.from_dict(d) for d in data.get("tool_results") or []],
            # 空列表归一化成 None：`to_anthropic_messages()` 判的是
            # `is not None`，空列表会产出 Anthropic 拒绝的 `{"content": []}`。
            raw_blocks=data.get("raw_blocks") or None,
        )

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ValueError(f"未知角色: {self.role!r}（合法值: {ROLES}）")


class MessageBuffer:
    """不断增长的消息缓冲区。"""

    def __init__(self, messages: Iterable[Message] | None = None) -> None:
        self._messages: list[Message] = list(messages or [])

    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self):
        return iter(self._messages)

    def __getitem__(self, index: int) -> Message:
        return self._messages[index]

    def append(self, message: Message) -> None:
        self._messages.append(message)

    def add_user(self, text: str) -> None:
        self.append(Message(role=ROLE_USER, content=text))

    def add_assistant(
        self,
        content: str = "",
        *,
        thinking: str | None = None,
        tool_calls: Sequence[ToolCall] = (),
        raw_blocks: list[dict[str, Any]] | None = None,
    ) -> None:
        self.append(
            Message(
                role=ROLE_ASSISTANT,
                content=content,
                thinking=thinking,
                tool_calls=list(tool_calls),
                raw_blocks=raw_blocks,
            )
        )

    def add_tool_results(self, results: Sequence[ToolResult]) -> None:
        self.append(Message(role=ROLE_TOOL, tool_results=list(results)))

    def add_final(self, text: str) -> None:
        self.append(Message(role=ROLE_FINAL, content=text))

    # -- 序列化（检查点用） -----------------------------------------------

    def to_dict(self) -> list[dict[str, Any]]:
        """整个缓冲区转成可 JSON 化的列表。"""
        return [m.to_dict() for m in self._messages]

    @classmethod
    def from_dict(cls, data: Iterable[dict[str, Any]]) -> "MessageBuffer":
        """从序列化结果还原缓冲区。"""
        return cls([Message.from_dict(d) for d in data])

    # -- 厂商 schema 转换层 -------------------------------------------------
    # 两个方法都**显式**存在：跨厂商时必须由调用方明确选择，
    # 不存在“默认悄悄转换”的路径。

    def to_anthropic_messages(self) -> list[dict[str, Any]]:
        """转换为 Anthropic Messages API 的消息形状。

        Anthropic 的关键点：
          * 工具结果是 **user 角色**消息里的 `tool_result` 块；
          * `tool_result.tool_use_id` 必须与对应的 `tool_use.id` 匹配；
          * thinking 块必须原样回放（带 signature），否则会被拒绝。
        """
        out: list[dict[str, Any]] = []
        for m in self._messages:
            if m.role in (ROLE_USER, ROLE_FINAL):
                out.append({"role": "user" if m.role == ROLE_USER else "assistant",
                            "content": m.content})
            elif m.role == ROLE_ASSISTANT:
                if m.raw_blocks is not None:
                    # 原样回放厂商返回的块（thinking 签名、citations 等）
                    out.append({"role": "assistant", "content": m.raw_blocks})
                    continue
                blocks: list[dict[str, Any]] = []
                if m.thinking:
                    blocks.append({"type": "thinking", "thinking": m.thinking})
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.input})
                if not blocks:
                    # 空正文也要给一个**非空**的块：Anthropic 不收空的 text 块。
                    # 而「这一轮没有正文」这件事本身要留在序列里——
                    # 它是模型真的没说话（见 ADR-0037），
                    # 悄悄丢掉这一轮，模型会以为自己已经答过了。
                    blocks.append({"type": "text", "text": EMPTY_ASSISTANT_PLACEHOLDER})
                out.append({"role": "assistant", "content": blocks})
            elif m.role == ROLE_TOOL:
                blocks = []
                for r in m.tool_results:
                    block: dict[str, Any] = {
                        "type": "tool_result",
                        "tool_use_id": r.tool_use_id,
                        "content": r.content,
                    }
                    if r.is_error:
                        block["is_error"] = True
                    blocks.append(block)
                out.append({"role": "user", "content": blocks})
        return out

    def to_openai_messages(self) -> list[dict[str, Any]]:
        """转换为 OpenAI Chat Completions 的 function-calling 消息形状。

        注意与 Anthropic 的差异：工具结果是 **role=tool** 的独立消息，
        通过 `tool_call_id` 关联；assistant 消息用 `tool_calls` 字段而非内容块。
        """
        out: list[dict[str, Any]] = []
        for m in self._messages:
            if m.role == ROLE_USER:
                out.append({"role": "user", "content": m.content})
            elif m.role == ROLE_FINAL:
                out.append({"role": "assistant", "content": m.content})
            elif m.role == ROLE_ASSISTANT:
                msg: dict[str, Any] = {
                    "role": "assistant",
                    # 同样不能是空的：OpenAI 也不收「既没有内容也没有工具调用」
                    # 的 assistant 消息（见 ADR-0037）。
                    "content": m.content or EMPTY_ASSISTANT_PLACEHOLDER,
                }
                if m.thinking:
                    # DeepSeek 的 reasoning 模型用 reasoning_content 承载思维链；
                    # 原样回传可以保持多轮推理的连续性。
                    msg["reasoning_content"] = m.thinking
                if m.tool_calls:
                    msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.input)},
                        }
                        for tc in m.tool_calls
                    ]
                out.append(msg)
            elif m.role == ROLE_TOOL:
                for r in m.tool_results:
                    out.append({"role": "tool", "tool_call_id": r.tool_use_id, "content": r.content})
        return out
