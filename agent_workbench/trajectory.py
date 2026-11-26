"""轨迹记录与 OpenTelemetry 遥测。

Trajectory 记录每个 thought / action / observation / stop，带停止原因、
轮次、累计 token，`to_dict()` 可直接落盘。
装了 OpenTelemetry 时额外发出 `invoke_agent` 与 `tool_call` 两个 span
（GenAI 语义约定属性）；没装则退化成空实现，语义不变。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

try:  # pragma: no cover - 取决于运行环境
    from opentelemetry import trace as otel_trace
except ImportError:  # pragma: no cover
    otel_trace = None  # type: ignore[assignment]

from .usage import Usage

# ---------------------------------------------------------------------------
# 3. 轨迹记录
# ---------------------------------------------------------------------------

@dataclass
class TrajectoryEvent:
    turn: int
    kind: str          # thought | action | observation | error | warning | stop
    text: str = ""
    tool: str = ""
    ok: bool = True
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "kind": self.kind,
            "text": self.text,
            "tool": self.tool,
            "ok": self.ok,
            # payload 拷贝一份：序列化结果是**快照**，不该和原事件共享引用
            **({"payload": dict(self.payload)} if self.payload else {}),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrajectoryEvent":
        """从序列化结果还原事件。

        `turn` 与 `kind` 是事件的**身份字段**，用严格取值——
        坏数据要立刻炸，而不是降级成 `None` 之后在很远的地方崩。
        `ok` 必须是真正的布尔：字符串 "false" 被 bool() 静默当成 True，
        一条失败观测会在恢复后显示成成功。

        事件本身必须是字典：不是的话抛 `ValueError`（不是 `AttributeError`），
        好让调用方那句「坏数据一律 fail-closed」的 `except Exception` 接得住，
        而且异常类型本身就说得出「是数据形状不对」。
        """
        if not isinstance(data, dict):
            raise ValueError(f"轨迹事件必须是字典，得到 {type(data).__name__}")
        ok = data.get("ok", True)
        if not isinstance(ok, bool):
            raise ValueError(f"ok 必须是布尔，得到 {ok!r}")
        return cls(
            turn=int(data["turn"]),
            kind=data["kind"],
            text=data.get("text", ""),
            tool=data.get("tool", ""),
            ok=ok,
            payload=dict(data.get("payload") or {}),
        )


class Trajectory:
    """一次运行的完整轨迹：每个思考、行动、观测和停止原因。"""

    def __init__(self) -> None:
        self.events: list[TrajectoryEvent] = []
        self.stop_reason: str | None = None
        self.final_answer: str = ""
        self.turns_used: int = 0
        self.total_tokens: int = 0
        # **分账用的用量**（输入 / 输出 / 缓存命中，按模型分开）。
        #
        # `total_tokens` 仍是权威的那一行（检查点的规矩），
        # `usage` 只负责把 token 拆开、并折算成金额（见 `usage.py`）。
        self.usage: Usage = Usage()

    def record(self, turn: int, kind: str, **kwargs: Any) -> None:
        self.events.append(TrajectoryEvent(turn=turn, kind=kind, **kwargs))

    def render(self) -> str:
        lines = []
        for e in self.events:
            if e.kind == "thought":
                lines.append(f"[turn {e.turn}] THOUGHT    {e.text}")
            elif e.kind == "action":
                lines.append(f"[turn {e.turn}] ACTION     {e.tool}({json.dumps(e.payload, ensure_ascii=False)})")
            elif e.kind == "observation":
                flag = "OK " if e.ok else "ERR"
                body = e.text.replace("\n", "\n              ")
                lines.append(f"[turn {e.turn}] OBSERVE    [{flag}] {body}")
            elif e.kind == "warning":
                lines.append(f"[turn {e.turn}] WARN       {e.text}")
            elif e.kind == "stop":
                lines.append(f"[turn {e.turn}] STOP       原因={e.text}")
            else:
                # 兜底：`error` 等未专门处理的事件类型也走这里
                lines.append(f"[turn {e.turn}] WARN  {e.kind.upper()}  {e.text}")
        lines.append("")
        lines.append(
            f"停止原因: {self.stop_reason} | 轮次: {self.turns_used} | "
            f"累计 token: {self.total_tokens}（{self.usage.token_text()}）| "
            f"{self.usage.cost_text()}"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stop_reason": self.stop_reason,
            "final_answer": self.final_answer,
            "turns_used": self.turns_used,
            "total_tokens": self.total_tokens,
            # **加法**：旧文件缺这个键 = 没有用量（不是坏文件）。
            "usage": self.usage.to_dict(),
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trajectory":
        """从序列化结果还原轨迹。

        恢复后的轨迹是**完整的一次运行**，不是两段拼接——
        所以事件列表、停止原因、轮次、token 全部还原。

        **形状不对就抛 ValueError**：轨迹不是字典（`[]`、`"x"`、`None`），
        或者某个事件不是字典，都是**坏数据**。
        抛 `ValueError` 而不是 `AttributeError`：调用方那句
        「坏数据一律 fail-closed」的 `except Exception` 两种都接得住，
        但 `ValueError` 让「这份数据形状不对」这件事在异常类型上就说得清
        （`AttributeError` 读起来像代码自己有 bug）。
        """
        if not isinstance(data, dict):
            raise ValueError(f"轨迹必须是字典，得到 {type(data).__name__}")
        traj = cls()
        traj.events = [TrajectoryEvent.from_dict(e) for e in data.get("events") or []]
        traj.stop_reason = data.get("stop_reason")
        traj.final_answer = data.get("final_answer", "")
        traj.turns_used = int(data.get("turns_used", 0))
        traj.total_tokens = int(data.get("total_tokens", 0))
        # 用量是**加法**：旧文件没有这个键 = 没有用量，不是坏文件。
        traj.usage = Usage.from_dict(data.get("usage") or {})
        return traj


# ---------------------------------------------------------------------------
# 4. 可观测性：OpenTelemetry GenAI spans（可选）
# ---------------------------------------------------------------------------

class Telemetry:
    """把轨迹同时写成 OpenTelemetry span。

    没有 OTel SDK 时是纯 no-op；装了 SDK 但没有配置 exporter 时，
    span 依然是 no-op provider（不会报错）。
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and otel_trace is not None
        self._tracer = otel_trace.get_tracer("agent_workbench") if self.enabled else None

    @property
    def available(self) -> bool:
        return self.enabled

    def agent_span(self, *, model: str, agent_name: str):
        """返回 `invoke_agent` span 的上下文管理器。"""
        if not self.enabled:
            return _NullSpan()
        tracer = self._tracer
        if tracer is None:
            return _NullSpan()
        return tracer.start_as_current_span(
            "invoke_agent",
            attributes={
                "gen_ai.system": "anthropic",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": agent_name,
                "gen_ai.request.model": model,
            },
        )

    def tool_span(self, *, model: str, tool_name: str, tool_call_id: str, description: str):
        """返回 `tool_call` span 的上下文管理器。"""
        if not self.enabled:
            return _NullSpan()
        tracer = self._tracer
        if tracer is None:
            return _NullSpan()
        return tracer.start_as_current_span(
            "tool_call",
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.request.model": model,
                "gen_ai.tool.name": tool_name,
                "gen_ai.tool.call.id": tool_call_id,
                "gen_ai.tool.description": description,
            },
        )

    @staticmethod
    def mark_error(span: Any, message: str) -> None:
        """把工具失败标记到 span 上（不抛异常）。"""
        try:
            from opentelemetry.trace import Status, StatusCode

            span.set_status(Status(StatusCode.ERROR, message[:500]))
        except Exception:  # pragma: no cover - OTel 缺失时静默降级
            pass


class _NullSpan:
    def __enter__(self):
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def set_attribute(self, *a: Any, **k: Any) -> None:
        pass

    def record_exception(self, exc: BaseException) -> None:
        pass

    def set_status(self, *a: Any, **k: Any) -> None:
        pass
