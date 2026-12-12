"""服务端截断提示词——从 token 账上看得出来，而且必须看得出来。

**为什么这件事重要**：本地模型（Ollama 之类）的上下文窗口常常比一次
请求小得多，而截断通常是**从开头砍**（保尾）——被砍掉的正是
**系统提示与任务文本**。于是模型看不见任务，只会反问「你需要我做什么」，
而从轨迹上看一切正常：工具调了、答案出了、退出码是 0。

这种失败从外面看不出来，只能由 harness 点破。
"""

from __future__ import annotations

from agent_workbench import (
    AgentConfig,
    ReActLoop,
    ScriptedModel,
    ToolRegistry,
)
from agent_workbench.loop import ModelRequest, _approx_prompt_chars
from agent_workbench.models import ModelResponse

#: 一份**够长**的系统提示——估算值要过 500 token 的门槛，
#: 截断检测才会开眼（太短的提示词估不准，报了也是噪声）。
BIG_SYSTEM_PROMPT = "你是一个使用工具的智能体，请认真对待每一次观测。" * 60


class _ShrinkingModel(ScriptedModel):
    """假装服务端把提示词截断了的模型。

    它报回来的 `input_tokens` 只有真实规模的零头——本地模型上下文窗口
    不够大时，服务端报的就是这个数（实测：发过去约 5000 token，
    服务端只处理 2050 个）。
    """
    # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
    reports_real_usage = True

    def __init__(self, script, reported_input_tokens: int = 10) -> None:
        super().__init__(script)
        self._reported = reported_input_tokens

    def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
        response = super().complete(request)
        response.input_tokens = self._reported
        return response


class _HonestModel(ScriptedModel):
    """老实报数的模型：输入 token 与提示词规模成比例。"""
    # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
    reports_real_usage = True

    def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
        response = super().complete(request)
        response.input_tokens = _approx_prompt_chars(request) // 3
        return response


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool("noop", "什么也不做。", {"type": "object", "properties": {}})
    def noop(args):
        return "ok"

    return registry


def _script() -> list[dict]:
    return [
        {"tools": [{"name": "noop", "input": {}}]},
        {"tools": [{"name": "noop", "input": {}}]},
        {"text": "好了"},
    ]


def test_a_truncated_prompt_is_reported():
    """服务端只处理了一小部分 -> 轨迹里必须有一条说得清的警告。"""
    loop = ReActLoop(
        model=_ShrinkingModel(_script(), reported_input_tokens=10),
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=5, system_prompt=BIG_SYSTEM_PROMPT
        ),
    )
    result = loop.run("做点事")

    warnings = [e for e in result.trajectory.events if e.kind == "warning"]
    assert warnings, "提示词被截断了却一声不吭"
    assert any("截断" in e.text for e in warnings), str([e.text for e in warnings])


def test_the_warning_says_what_to_do():
    """警告要能照着做：说清楚是窗口不够，以及去哪儿调。"""
    loop = ReActLoop(
        model=_ShrinkingModel(_script(), reported_input_tokens=10),
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=5, system_prompt=BIG_SYSTEM_PROMPT
        ),
    )
    result = loop.run("做点事")

    texts = " ".join(e.text for e in result.trajectory.events if e.kind == "warning")
    assert "OLLAMA_CONTEXT_LENGTH" in texts, texts
    assert "任务" in texts, texts


def test_a_normal_prompt_is_not_reported():
    """正常规模不该被误报——误报会把人引去查一个没问题的地方。"""
    loop = ReActLoop(
        model=_HonestModel(_script()),
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=5, system_prompt=BIG_SYSTEM_PROMPT
        ),
    )
    result = loop.run("做点事")

    warnings = [e for e in result.trajectory.events if e.kind == "warning"]
    assert not any("截断" in e.text for e in warnings), str([e.text for e in warnings])


def test_the_truncation_is_reported_only_once():
    """截断是持续状态——每轮都报只会把轨迹刷满。"""
    loop = ReActLoop(
        model=_ShrinkingModel(_script(), reported_input_tokens=10),
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=5, system_prompt=BIG_SYSTEM_PROMPT
        ),
    )
    result = loop.run("做点事")

    truncations = [
        e for e in result.trajectory.events if e.kind == "warning" and "截断" in e.text
    ]
    assert len(truncations) == 1, str([e.text for e in truncations])


def test_a_small_prompt_is_not_judged():
    """提示词本来就小的时候不查——那时候「估不准」比「被截断」更可能。"""
    loop = ReActLoop(
        model=_ShrinkingModel(_script(), reported_input_tokens=1),
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=5),
    )
    result = loop.run("做点事")

    warnings = [e for e in result.trajectory.events if e.kind == "warning"]
    assert not any("截断" in e.text for e in warnings), str([e.text for e in warnings])


def test_the_estimate_counts_system_messages_and_tools():
    """估算要把三样都算进去：系统提示、消息、工具定义。

    少算一样就低估提示词规模，截断就发现不了。
    """
    request = ModelRequest(
        system="系统提示" * 10,
        messages=[{"role": "user", "content": "任务文本" * 10}],
        tools=[{"name": "t", "description": "说明" * 10}],
    )
    chars = _approx_prompt_chars(request)
    assert chars > len("系统提示" * 10)
    assert chars > len("任务文本" * 10)
    assert chars > len("说明" * 10)
