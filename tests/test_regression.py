"""核心路径的回归保护。

`self_test.py` 是零依赖冒烟测试（README 承诺的 73 项）；
这里是 pytest 视角的回归网——重点是**既有行为不能被新能力改变**。
"""

from agent_workbench.messages import MessageBuffer, ToolCall, ToolResult
from agent_workbench.models import ScriptedModel
from agent_workbench.tools import ToolRegistry
from agent_workbench.loop import (
    STOP_COMPLETED,
    STOP_FINISH,
    STOP_MAX_TOKENS,
    STOP_MAX_TURNS,
    STOP_REFUSAL,
    AgentConfig,
    ReActLoop,
)


def _registry():
    registry = ToolRegistry()

    @registry.tool(
        "kv_get",
        "读一个键。",
        {"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]},
    )
    def kv_get(args):
        return "7.25"

    return registry


def _run(script, max_turns=10, **cfg):
    config = AgentConfig(model="scripted", max_turns=max_turns, **cfg)
    loop = ReActLoop(model=ScriptedModel(script), registry=_registry(), config=config)
    return loop.run("任务")


def test_main_stop_condition_unchanged():
    result = _run([{"text": "答案"}])
    assert result.stop_reason == STOP_COMPLETED
    assert result.answer == "答案"


def test_finish_action_still_works():
    result = _run([{"tools": [{"name": "finish", "input": {"answer": "42"}}]}])
    assert result.stop_reason == STOP_FINISH
    assert result.answer == "42"


def test_max_turns_still_works():
    script = [{"tools": [{"name": "kv_get", "input": {"key": "a"}}]} for _ in range(10)]
    result = _run(script, max_turns=3)
    assert result.stop_reason == STOP_MAX_TURNS
    assert result.trajectory.turns_used == 3


def test_unknown_tool_becomes_non_empty_error_observation():
    result = _run([{"tools": [{"name": "nope", "input": {}}]}, {"text": "好了"}])
    observations = [e.text for e in result.trajectory.events if e.kind == "observation"]
    assert observations
    assert observations[0].strip(), "错误观察不能是空串"
    assert "不存在" in observations[0]


def test_refusal_stops_the_loop():
    result = _run([{"text": "x", "stop_reason": "refusal"}])
    assert result.stop_reason == STOP_REFUSAL


def test_token_budget_still_stops_the_loop():
    """token 兜底在「行动 + 观测」之后检查，所以这一轮必须带工具调用。

    只跑一轮「无工具调用」的话，主停止条件会先返回——那条路径不看 token。
    """
    script = [
        {
            "tools": [{"name": "kv_get", "input": {"key": "a"}}],
            "input_tokens": 100000,
            "output_tokens": 100000,
        },
    ]
    result = _run(script, max_total_tokens=1000)
    assert result.stop_reason == STOP_MAX_TOKENS


def test_both_vendor_shapes_stay_separate():
    """两个厂商形状**真的不一样**——不是同一个东西换个名字。

    规格只断言「两边第一条消息都是 user」：两边都必然以 user
    开头，这条断言**恒真**，钉不住任何东西。真正要守住的是**同一轮的
    两个工具结果**怎么落：
      * Anthropic —— 装进**一条 user 消息**（两个 `tool_result` 块）；
      * OpenAI —— 拆成**两条 `role=tool` 消息**（各带 `tool_call_id`）。
    连**消息条数**都不一样。这才是「两个形状不许悄悄合并成一种」的证据。
    """
    buffer = MessageBuffer()
    buffer.add_user("任务")
    buffer.add_assistant(
        tool_calls=[
            ToolCall(id="c1", name="echo", input={"text": "a"}),
            ToolCall(id="c2", name="echo", input={"text": "b"}),
        ]
    )
    buffer.add_tool_results(
        [
            ToolResult(tool_use_id="c1", name="echo", content="A"),
            ToolResult(tool_use_id="c2", name="echo", content="B"),
        ]
    )

    anthropic = buffer.to_anthropic_messages()
    openai = buffer.to_openai_messages()

    # Anthropic：一条 user 消息，带两个 tool_result 块。
    tool_msgs = [
        m for m in anthropic if m["role"] == "user" and isinstance(m["content"], list)
    ]
    assert len(tool_msgs) == 1, "Anthropic 的两个工具结果该在同一条 user 消息里"
    blocks = tool_msgs[0]["content"]
    assert [b["type"] for b in blocks] == ["tool_result", "tool_result"]
    assert [b["tool_use_id"] for b in blocks] == ["c1", "c2"]

    # OpenAI：拆成两条 role=tool 消息，各带 tool_call_id。
    openai_tools = [m for m in openai if m["role"] == "tool"]
    assert len(openai_tools) == 2, "OpenAI 的两个工具结果该是两条独立消息"
    assert [m["tool_call_id"] for m in openai_tools] == ["c1", "c2"]
    assert [m["content"] for m in openai_tools] == ["A", "B"]

    # 消息条数真的不一样。
    assert len(anthropic) != len(openai), (
        "两个厂商形状连消息条数都该不同；一样说明有一边被悄悄转成了另一边"
    )


def test_default_config_behaves_exactly_as_before():
    """默认配置下不配门、不配策略、不配检查点——行为必须与默认一致。"""
    config = AgentConfig()
    assert config.gates == ()
    assert config.approval_policy is None
    assert config.checkpoint_store is None
    assert config.gate_max_retries == 3
