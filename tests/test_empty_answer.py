"""空答案**不算交付**。

**为什么这件事重要**：会推理的模型（把内容放进 ``thinking`` 的那种）
最后一轮可能只交出思维链、正文是空的。

2026-12-09 实测（MiniMax-M4，同一个 harness、同一个任务）：
模型在思维链里写「现在该写最终答案了」——
然后**没有写**。
从外面看是「跑完了、答案出了、退出码 0」，其实**答案是空的**。

主停止条件是「这一轮没有工具调用」，它默认「没有工具调用 = 有答案」——
这个默认在**正文为空**时不成立。所以要单独处理：

* 先给它一次机会（回灌一句「把答案写成正文」），还有轮次就再跑一轮；
* 问过还不交，就**如实说没交出正文**，停止原因是 ``empty_answer``，
  **不算交付**（``AgentResult.ok`` 为假）——终端会照实报「未交付」。

（见 ADR-0037。）
"""

from __future__ import annotations

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench.loop import STOP_EMPTY, _message_text

TASK = "分析一下这个项目"


def _loop(script: list[dict], max_turns: int = 5) -> tuple[ReActLoop, ScriptedModel]:
    model = ScriptedModel(script)
    registry = ToolRegistry()
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted", max_turns=max_turns),
    )
    return loop, model


def _thinking_only() -> dict:
    """一轮「只有思维链、没有正文」的模型回合。"""
    return {"text": "", "thinking": "现在该写最终答案了"}


def test_a_thinking_only_turn_is_not_a_delivery():
    """只交出思维链——**不能**当成交付。"""
    loop, _ = _loop([_thinking_only()] * 3)
    result = loop.run(TASK)
    assert result.stop_reason == STOP_EMPTY
    assert result.ok is False, "空答案不是交付"


def test_the_model_gets_a_second_chance():
    """先给它机会：回灌一句「把答案写成正文」，再跑一轮。"""
    loop, model = _loop([_thinking_only(), {"text": "这是答案"}])
    result = loop.run(TASK)
    assert result.stop_reason == "completed_no_tool_calls"
    assert result.answer == "这是答案"
    assert len(model.requests) == 2, model.requests


def test_the_second_chance_is_spelled_out_on_the_tail():
    """那句话要**说清楚要什么**——不然模型不知道该补什么。"""
    loop, model = _loop([_thinking_only(), {"text": "这是答案"}])
    loop.run(TASK)
    tail = _message_text(model.requests[1].messages[-1])
    assert "没有交出正文" in tail, tail
    assert "正文" in tail, tail


def test_asking_twice_is_enough():
    """一直不交正文就停下来——不能一直转圈。"""
    loop, model = _loop([_thinking_only()] * 8, max_turns=8)
    result = loop.run(TASK)
    assert result.stop_reason == STOP_EMPTY
    assert result.ok is False
    # 问两次就停（3 次请求：第一次 + 两次追问）
    assert len(model.requests) == 3, len(model.requests)


def test_the_run_says_so_plainly():
    """停下来的时候要说清楚是**空答案**，不能装作交付了。"""
    loop, _ = _loop([_thinking_only()] * 3)
    result = loop.run(TASK)
    assert "没有交出正文" in result.answer, result.answer


def test_the_trajectory_records_it():
    """这次失败**要留痕**——事后只看轨迹的人得看得出发生了什么。"""
    loop, _ = _loop([_thinking_only()] * 3)
    result = loop.run(TASK)
    events = [event.text for event in result.trajectory.events]
    assert any("没有交出正文" in text for text in events), events


def test_no_room_left_stops_at_once():
    """只剩一轮的时候没机会追问——直接如实说。"""
    loop, model = _loop([_thinking_only()], max_turns=1)
    result = loop.run(TASK)
    assert result.stop_reason == STOP_EMPTY
    assert len(model.requests) == 1, model.requests


def test_an_empty_assistant_turn_stays_in_the_sequence():
    """那一轮不能被悄悄丢掉——模型得知道自己没说话。

    丢掉的话，模型下一轮会以为自己已经答过了。
    """
    loop, model = _loop([_thinking_only(), {"text": "这是答案"}])
    loop.run(TASK)
    sent = model.requests[1].messages
    assistant_turns = [m for m in sent if m.get("role") == "assistant"]
    assert assistant_turns, sent
    rendered = str(assistant_turns[0].get("content"))
    assert "现在该写最终答案了" in rendered, rendered


def test_an_assistant_turn_with_nothing_in_it_is_still_rendered():
    """一个字都没有的那一轮，序列里也得有**非空**的一块。

    Anthropic 不收空的 text 块，OpenAI 也不收「既没有内容也没有工具调用」
    的 assistant 消息——所以这里放一句占位的话。
    """
    from agent_workbench.messages import EMPTY_ASSISTANT_PLACEHOLDER, MessageBuffer

    buffer = MessageBuffer()
    buffer.add_assistant(content="", thinking=None)
    rendered = buffer.to_anthropic_messages()
    assert EMPTY_ASSISTANT_PLACEHOLDER in str(rendered), rendered

    rendered_openai = buffer.to_openai_messages()
    assert EMPTY_ASSISTANT_PLACEHOLDER in str(rendered_openai), rendered_openai
