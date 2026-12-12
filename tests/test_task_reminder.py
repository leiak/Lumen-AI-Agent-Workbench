"""任务原文要钉在请求的**尾巴**上。

**为什么这件事重要**：本地模型（Ollama 之类）的上下文窗口常常比一次请求小得多，
而截断是**从开头砍**（保尾）——被砍掉的正是**系统提示与任务文本**。
模型于是看不见任务，只会反问「你需要我做什么」；
从外面看一切都正常：工具调了、答案出了、退出码是 0。

任务原文在尾巴上再放一份，它就能活下来（见 ADR-0020）。
"""

from __future__ import annotations

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench.loop import ModelRequest, _message_text

TASK = "分析一下这个项目，都有哪些可以提升的地方"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool("noop", "什么也不做。", {"type": "object", "properties": {}})
    def noop(args):
        return "ok"

    return registry


def _script() -> list[dict]:
    return [
        {"tools": [{"name": "noop", "input": {}}]},
        {"text": "好了"},
    ]


def _loop(**kwargs) -> tuple[ReActLoop, ScriptedModel]:
    model = ScriptedModel(_script())
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=5, **kwargs),
    )
    return loop, model


def test_the_task_reaches_the_tail_of_the_request():
    """任务原文要在请求的最后一条消息里——那是最不容易被砍掉的位置。"""
    loop, model = _loop()
    loop.run(TASK)

    last_request = model.requests[-1]
    assert TASK in _message_text(last_request.messages[-1]), last_request.messages[-1]


def test_the_first_request_is_not_duplicated():
    """第一轮的任务本来就在尾巴上——再贴一份就是纯重复。"""
    loop, model = _loop()
    loop.run(TASK)

    first = model.requests[0]
    assert len(first.messages) == 1, first.messages
    assert first.messages[0]["content"] == TASK, first.messages[0]
    assert first.messages[0]["content"].count(TASK) == 1, first.messages[0]


def test_the_reminder_can_be_turned_off():
    """想要完全干净的请求，就把它关掉。"""
    loop, model = _loop(task_reminder=False)
    loop.run(TASK)

    last = model.requests[-1].messages[-1]
    assert TASK not in _message_text(last), last


def test_the_buffer_is_left_alone():
    """提醒只属于**这一次请求**——不进缓冲区，也就不进检查点。

    缓冲区是运行的记录；提醒是每次渲染时重新贴的。
    """
    loop, model = _loop()
    result = loop.run(TASK)

    # 缓冲区里只有**原来那条**任务——提醒不在里面。
    for message in result.buffer:
        assert "【当前任务】" not in message.content, message.content
    first = result.buffer[0]
    assert first.role == "user" and first.content == TASK, first


def test_the_anthropic_shape_keeps_tool_results_first():
    """Anthropic 形状：工具结果块必须在前面，提醒跟在后面。

    顺序反了会被该 API 拒掉——这条形状是硬要求，不是风格问题。
    """
    loop, _ = _loop()
    loop._user_task = TASK
    messages = [
        {"role": "user", "content": "任务"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "c1", "name": "noop", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "ok"}],
        },
    ]
    out = loop._apply_task_reminder(messages)
    blocks = out[-1]["content"]
    assert isinstance(blocks, list), out[-1]
    assert blocks[0]["type"] == "tool_result", blocks
    assert blocks[-1]["type"] == "text", blocks
    assert TASK in blocks[-1]["text"], blocks[-1]


def test_the_openai_shape_gets_a_user_message():
    """OpenAI 形状：工具结果是独立的 role=tool 消息，提醒追加一条用户消息。"""
    loop, _ = _loop()
    loop._user_task = TASK
    messages = [
        {"role": "user", "content": "任务"},
        {"role": "assistant", "content": None, "tool_calls": []},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    out = loop._apply_task_reminder(messages)
    assert out[-1]["role"] == "user", out[-1]
    assert TASK in out[-1]["content"], out[-1]
    # 工具结果那条**一条都不能少**——提醒是追加，不是替换。
    assert len(out) == len(messages) + 1, out
    assert out[-2] == messages[-1], out
    # 前面的消息一条都不能动。
    assert out[:-2] == messages[:-1], out


def test_an_empty_task_is_not_injected():
    """没有任务文本就没有提醒可贴。"""
    loop, _ = _loop()
    loop._user_task = ""
    out = loop._apply_task_reminder([{"role": "user", "content": "x"}])
    assert out == [{"role": "user", "content": "x"}], out


def test_the_reminder_carries_the_working_rules():
    """提醒里那几行是系统提示的**压缩版**——规则 5-7 正是最要紧的几条。

    系统提示可能已经被砍掉了，提醒要能独立站得住。
    """
    loop, model = _loop()
    loop.run(TASK)

    tail = _message_text(model.requests[-1].messages[-1])
    assert "别反问用户要材料" in tail, tail
    assert "别只看一份文件就收手" in tail, tail


def test_the_request_still_is_a_valid_model_request():
    """提醒贴完，请求该有的样子不能变。"""
    loop, model = _loop()
    loop.run(TASK)

    request: ModelRequest = model.requests[-1]
    assert request.system
    assert request.tools
    assert request.messages


def test_the_last_turn_asks_for_an_answer():
    """快到轮次上限时，要提醒模型收尾——别让这次运行交白卷。

    实测（Ollama，4096 窗口）：没有这句提醒时，模型一直调工具，
    轮次用完了，**答案还是空的**。
    """
    model = ScriptedModel(
        [
            {"tools": [{"name": "noop", "input": {}}]},
            {"tools": [{"name": "noop", "input": {}}]},
            {"text": "好了"},
        ]
    )
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=3, enable_telemetry=False),
    )
    loop.run(TASK)

    last = _message_text(model.requests[-1].messages[-1])
    assert "最后一轮" in last, last
    # 头几轮不该有这句——它只在快收尾时出现。
    first = _message_text(model.requests[0].messages[-1])
    assert "最后一轮" not in first, first
