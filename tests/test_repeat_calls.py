"""同样的纯调用不重做。

**为什么这件事重要**：窗口小的时候模型很容易把同一件事反复做
（``list_dir`` → ``read_file README.md`` → ``list_dir`` → ……）。
每一遍都把同样的内容再塞进上下文，窗口被这些重复内容占满，
模型连自己做过什么都看不见了（见 ADR-0023）。

harness 的做法：同样的纯调用（同样的工具 + 同样的参数）第二次起
**不再执行**，改成回一条短回执。
"""

from __future__ import annotations

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench.loop import ModelRequest

#: 被调用过几次。
_CALLS = {"n": 0}


def _registry(pure: bool = True) -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(
        "peek",
        "看一眼。",
        {"type": "object", "properties": {}},
        pure=pure,
    )
    def peek(args):
        _CALLS["n"] += 1
        return f"第{_CALLS['n']}次看到的内容。"

    return registry


def _script(turns: int = 2) -> list[dict]:
    return [{"tools": [{"name": "peek", "input": {}}]}] * turns + [{"text": "好了"}]


def _run(pure: bool = True, turns: int = 2) -> tuple[ReActLoop, ScriptedModel]:
    _CALLS["n"] = 0
    model = ScriptedModel(_script(turns))
    loop = ReActLoop(
        model=model,
        registry=_registry(pure),
        config=AgentConfig(model="scripted", max_turns=6, enable_telemetry=False),
    )
    loop.run("看个东西")
    return loop, model


def _observations(loop: ReActLoop) -> list[str]:
    return [r.content for m in loop.buffer for r in m.tool_results]


def test_a_repeated_pure_call_is_not_executed_again():
    """同样的参数调两次，工具只该跑一次。"""
    loop, _ = _run(pure=True, turns=2)
    assert _CALLS["n"] == 1, _CALLS["n"]


def test_the_repeat_gets_a_note_saying_so():
    """第二次的回执要说清楚：做过、结果没变、别再打转。"""
    loop, _ = _run(pure=True, turns=2)
    texts = _observations(loop)
    assert len(texts) >= 2, texts
    note = texts[1]
    assert "已经做过" in note, note
    assert "不再重复" in note, note


def test_a_different_call_is_still_executed():
    """参数不一样就是另一次调用——不能被顺手拦掉。"""
    registry = ToolRegistry()
    seen: list[str] = []

    @registry.tool(
        "peek",
        "看一眼。",
        {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        pure=True,
    )
    def peek(args):
        seen.append(str(args["path"]))
        return f"看到了 {args['path']}"

    model = ScriptedModel(
        [
            {"tools": [{"name": "peek", "input": {"path": "a.md"}}]},
            {"tools": [{"name": "peek", "input": {"path": "b.md"}}]},
            {"text": "好了"},
        ]
    )
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted", max_turns=6, enable_telemetry=False),
    )
    loop.run("看两个文件")
    assert seen == ["a.md", "b.md"], seen


def test_an_impure_call_is_always_executed():
    """不是纯工具（结果会变的那种）照常执行——这条规则不管它们。"""
    loop, _ = _run(pure=False, turns=2)
    assert _CALLS["n"] == 2, _CALLS["n"]


def test_the_note_stays_short():
    """回执要短——它占的是**省下来的**那点窗口，不是新的开销。"""
    registry = ToolRegistry()
    big = "内容。" * 500

    @registry.tool(
        "peek",
        "看一眼。",
        {"type": "object", "properties": {}},
        pure=True,
    )
    def peek(args):
        return big

    model = ScriptedModel(
        [
            {"tools": [{"name": "peek", "input": {}}]},
            {"tools": [{"name": "peek", "input": {}}]},
            {"text": "好了"},
        ]
    )
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted", max_turns=6, enable_telemetry=False),
    )
    loop.run("看个东西")
    texts = _observations(loop)
    assert len(texts[1]) < len(big) / 2, (len(texts[1]), len(big))


def test_the_request_is_still_a_valid_model_request():
    """回执走的是正常的观测通道——形状不能变。"""
    loop, model = _run(pure=True, turns=2)
    request: ModelRequest = model.requests[-1]
    assert request.messages
    assert request.tools
