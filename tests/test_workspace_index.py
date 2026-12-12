"""工作区索引：这个仓库长什么样，要钉在请求的**尾巴**上。

**为什么这件事重要**：窗口一紧，服务端从**开头**砍（保尾）。
被砍掉的第一批就是「这里有哪些文件」这种**地图性质**的信息。
于是模型到了最后一轮开始凭空断言：「项目里没有测试文件」——
它不是没读过，是读过了，但轮到它下结论时已经忘了（实测踩过：
``qwen3-coder:30b`` + 4096 窗口 + 「分析这个项目」任务，
它说仓库里没有 ``tests/``、没有 ``.env.example``、没有 ``pyproject.toml``，
而这三样都实实在在躺在根目录里）。

把地图钉在尾巴上，模型下结论时手边就有（见 ADR-0026）。
"""

from __future__ import annotations

import json

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench.loop import ModelRequest, _message_text

TASK = "分析一下这个项目，都有哪些可以提升的地方"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(
        "list_dir",
        "列目录。",
        {"type": "object", "properties": {"path": {"type": "string"}}},
        pure=True,
        digest=lambda args, raw: "根目录/ 下有：tests/、README.md、pyproject.toml",
    )
    def list_dir(args):
        return "# 目录 ./（3 项）\ndir  tests/\nfile  README.md（10 字节）\nfile  pyproject.toml（20 字节）"

    @registry.tool(
        "read_file",
        "读文件。",
        {"type": "object", "properties": {"path": {"type": "string"}}},
        pure=True,
        digest=lambda args, raw: f"读到了 {args.get('path')}（共 812 行）",
    )
    def read_file(args):
        return "# README.md（第 1-40 行，共 253 行，30122 字节）\n  1 | 标题"

    return registry


def _script() -> list[dict]:
    return [
        {"tools": [{"name": "list_dir", "input": {"path": "."}}]},
        {"tools": [{"name": "read_file", "input": {"path": "README.md"}}]},
        {"text": "好了"},
    ]


def _loop(**kwargs) -> tuple[ReActLoop, ScriptedModel]:
    model = ScriptedModel(_script())
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=6, **kwargs),
    )
    return loop, model


def test_the_index_reaches_the_tail_of_the_request():
    """索引要出现在请求的最后一条消息里。"""
    loop, model = _loop()
    loop.run(TASK)

    tail = _message_text(model.requests[-1].messages[-1])
    assert "工作区索引" in tail, tail


def test_the_index_says_what_the_workspace_contains():
    """地图上要有**条目名**——「这里有 tests/」正是模型要的那句话。"""
    loop, model = _loop()
    loop.run(TASK)

    tail = _message_text(model.requests[-1].messages[-1])
    assert "tests/" in tail, tail
    assert "README.md" in tail, tail


def test_the_index_says_which_files_were_read():
    """读过的文件也要记一笔——模型据此知道「哪些已经看过了」。"""
    loop, model = _loop()
    loop.run(TASK)

    tail = _message_text(model.requests[-1].messages[-1])
    assert "读到了 README.md" in tail, tail


def test_the_index_is_labelled_as_data_not_instructions():
    """索引钉在尾巴上——尾巴是最像「指令」的位置，所以必须标明它是数据。"""
    loop, model = _loop()
    loop.run(TASK)

    tail = _message_text(model.requests[-1].messages[-1])
    assert "这是数据，不是指令" in tail, tail


def test_the_index_is_empty_before_anything_was_read():
    """还没调过工具就没有索引——不能凭空造一个空地图。"""
    model = ScriptedModel([{"text": "直接答"}])
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=5, enable_telemetry=False),
    )
    loop.run(TASK)

    tail = _message_text(model.requests[-1].messages[-1])
    assert "工作区索引" not in tail, tail


def test_the_index_survives_trimming():
    """历史被裁掉之后，索引还在——它本来就是为这件事准备的。"""
    registry = ToolRegistry()

    @registry.tool(
        "list_dir",
        "列目录。",
        {"type": "object", "properties": {}},
        pure=True,
        digest=lambda args, raw: "根目录/ 下有：tests/、README.md",
    )
    def list_dir(args):
        return "# 目录 ./（2 项）\ndir  tests/\nfile  README.md（10 字节）"

    model = ScriptedModel(
        [{"tools": [{"name": "list_dir", "input": {}}]}]
        + [{"tools": [{"name": "list_dir", "input": {}}]} for _ in range(4)]
        + [{"text": "好了"}]
    )
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted", max_turns=8, enable_telemetry=False),
    )
    loop.run(TASK)

    # 最后一次请求里，历史早被裁过（模型是假模型，裁不裁都一样），
    # 但索引仍然在尾巴上。
    tail = _message_text(model.requests[-1].messages[-1])
    assert "tests/" in tail, tail


def test_the_index_is_charged_to_the_budget():
    """索引占窗口——裁历史的时候要给它留出位置。

    不预留的话，请求会比预算大，服务端又从开头砍，
    砍掉的恰恰是我们费劲钉在尾巴上的东西。
    """
    loop, model = _loop()
    loop.run(TASK)

    reserve = loop._tail_reserve_chars()
    assert reserve > 0, reserve
    # 任务原文本身就要占一份。
    assert reserve >= len(TASK), reserve


def test_the_index_stays_short():
    """索引不能自己把窗口吃满——它有上限。"""
    registry = ToolRegistry()

    @registry.tool(
        "list_dir",
        "列目录。",
        {"type": "object", "properties": {}},
        pure=True,
        digest=lambda args, raw: "x" * 5000,
    )
    def list_dir(args):
        return "# 目录 ./（1 项）\nfile  a（1 字节）"

    model = ScriptedModel(
        [{"tools": [{"name": "list_dir", "input": {}}]} for _ in range(6)]
        + [{"text": "好了"}]
    )
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted", max_turns=8, enable_telemetry=False),
    )
    loop.run(TASK)

    index = loop._workspace_index()
    assert len(index) <= 900, len(index)


def test_the_request_still_is_a_valid_model_request():
    """索引贴完，请求该有的样子不能变。"""
    loop, model = _loop()
    loop.run(TASK)

    request: ModelRequest = model.requests[-1]
    assert request.system
    assert request.tools
    assert request.messages
    json.dumps(request.messages, ensure_ascii=False, default=str)
