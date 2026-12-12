"""窗口紧的时候，工具定义自动瘦身。

**为什么这件事重要**：小窗口里，工具定义是**纯开销**——
它不产出任何内容，却先占掉一大截。实测 12 个工具的完整定义
≈ 2600 token，在 4096 的窗口里就是一半（见 ADR-0027）。

瘦身的规矩很硬：

- **工具不能少**（少一个 = 模型少一种能力）；
- **参数不能少**（名字与类型是模型填参数时要照着来的）；
- 只有**说明文字**可以砍到一句话。
"""

from __future__ import annotations

import json

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench.loop import ModelRequest
from agent_workbench.models import ModelResponse


class _SmallWindowModel(ScriptedModel):
    """假装服务端窗口很小：报一个不大的输入 token 数。"""
    # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
    reports_real_usage = True

    def __init__(self, script, reported: int = 900) -> None:
        super().__init__(script)
        self.reported = reported
        self.max_tokens = 1024

    def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
        response = super().complete(request)
        response.input_tokens = self.reported
        return response


def _registry(count: int = 6) -> ToolRegistry:
    registry = ToolRegistry()
    for index in range(count):
        def make(index: int):
            def call(args):
                return f"看到了第 {index} 个东西。"

            return call

        registry.tool(
            f"tool_{index}",
            f"第 {index} 个工具。说明写得很长很长，后面全是没用的废话。"
            f"再来一句更没用的。",
            {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "路径"}},
                "required": ["path"],
            },
        )(make(index))
    return registry


def _script(turns: int = 4) -> list[dict]:
    return (
        [{"tools": [{"name": "tool_0", "input": {"path": "a"}}]}] * turns
        + [{"text": "好了"}]
    )


def _run(model: ScriptedModel, registry: ToolRegistry) -> tuple[ReActLoop, ScriptedModel]:
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted", max_turns=8, enable_telemetry=False),
    )
    loop.run("看个东西")
    return loop, model


def _specs_chars(request: ModelRequest) -> int:
    return len(json.dumps(request.tools, ensure_ascii=False, default=str))


def test_the_tool_definitions_shrink_once_the_window_is_known():
    """测出窗口之后，工具定义就该瘦下来——第一轮还量不出来。"""
    model = _SmallWindowModel(_script())
    _loop, model = _run(model, _registry())

    sizes = [_specs_chars(r) for r in model.requests]
    assert len(sizes) >= 3, sizes
    assert sizes[-1] < sizes[0], sizes


def test_the_compaction_keeps_every_tool():
    """工具一个都不能少——少一个就是少一种能力。"""
    model = _SmallWindowModel(_script())
    _loop, model = _run(model, _registry(6))

    last = model.requests[-1]
    names = [spec["name"] for spec in last.tools]
    assert len(names) == 6, names


def test_the_compaction_keeps_the_parameters():
    """参数名与类型留着——模型照着填。"""
    model = _SmallWindowModel(_script())
    _loop, model = _run(model, _registry(3))

    last = model.requests[-1]
    for spec in last.tools:
        assert spec["input_schema"]["properties"]["path"]["type"] == "string", spec
        assert spec["input_schema"]["required"] == ["path"], spec


def test_the_compaction_is_announced():
    """瘦身要说得出来——不然用户不知道工具说明为什么变短了。"""
    model = _SmallWindowModel(_script())
    loop, _ = _run(model, _registry())

    warnings = [
        e.text for e in loop.trajectory.events if e.kind == "warning"
    ]
    assert any("瘦身" in text for text in warnings), warnings


def test_a_big_window_keeps_the_full_descriptions():
    """大窗口的机器上别乱砍——说明写全了才有用。"""

    class _BigWindowModel(ScriptedModel):
        # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
        reports_real_usage = True
        def __init__(self, script) -> None:
            super().__init__(script)
            self.max_tokens = 16000

        def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
            response = super().complete(request)
            response.input_tokens = 100000
            return response

    model = _BigWindowModel(_script())
    _loop, model = _run(model, _registry())

    sizes = [_specs_chars(r) for r in model.requests]
    assert len(set(sizes)) == 1, sizes
