"""窗口要么声明，要么不猜（见 ADR-0039）。

**为什么这件事重要**：服务端一次能装下多少提示词，**只有服务端知道**，
而它不会主动说。harness 以前靠猜，猜错的时候会**反过来害它**：

- 拿「装下过多大的提示词」当窗口大小——在大窗口机器上会误判「窗口很紧」，
  于是裁历史、瘦身工具定义，还叫人去调大一个本来就够大的窗口；
- 拿「估算的 token 数」跟「服务端报回来的数」比——密度一变估算就偏，
  于是一次**完全没被截断**的运行被判成「服务端截断了」（实测 2026-12-10）。

现在：**填了 `AGENT_WINDOW_TOKENS` 就照它办，没填就什么都不裁**；
截断只认「服务端停在容量上了」这个硬证据。
"""

from __future__ import annotations

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench.config import declared_prompt_budget
from agent_workbench.loop import ModelRequest, _approx_prompt_chars
from agent_workbench.models import ModelResponse


# ---------------------------------------------------------------------------
# 声明本身
# ---------------------------------------------------------------------------


def test_the_window_is_not_declared_by_default(monkeypatch):
    """没声明就是没声明——harness 不猜。"""
    monkeypatch.delenv("AGENT_WINDOW_TOKENS", raising=False)
    assert declared_prompt_budget() is None


def test_a_declared_window_is_read(monkeypatch):
    """声明了就能读到。"""
    monkeypatch.setenv("AGENT_WINDOW_TOKENS", "16384")
    assert declared_prompt_budget() == 16384


def test_a_nonsense_declaration_is_ignored(monkeypatch):
    """填错的东西不能变成一个「窗口很紧」的假象。"""
    for value in ("", "   ", "abc", "0", "-1"):
        monkeypatch.setenv("AGENT_WINDOW_TOKENS", value)
        assert declared_prompt_budget() is None, value


# ---------------------------------------------------------------------------
# 声明了会怎样
# ---------------------------------------------------------------------------


class _QuietModel(ScriptedModel):
    """老实报数的模型：输入 token 与提示词规模成比例。"""
    # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
    reports_real_usage = True

    def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
        response = super().complete(request)
        response.input_tokens = max(1, _approx_prompt_chars(request) // 3)
        return response


def _registry(count: int = 6) -> ToolRegistry:
    registry = ToolRegistry()
    for index in range(count):
        def make(index: int):
            def call(args):
                return f"看到了第 {index} 个东西。" + "观测内容。" * 40

            return call

        registry.tool(
            f"tool_{index}",
            f"第 {index} 个工具。说明写得很长很长，后面全是没用的废话。",
            {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "路径"}},
                "required": ["path"],
            },
        )(make(index))
    return registry


def _script(turns: int = 5) -> list[dict]:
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


def _tool_calls_in(messages: list[dict]) -> int:
    """请求里有几次工具调用（裁历史就是裁掉其中几次）。"""
    count = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        count += sum(
            1
            for block in content
            if isinstance(block, dict) and block.get("type") == "tool_use"
        )
    return count


def test_a_declared_window_becomes_the_budget(monkeypatch):
    """声明的数就是提示词预算。"""
    monkeypatch.setenv("AGENT_WINDOW_TOKENS", "16384")
    loop, _ = _run(_QuietModel(_script()), _registry())
    assert loop._prompt_budget_tokens == 16384, loop._prompt_budget_tokens


def test_without_a_declaration_the_budget_stays_unknown(monkeypatch):
    """没声明就不知道——**不知道不等于很小**。

    这正是 ADR-0039 的核心：以前「装下过多大」会被当成窗口下限，
    在大窗口机器上等于说「你的窗口很紧」。
    """
    monkeypatch.delenv("AGENT_WINDOW_TOKENS", raising=False)
    loop, _ = _run(_QuietModel(_script()), _registry())
    assert loop._prompt_budget_tokens is None, loop._prompt_budget_tokens


def test_without_a_declaration_the_history_is_not_trimmed(monkeypatch):
    """不知道预算就不裁历史——宁可多花 token，也不砍掉模型能看见的东西。"""
    monkeypatch.delenv("AGENT_WINDOW_TOKENS", raising=False)
    model = _QuietModel(_script())
    loop, model = _run(model, _registry())

    import json

    # 请求里带的是**全部**历史——五轮工具调用一条都没裁。
    assert _tool_calls_in(model.requests[-1].messages) == 5, model.requests[-1].messages
    sent = len(json.dumps(model.requests[-1].messages, ensure_ascii=False))
    full = len(json.dumps([m.to_dict() for m in loop.buffer], ensure_ascii=False))
    assert sent < full  # 缓冲区里还有最后那条答案


def test_without_a_declaration_the_tool_definitions_are_not_slimmed(monkeypatch):
    """不知道预算就不算工具定义占比，也就不瘦身。"""
    monkeypatch.delenv("AGENT_WINDOW_TOKENS", raising=False)
    model = _QuietModel(_script())
    _loop, model = _run(model, _registry())

    import json

    sizes = [len(json.dumps(r.tools, ensure_ascii=False, default=str)) for r in model.requests]
    assert len(set(sizes)) == 1, sizes


def test_a_declared_window_makes_the_history_shrink(monkeypatch):
    """声明了预算，history 装不下时就该被裁掉。"""
    monkeypatch.setenv("AGENT_WINDOW_TOKENS", "1200")
    model = _QuietModel(_script())
    loop, model = _run(model, _registry())

    import json

    full = len(json.dumps([m.to_dict() for m in loop.buffer], ensure_ascii=False))
    sent = len(json.dumps(model.requests[-1].messages, ensure_ascii=False))
    # 缓冲区里是**全部**历史，请求里只有装得下的那一部分。
    assert sent < full, (sent, full)
    # 而且请求里的历史不再一路变大（那正是没裁的样子）。
    sizes = [len(json.dumps(r.messages, ensure_ascii=False)) for r in model.requests]
    assert sizes[-1] <= sizes[1], sizes
    # 真的裁掉了：请求里的工具调用次数少于跑过的次数。
    assert _tool_calls_in(model.requests[-1].messages) < 5, model.requests[-1].messages


def test_a_small_declaration_makes_the_tool_definitions_slim(monkeypatch):
    """预算很小 → 工具定义占得多 → 瘦身（说明砍到第一句，工具与参数留着）。

    声明过的窗口**第一轮就知道**，所以不用等——从第一次请求起就是瘦的。
    """
    monkeypatch.setenv("AGENT_WINDOW_TOKENS", "1000")
    model = _QuietModel(_script())
    loop, model = _run(model, _registry())

    first = model.requests[0].tools[0]
    assert first["description"] == "第 0 个工具。", first
    # 工具一个都不能少，参数也得留着。
    assert len(model.requests[0].tools) == 6, model.requests[0].tools
    for spec in model.requests[0].tools:
        assert spec["input_schema"]["required"] == ["path"], spec
    # 瘦身要说出来。
    warnings = [e.text for e in loop.trajectory.events if e.kind == "warning"]
    assert any("瘦身" in text for text in warnings), warnings


def test_a_big_declaration_keeps_the_tool_definitions_whole(monkeypatch):
    """预算很大 → 工具定义该写多全就多全。"""
    monkeypatch.setenv("AGENT_WINDOW_TOKENS", "200000")
    model = _QuietModel(_script())
    _loop, model = _run(model, _registry())

    first = model.requests[0].tools[0]
    assert "说明写得很长很长" in first["description"], first
    import json

    sizes = [len(json.dumps(r.tools, ensure_ascii=False, default=str)) for r in model.requests]
    assert len(set(sizes)) == 1, sizes


# ---------------------------------------------------------------------------
# 截断只认「停在容量上了」这个硬证据
# ---------------------------------------------------------------------------


class _DenseContentModel(ScriptedModel):
    """内容很密（代码/JSON 那种），于是**估算值比真值高一倍**。

    harness 的估算比例默认 1.5 字符/token，而密内容真实值在 3 上下——
    于是「估算」比「服务端报回来的数」大得多。
    这正是 2026-12-10 那次**误报**的成因。
    """
    # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
    reports_real_usage = True

    def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
        response = super().complete(request)
        response.input_tokens = max(1, _approx_prompt_chars(request) // 3)
        return response


def test_a_growing_server_count_is_not_truncation(monkeypatch):
    """服务端报回来的数**每轮都在涨**——它没停在容量上，不该报截断。

    误报一次，代价不只是多一条警告：harness 会照着假容量裁历史、
    瘦身工具定义，还给用户一条指向错误方向的建议。
    """
    monkeypatch.delenv("AGENT_WINDOW_TOKENS", raising=False)
    model = _DenseContentModel(_script())
    loop, model = _run(model, _registry())

    warnings = [e.text for e in loop.trajectory.events if e.kind == "warning"]
    assert not any("截断" in text for text in warnings), warnings
    # 也没因此得出一个假的窗口。
    assert loop._prompt_budget_tokens is None, loop._prompt_budget_tokens


def test_a_pinned_server_count_is_truncation(monkeypatch):
    """服务端报回来的数**停住**了，而我们的提示词还在变大——那才是截断。"""
    monkeypatch.delenv("AGENT_WINDOW_TOKENS", raising=False)

    class _PinnedModel(ScriptedModel):
        # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
        reports_real_usage = True
        def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
            response = super().complete(request)
            response.input_tokens = 2000
            return response

    loop, _ = _run(_PinnedModel(_script()), _registry())
    warnings = [e.text for e in loop.trajectory.events if e.kind == "warning"]
    assert any("截断" in text for text in warnings), warnings
    # 实测出来的预算 = 服务端处理了多少。
    assert loop._prompt_budget_tokens == 2000, loop._prompt_budget_tokens


def test_the_measured_budget_wins_over_the_declared_one(monkeypatch):
    """声明得再大也不能让服务端多装一个 token——装不下就是装不下。"""
    monkeypatch.setenv("AGENT_WINDOW_TOKENS", "16384")

    class _PinnedModel(ScriptedModel):
        # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
        reports_real_usage = True
        def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
            response = super().complete(request)
            response.input_tokens = 2000
            return response

    loop, _ = _run(_PinnedModel(_script()), _registry())
    assert loop._prompt_budget_tokens == 2000, loop._prompt_budget_tokens


def test_the_declared_budget_survives_a_resume(monkeypatch):
    """续跑时声明还在——配置不该被续跑吃掉。"""
    monkeypatch.setenv("AGENT_WINDOW_TOKENS", "4096")
    loop = ReActLoop(
        model=_QuietModel(_script()),
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=8, enable_telemetry=False),
    )
    assert loop._prompt_budget_tokens == 4096
