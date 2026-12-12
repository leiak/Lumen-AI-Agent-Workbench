"""窗口小的时候，按服务端的实际容量裁剪历史。

**为什么这件事重要**：每次请求都把**整段对话**重新送一遍。
窗口小的时候历史越滚越大，最后一次都装不下——服务端于是从开头砍，
模型只看得见最后一两次观测，于是把同一件事反复做
（实测：``list_dir`` → ``read_file`` → ``list_dir`` → ``read_file``……）。

裁掉最老的几组对话，提示词就装得下了（见 ADR-0022）。
"""

from __future__ import annotations

import json

from agent_workbench import AgentConfig, ReActLoop, ScriptedModel, ToolRegistry
from agent_workbench.loop import ModelRequest, _approx_prompt_chars, _messages_chars
from agent_workbench.messages import ROLE_ASSISTANT, ROLE_TOOL
from agent_workbench.models import ModelResponse

#: 一大块观测——比窗口装得下的多。
BIG = "观测内容。" * 200

#: 第几次调用的观测——用来分辨「留下来的」和「被裁掉的」。
_CALLS = {"n": 0}


class _TinyWindowModel(ScriptedModel):
    """假装服务端窗口很小：每次只处理 1000 个输入 token。"""
    # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
    reports_real_usage = True

    def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
        response = super().complete(request)
        response.input_tokens = 1000
        return response


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool("peek", "看一眼。", {"type": "object", "properties": {}})
    def peek(args):
        _CALLS["n"] += 1
        return f"第{_CALLS['n']}次观测。" + BIG

    return registry


def _script(turns: int = 6) -> list[dict]:
    return [{"tools": [{"name": "peek", "input": {}}]}] * turns + [{"text": "好了"}]


def _run(model: ScriptedModel) -> tuple[ReActLoop, ScriptedModel]:
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=10, enable_telemetry=False),
    )
    loop.run("看个东西")
    return loop, model


def _size(request: ModelRequest) -> int:
    return len(json.dumps(request.messages, ensure_ascii=False, default=str))


def test_the_history_shrinks_once_the_window_is_known():
    """测出容量之后，请求不再一路变大——被压回预算附近。

    判据不是「后面几轮比前面几轮小」（窗口测出来的时机不一样，
    那一比法会时灵时不灵），而是**请求装得下**：
    缓冲区留着全部历史，请求只带装得下的那部分。
    """
    _CALLS["n"] = 0
    model = _TinyWindowModel(_script())
    loop, model = _run(model)

    sizes = [_size(r) for r in model.requests]
    assert len(sizes) >= 6, sizes
    # 缓冲��里是**全部**历史（好几次一大块观测）。
    full = _messages_chars(loop.buffer)
    assert full > 3 * sizes[-1], (sizes, full)
    # 最后两轮不再变大（之前是会一路滚大的）。
    assert sizes[-1] <= sizes[2], sizes


def test_the_task_stays_in_the_request():
    """裁掉的是**历史**，不是任务——任务在尾巴上的提醒里。"""
    _CALLS["n"] = 0
    model = _TinyWindowModel(_script())
    _loop, model = _run(model)

    last = model.requests[-1]
    tail = json.dumps(last.messages[-1], ensure_ascii=False)
    assert "看个东西" in tail, tail[-400:]


def test_the_newest_observation_is_kept():
    """最新的观测必须留着——那是模型这一轮要回答的东西。"""
    _CALLS["n"] = 0
    model = _TinyWindowModel(_script())
    _loop, model = _run(model)

    last = model.requests[-1]
    text = json.dumps(last.messages, ensure_ascii=False)
    assert "观测内容" in text, text[-400:]
    assert f"第{_CALLS['n']}次观测" in text, text[-400:]


def test_the_oldest_observations_are_the_ones_dropped():
    """裁剪从**最老**的地方开始——最新的那几次观测是模型最需要的。"""
    _CALLS["n"] = 0
    model = _TinyWindowModel(_script())
    _loop, model = _run(model)

    last = model.requests[-1]
    text = json.dumps(last.messages, ensure_ascii=False)
    assert "第1次观测" not in text, text[:400]


def test_the_buffer_is_not_touched():
    """裁剪只作用于**这次请求**——运行记录（要进检查点）一个字都不少。"""
    _CALLS["n"] = 0
    model = _TinyWindowModel(_script())
    loop, model = _run(model)

    roles = [m.role for m in loop.buffer]
    assert roles.count(ROLE_ASSISTANT) >= 5, roles
    assert roles.count(ROLE_TOOL) >= 5, roles


def test_the_trimmed_shape_stays_valid():
    """每一条 tool_use 都得配得上 tool_result——否则厂商接口会拒。"""
    _CALLS["n"] = 0
    model = _TinyWindowModel(_script())
    _loop, model = _run(model)

    for request in model.requests:
        use_ids: set[str] = set()
        result_ids: set[str] = set()
        for message in request.messages:
            content = message.get("content")
            blocks = content if isinstance(content, list) else []
            for block in blocks:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_use":
                    use_ids.add(block.get("id"))
                elif block.get("type") == "tool_result":
                    result_ids.add(block.get("tool_use_id"))
        assert use_ids == result_ids, (use_ids, result_ids)


def test_nothing_is_trimmed_before_the_window_is_known():
    """还没测出容量之前不裁——大窗口的云端模型不需要裁。"""

    class _BigWindowModel(ScriptedModel):
        # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
        reports_real_usage = True
        def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
            response = super().complete(request)
            response.input_tokens = 100000
            return response

    _CALLS["n"] = 0
    model = _BigWindowModel(_script())
    _loop, model = _run(model)

    sizes = [_size(r) for r in model.requests]
    assert sizes == sorted(sizes), sizes


def test_the_fixed_overhead_is_charged_to_the_budget():
    """系统提示与工具定义也占窗口——预算里要把它们算进去。

    同样的历史：系统提示越长，能带进请求的历史就越少。
    （只按历史算预算的话，裁完照样超窗——这是踩过的坑：
    裁完 3929 token，服务端只收到 2980，头照样被砍。）
    """
    small = _last_request_messages(system_prompt="短")
    big = _last_request_messages(system_prompt="长" * 2000)
    assert len(big) < len(small), (len(big), len(small))


def _last_request_messages(system_prompt: str) -> list:
    """跑一遍同样的剧本，返回**最后一次请求**带的消息条数。

    观测要小（几百字符）：观测一大条就顶满了预算，
    两种情形都会退到「最少保留」那一档，看不出差别。
    """

    class _CappedWindowModel(ScriptedModel):
        """窗口 1000 token 的模型：报真数，但**报不满 1000**——
        窗口就这么大，装不下的部分服务端自己砍掉。"""
        # 假装一个真服务端：报回来的 token 数是**真实计量**（见 ADR-0040）。
        reports_real_usage = True

        def complete(self, request: ModelRequest) -> ModelResponse:  # type: ignore[override]
            response = super().complete(request)
            response.input_tokens = min(
                _approx_prompt_chars(request) // 3, 1000
            )
            return response

    def _small_registry() -> ToolRegistry:
        registry = ToolRegistry()

        @registry.tool("peek", "看一眼。", {"type": "object", "properties": {}})
        def peek(args):
            _CALLS["n"] += 1
            return f"第{_CALLS['n']}次观测。" + "内容。" * 20

        return registry

    _CALLS["n"] = 0
    model = _CappedWindowModel(_script(turns=6))
    loop = ReActLoop(
        model=model,
        registry=_small_registry(),
        config=AgentConfig(
            model="scripted",
            max_turns=10,
            enable_telemetry=False,
            system_prompt=system_prompt,
        ),
    )
    loop.run("看个东西")
    return model.requests[-1].messages
