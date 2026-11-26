"""模型适配层的单元测试。

这一层最容易**一条测试都没有**——于是「厂商没给 tool_use id 时自己造一个」
这条防线改坏了也没人发现：把它改回 `f"call_{i}"`（`i` 是**这一轮里**的
下标），下一轮的 `call_0` 就会和上一轮撞上，于是
「同一个 tool_use id 出现了不止一次」那条形状规则会被触发——
**harness 自己造出来的检查点，被自己的形状检查判成非法**
（跑得出来、恢复不了）。

这里全部用**假的 client**：不发任何网络请求、不需要 API key——
`DeepSeekModel(client=fake)` 收到 client 就不会去建真 client。
"""

from agent_workbench.models import DeepSeekModel, ModelRequest


# --- 最小替身：只提供 DeepSeek 适配器用到的那几个属性 ----------------------


class _FakeFunction:
    def __init__(self, name: str, arguments: str) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    """OpenAI 形状的 tool_call。`id` 允许是 None（模拟厂商没给 id）。"""

    def __init__(self, call_id: str | None, name: str, arguments: str) -> None:
        self.id = call_id
        self.type = "function"
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(self, tool_calls: list[_FakeToolCall]) -> None:
        self.content = ""
        self.reasoning_content = ""
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(self, message: _FakeMessage) -> None:
        self.message = message
        self.finish_reason = "tool_calls"


class _FakeUsage:
    prompt_tokens = 11
    completion_tokens = 7


class _FakeResponse:
    def __init__(self, tool_calls: list[_FakeToolCall]) -> None:
        self.choices = [_FakeChoice(_FakeMessage(tool_calls))]
        self.usage = _FakeUsage()


class _FakeCompletions:
    def __init__(self, batches: list[list[_FakeToolCall]]) -> None:
        self._batches = list(batches)
        self.requests: list[dict] = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        batch = self._batches.pop(0) if self._batches else []
        return _FakeResponse(batch)


class _FakeChat:
    def __init__(self, completions: _FakeCompletions) -> None:
        self.completions = completions


class _FakeClient:
    """最小 client 替身——只有 `chat.completions.create`。"""

    def __init__(self, batches: list[list[_FakeToolCall]]) -> None:
        self.completions = _FakeCompletions(batches)
        self.chat = _FakeChat(self.completions)


def _model(batches: list[list[_FakeToolCall]]) -> DeepSeekModel:
    """造一个用假 client 的 DeepSeekModel（不发任何网络请求）。"""
    return DeepSeekModel(client=_FakeClient(batches))


def _request() -> ModelRequest:
    return ModelRequest(
        system="你是助手",
        messages=[{"role": "user", "content": "任务"}],
        tools=[],
    )


# --- 兜底 id ---------------------------------------------------------------


def test_a_vendor_call_without_an_id_gets_a_non_empty_fallback_id():
    """厂商没给 id -> 兜底 id 必须是一个**非空字符串**。

    id 是 `tool_use` 与 `tool_result` 之间唯一的关联键：
    空串或者 None 都会让关联断掉（恢复路径的规则一/规则三立刻报警）。
    """
    model = _model([[_FakeToolCall(None, "read_file", '{"path": "/tmp/x"}')]])

    response = model.complete(_request())

    assert len(response.tool_calls) == 1
    call = response.tool_calls[0]
    assert isinstance(call.id, str), call.id
    assert call.id.strip(), "兜底 id 不能是空串"


def test_a_vendor_call_with_an_empty_id_gets_a_non_empty_fallback_id():
    """厂商给了空串 id（比没给还糟）-> 同样要兜底成非空字符串。"""
    model = _model([[_FakeToolCall("", "read_file", "{}")]])

    response = model.complete(_request())

    call = response.tool_calls[0]
    assert isinstance(call.id, str) and call.id.strip(), repr(call.id)


def test_two_calls_without_ids_in_one_turn_get_different_ids():
    """同一轮里两个调用 -> 两个**不同**的 id。

    同 id 会被规则五判成非法形状（一条结果配两个 tool_use 说不清
    对应谁；两条结果配一个 id 又会被判成「被回了不止一次」）。
    """
    model = _model(
        [[_FakeToolCall(None, "read_file", "{}"), _FakeToolCall("", "read_file", "{}")]]
    )

    response = model.complete(_request())

    ids = [c.id for c in response.tool_calls]
    assert len(ids) == 2, ids
    assert len(set(ids)) == 2, f"同一轮的两个调用拿到了同一个 id：{ids}"


def test_ids_do_not_collide_across_turns():
    """跨两轮拿到的 id **不撞**。

    这是整条防线的要害：兜底 id 曾经是 `f"call_{i}"`，`i` 是**这一轮里**
    的下标——下一轮的 `call_0` 会和上一轮的撞上，于是
    **harness 自己造出来的检查点，被自己的形状检查判成非法**
    （跑得出来、恢复不了）。
    """
    model = _model(
        [
            [_FakeToolCall(None, "read_file", "{}")],
            [_FakeToolCall(None, "read_file", "{}")],
        ]
    )

    first = model.complete(_request()).tool_calls[0].id
    second = model.complete(_request()).tool_calls[0].id

    assert first != second, f"两轮拿到的 id 撞了：{first!r}"


def test_a_vendor_id_is_used_as_is():
    """厂商**给了** id -> 原样使用，不被兜底 id 覆盖。

    覆盖掉厂商的 id 会让模型那边的关联键对不上（模型是按自己的 id
    回 tool_result 的）。
    """
    model = _model([[_FakeToolCall("call_abc123", "read_file", "{}")]])

    response = model.complete(_request())

    assert response.tool_calls[0].id == "call_abc123"


# --- 参数解析（parse_error）------------------------------------------------


def test_invalid_json_arguments_become_a_parse_error_instead_of_a_crash():
    """厂商给的参数不是合法 JSON -> 记成 `parse_error`，不当成合法调用。

    这是 DeepSeek 的真实故障模式（`arguments` 偶发空串/非法 JSON）。
    循环靠这个字段决定「不执行工具、只回灌一条错误观察」。
    """
    model = _model([[_FakeToolCall("c1", "read_file", "{不是 JSON")]])

    call = model.complete(_request()).tool_calls[0]

    assert call.parse_error is not None, "非法 JSON 必须报成 parse_error"
    assert call.input == {}, "解析失败时没有可用的参数"
    assert call.raw_arguments == "{不是 JSON"


def test_empty_arguments_become_a_parse_error_too():
    """空参数串 -> 同样是 `parse_error`（不是静默当成 `{}` 执行）。"""
    model = _model([[_FakeToolCall("c1", "read_file", "")]])

    call = model.complete(_request()).tool_calls[0]

    assert call.parse_error is not None
    assert call.input == {}


def test_valid_arguments_are_parsed_into_the_input():
    """正常参数照常解析（这条防线不是「一律报错」）。"""
    model = _model([[_FakeToolCall("c1", "read_file", '{"path": "/tmp/x"}')]])

    call = model.complete(_request()).tool_calls[0]

    assert call.parse_error is None
    assert call.input == {"path": "/tmp/x"}
