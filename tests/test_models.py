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

import pytest

from agent_workbench.errors import (
    ModelAuthError,
    ModelBadRequestError,
    ModelConnectionError,
    ModelError,
    ModelRateLimitError,
    ModelServerError,
    classify,
)
from agent_workbench.models import AnthropicModel, DeepSeekModel, ModelRequest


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


# --- 错误分类与翻译 ---------------------------------------------------------
#
# 翻译逻辑以前**在 pytest 里零覆盖**（只有自检覆盖了 401 那一条）——
# 改坏了要等到自检才发现，而自检跑得比测试晚。
#
# 这里盯住两件事：
#   1. **类型说清能不能重试**（ADR-0013）：401 不重试，429/5xx/超时重试；
#   2. **提示文案一个字都不丢**——那句「请检查 DEEPSEEK_API_KEY」是运维
#      真正用得上的东西，换个异常类型不该把它弄丢。


def _exc(name: str, message: str = "boom", status: int | None = None) -> Exception:
    """造一个「像厂商异常」的替身：类名 + 可选的 status_code。"""
    cls = type(name, (Exception,), {})
    exc = cls(message)
    if status is not None:
        exc.status_code = status  # type: ignore[attr-defined]
    return exc


def test_a_401_becomes_an_auth_error_that_is_not_retryable():
    """key 写错了 -> **不重试**：重试三次只是白烧配额，该做的是改配置。"""
    translated = DeepSeekModel._translate_error(_exc("AuthenticationError", "401 bad key"))

    assert isinstance(translated, ModelAuthError)
    assert translated.retryable is False
    assert "DEEPSEEK_API_KEY" in str(translated), "运维提示不能丢"
    # 老断言继续成立：厂商异常历来就翻译成 RuntimeError
    assert isinstance(translated, RuntimeError)


def test_a_403_becomes_an_auth_error_too():
    translated = DeepSeekModel._translate_error(_exc("PermissionDeniedError", "403"))

    assert isinstance(translated, ModelAuthError)
    assert translated.retryable is False


def test_a_429_becomes_a_retryable_rate_limit_error():
    """限流 -> **可重试**：等一会儿配额就回来了。"""
    translated = DeepSeekModel._translate_error(_exc("RateLimitError", "429 slow down"))

    assert isinstance(translated, ModelRateLimitError)
    assert translated.retryable is True


def test_a_connection_failure_becomes_a_retryable_connection_error():
    translated = DeepSeekModel._translate_error(_exc("APITimeoutError", "timed out"))

    assert isinstance(translated, ModelConnectionError)
    assert translated.retryable is True


def test_an_unknown_error_is_returned_untouched():
    """认不出来 -> **原样返回**：不认识就别替人做主（也就不重试）。"""
    original = _exc("SomethingWeird", "who knows")

    assert DeepSeekModel._translate_error(original) is original


def test_a_status_code_alone_is_enough_to_classify():
    """名字不认识，但状态码认识 -> 照样分类（没有厂商专属文案，但类型对）。"""
    translated = DeepSeekModel._translate_error(_exc("OpaqueSDKError", "boom", status=429))

    assert isinstance(translated, ModelRateLimitError)
    assert translated.retryable is True

    server = DeepSeekModel._translate_error(_exc("OpaqueSDKError", "boom", status=503))
    assert isinstance(server, ModelServerError)
    assert server.retryable is True

    bad = DeepSeekModel._translate_error(_exc("OpaqueSDKError", "boom", status=400))
    assert isinstance(bad, ModelBadRequestError)
    assert bad.retryable is False


def test_an_error_raised_by_the_client_comes_back_translated():
    """**整条路**都翻译：假 client 抛 429 -> 调用方拿到的是可重试的类型。"""
    model = DeepSeekModel(client=_RaisingClient(_exc("RateLimitError", "429")))

    with pytest.raises(ModelRateLimitError) as excinfo:
        model.complete(_request())

    assert excinfo.value.retryable is True


def test_the_anthropic_adapter_also_translates():
    """Anthropic 那一侧以前**完全不翻译**——分不出 key 写错了还是限流了。"""
    translated = AnthropicModel._translate_error(_exc("AuthenticationError", "401 bad key"))

    assert isinstance(translated, ModelAuthError)
    assert translated.retryable is False
    assert "ANTHROPIC_API_KEY" in str(translated)

    limited = AnthropicModel._translate_error(_exc("RateLimitError", "429"))
    assert isinstance(limited, ModelRateLimitError)
    assert limited.retryable is True


def test_an_unknown_anthropic_error_is_returned_untouched():
    original = _exc("SomethingWeird", "who knows")

    assert AnthropicModel._translate_error(original) is original


def test_classify_gives_up_on_an_exception_it_does_not_know():
    assert classify(_exc("SomethingWeird", "boom")) is None
    assert classify(RuntimeError("boom")) is None


def test_every_model_error_is_a_runtime_error():
    """全部继承 `RuntimeError`——命令行把 `RuntimeError` 打成「配置错误：…」，
    老的调用方与老的断言继续成立。"""
    for cls in (
        ModelAuthError,
        ModelBadRequestError,
        ModelConnectionError,
        ModelRateLimitError,
        ModelServerError,
    ):
        assert issubclass(cls, ModelError)
        assert issubclass(cls, RuntimeError)


def test_the_default_model_name_is_the_same_as_naming_it_explicitly(monkeypatch):
    """默认模型的名字，必须和**把它显式写出来**得到的一模一样。

    这一条是被一条 README 例子逼出来的：那条例子想演示「续跑时换了模型
    会报配置漂移」，用的却是 `--model deepseek-chat`——
    而那正是默认模型，于是配置**根本没对不上**，那条报错从来没发生过。

    这里钉住的是反面那条：**默认值与显式写法必须一致**。
    否则哪天默认值改了（`deepseek-chat` → `deepseek-flash`），
    用户命令里写死的 `--model deepseek-chat` 会在续跑时突然报「配置漂移」——
    而他什么都没改。
    """
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    default = DeepSeekModel(client=object()).name

    assert default == "deepseek-chat", "默认模型名变了的话，改这里，并想清楚续跑的人会看到什么"
    assert DeepSeekModel(model=default, client=object()).name == default


class _RaisingClient:
    """只会抛异常的假 client。"""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        raise self._exc
