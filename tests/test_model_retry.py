"""模型调用失败时的自动重试。

**重试的是模型调用，不是工具**——这两件事必须分清（ADR-0003）：
工具失败永不自动重试（副作用会被做两遍），模型调用失败可以重试
（此刻一个工具都还没被执行过）。

这里盯住三件事：
  1. **只重试值得重试的**：429 / 5xx / 超时 / 连不上；
  2. **不重试不值得的**：401（key 写错了）、400、以及**一切认不出来的异常**；
  3. **重试看得见**：每一次重试都在轨迹里留一条 warning。
"""

from __future__ import annotations

import pytest

from agent_workbench.errors import (
    ModelAuthError,
    ModelBadRequestError,
    ModelConnectionError,
    ModelRateLimitError,
    ModelServerError,
)
from agent_workbench.loop import STOP_API_ERROR, STOP_COMPLETED, AgentConfig, ReActLoop
from agent_workbench.models import ScriptedModel
from agent_workbench.retry import RetryPolicy, call_with_retry, is_retryable
from agent_workbench.tools import ToolRegistry
from agent_workbench.trajectory import Trajectory


# --- 替身 -------------------------------------------------------------------


class _FlakyModel(ScriptedModel):
    """前 N 次调用抛给定的异常。

    失败的那次**不**消耗剧本条目（真实世界的重试也是从头再试）。
    """

    def __init__(self, script, exc, fail_times=1):
        super().__init__(script)
        self._exc = exc
        self._fail_times = fail_times
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        if self.calls <= self._fail_times:
            self.requests.append(request)
            raise self._exc
        return super().complete(request)


class _InspectingModel(ScriptedModel):
    """在每次调用时看一眼循环轨迹上的停止原因。"""

    def __init__(self, script, loop_getter):
        super().__init__(script)
        self._loop_getter = loop_getter
        self.seen: list[str | None] = []

    def complete(self, request):
        loop = self._loop_getter()
        self.seen.append(loop.trajectory.stop_reason if loop is not None else None)
        return super().complete(request)


def _loop(model, **cfg):
    """造一个循环。退避设为 0 —— 测试不该真的等。"""
    cfg.setdefault("model_retry", RetryPolicy(base_delay=0.0, jitter=0.0))
    config = AgentConfig(model="scripted", max_turns=10, **cfg)
    return ReActLoop(model=model, registry=ToolRegistry(), config=config)


def _warnings(trajectory: Trajectory) -> list[str]:
    return [e.text for e in trajectory.events if e.kind == "warning"]


# --- 值得重试的 -------------------------------------------------------------


def test_a_retryable_failure_is_retried_and_then_succeeds():
    """限流 -> 等一下 -> 再试 -> 成功。**中间那次失败要留痕。**"""
    model = _FlakyModel([{"text": "好了"}], ModelRateLimitError("429 慢一点"))
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_COMPLETED
    assert model.calls == 2, "应该失败一次、重试一次"
    warnings = _warnings(result.trajectory)
    assert len(warnings) == 1, warnings
    assert "重试" in warnings[0], warnings[0]


def test_a_server_error_is_retried():
    model = _FlakyModel([{"text": "好了"}], ModelServerError("503"))
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_COMPLETED
    assert model.calls == 2


def test_a_connection_error_is_retried():
    model = _FlakyModel([{"text": "好了"}], ModelConnectionError("连不上"))
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_COMPLETED
    assert model.calls == 2


# --- 不值得重试的 -----------------------------------------------------------


def test_an_auth_failure_is_not_retried():
    """key 写错了 -> 重试只是白烧配额。**一次就够。**"""
    model = _FlakyModel([{"text": "好了"}], ModelAuthError("401 key 写错了"))
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_API_ERROR
    assert model.calls == 1, "401 不该重试"
    assert _warnings(result.trajectory) == [], "没重试就不该有重试的 warning"


def test_a_bad_request_is_not_retried():
    """请求本身不合法 -> 同样的请求再发一次还是会被拒。"""
    model = _FlakyModel([{"text": "好了"}], ModelBadRequestError("400"))
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_API_ERROR
    assert model.calls == 1


def test_a_plain_runtime_error_is_not_retried():
    """**裸的 RuntimeError 不重试**——不认识就别替人做主。

    这条守住 `tests/test_loop_approval.py::test_an_api_error_checkpoint_can_be_resumed_to_retry`：
    那个模型抛的就是裸 `RuntimeError("网络抖了")`，并断言
    `stop_reason == STOP_API_ERROR`。若重试涵盖一切，那条测试直接变红。
    """
    model = _FlakyModel([{"text": "好了"}], RuntimeError("网络抖了"))
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_API_ERROR
    assert model.calls == 1, "认不出来的异常不重试"


# --- 重试的边界 -------------------------------------------------------------


def test_retries_are_exhausted_and_the_run_stops_with_api_error():
    """重试耗尽 -> 停止原因**与今天完全一致**（api_error，可续跑类）。"""
    model = _FlakyModel([{"text": "好了"}], ModelRateLimitError("429"), fail_times=99)
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_API_ERROR
    assert model.calls == 3, "默认最多试 3 次（第一次算第 1 次）"
    assert len(_warnings(result.trajectory)) == 2, "两次失败 -> 两条 warning"


def test_a_retry_does_not_consume_a_turn():
    """**重试不消耗轮次**：重试发生在同一轮里。

    轮次就是整次运行的熔断器——把网络抖动算成用掉的轮次，
    一次限流就能把一次运行推到 max_turns。
    """
    model = _FlakyModel([{"text": "好了"}], ModelRateLimitError("429"))
    result = _loop(model).run("任务")

    assert result.stop_reason == STOP_COMPLETED
    assert result.trajectory.turns_used == 1, "重试不该占一轮"


def test_the_attempt_count_can_be_configured():
    model = _FlakyModel([{"text": "好了"}], ModelRateLimitError("429"), fail_times=99)
    result = _loop(model, model_retry=RetryPolicy(max_attempts=5, base_delay=0.0)).run("任务")

    assert result.stop_reason == STOP_API_ERROR
    assert model.calls == 5


def test_retrying_can_be_turned_off():
    """关掉重试 = 回到今天的行为：失败一次就停。"""
    model = _FlakyModel([{"text": "好了"}], ModelRateLimitError("429"))
    result = _loop(model, model_retry=RetryPolicy(max_attempts=1)).run("任务")

    assert result.stop_reason == STOP_API_ERROR
    assert model.calls == 1


# --- 恢复路径 ---------------------------------------------------------------


def test_a_retry_success_clears_the_stale_api_error_from_the_checkpoint():
    """续跑时带着的 `api_error` 在模型又说话之后就该过期。

    恢复会把上一次运行的停止原因一起还原进来。那条原因**描述的是上一次**——
    模型又说话了，它就不成立了。留着它 = 轨迹上同时挂着
    「上次失败了」和「这次在跑」。
    """
    from agent_workbench.checkpoint import MemoryCheckpointStore

    store = MemoryCheckpointStore()

    # 第一次跑：模型一直限流 -> api_error，检查点存下来。
    broken = _FlakyModel([], ModelRateLimitError("429"), fail_times=99)
    failed = _loop(broken, checkpoint_store=store, run_id="r").run("任务")
    assert failed.stop_reason == STOP_API_ERROR
    assert failed.checkpoint is not None

    # 第二次跑：从那份检查点续跑，模型这回说话了。
    holder: dict = {}

    def _get_loop():
        return holder.get("loop")

    # 两轮：第一轮调个工具，第二轮给答案。
    # **要两轮才看得见**：那条陈旧的 api_error 是在「模型说话之后」被清掉的，
    # 第一轮说话时它当然还在——它正是被这一轮推翻的那一条。
    registry = ToolRegistry()

    @registry.tool(
        "echo",
        "回显。",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )
    def echo(args):
        return args["text"]

    good = _InspectingModel(
        [
            {"tools": [{"name": "echo", "input": {"text": "hi"}}]},
            {"text": "好了"},
        ],
        _get_loop,
    )
    config = AgentConfig(
        model="scripted",
        max_turns=10,
        checkpoint_store=store,
        run_id="r",
        model_retry=RetryPolicy(base_delay=0.0, jitter=0.0),
    )
    loop = ReActLoop(model=good, registry=registry, config=config)
    holder["loop"] = loop
    resumed = loop.resume(failed.checkpoint)

    assert resumed.stop_reason == STOP_COMPLETED
    # 第一轮说话时还挂着上一次失败的原因；它被这一轮推翻之后就不该再挂着。
    assert good.seen == ["api_error", None], good.seen


# --- 工具失败不触发模型重试 -------------------------------------------------


def test_a_failing_tool_does_not_trigger_a_model_retry():
    """工具失败 -> 回灌错误观察 -> **下一轮**再问模型。

    那不是重试：重试是同一轮里再问一次，工具失败是换一轮。
    轨迹里不该出现「重试」的 warning。
    """
    registry = ToolRegistry()

    @registry.tool(
        "boom",
        "必定失败。",
        {"type": "object", "properties": {}, "required": []},
    )
    def boom(args):
        raise RuntimeError("工具炸了")

    model = _FlakyModel(
        [
            {"tools": [{"name": "boom", "input": {}}]},
            {"text": "我看到了那个错误"},
        ],
        ModelRateLimitError("永远不触发"),
        fail_times=0,
    )
    config = AgentConfig(
        model="scripted",
        max_turns=5,
        model_retry=RetryPolicy(base_delay=0.0, jitter=0.0),
    )
    result = ReActLoop(model=model, registry=registry, config=config).run("任务")

    assert result.stop_reason == STOP_COMPLETED
    assert model.calls == 2, "工具失败后是**下一轮**，不是同一轮重试"
    assert _warnings(result.trajectory) == [], "工具失败不该产生重试 warning"


# --- 策略本身 ---------------------------------------------------------------


def test_the_backoff_grows_and_is_capped():
    """退避递增，但**必须有上限**：没有上限的话第 10 次失败要等 512 秒。"""
    policy = RetryPolicy(base_delay=1.0, multiplier=2.0, max_delay=8.0, jitter=0.0)

    assert [policy.delay_for(n) for n in (1, 2, 3, 4, 5)] == [1.0, 2.0, 4.0, 8.0, 8.0]


def test_the_jitter_keeps_the_delay_within_bounds():
    """抖动是 ±jitter 的比例——避免所有客户端同时重试（惊群）。"""
    policy = RetryPolicy(base_delay=2.0, multiplier=1.0, max_delay=10.0, jitter=0.2)

    for _ in range(50):
        delay = policy.delay_for(1)
        assert 1.6 <= delay <= 2.4, delay


def test_only_worth_retrying_errors_are_retryable():
    assert is_retryable(ModelRateLimitError("429")) is True
    assert is_retryable(ModelServerError("503")) is True
    assert is_retryable(ModelConnectionError("连不上")) is True
    assert is_retryable(TimeoutError("超时")) is True
    assert is_retryable(ConnectionError("连不上")) is True

    assert is_retryable(ModelAuthError("401")) is False
    assert is_retryable(ModelBadRequestError("400")) is False
    assert is_retryable(RuntimeError("网络抖了")) is False
    assert is_retryable(ValueError("什么")) is False


def test_call_with_retry_sleeps_between_attempts():
    """两次失败 -> 睡两次，间隔按退避来。"""
    slept: list[float] = []
    calls: list[int] = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise ModelRateLimitError("429")
        return "成了"

    result = call_with_retry(
        flaky,
        policy=RetryPolicy(base_delay=1.0, multiplier=2.0, jitter=0.0),
        sleep=slept.append,
    )

    assert result == "成了"
    assert len(calls) == 3
    assert slept == [1.0, 2.0]


def test_call_with_retry_does_not_sleep_when_it_gives_up():
    """不可重试的异常 -> **立刻**抛出去，不睡。"""
    slept: list[float] = []

    def broken():
        raise ModelAuthError("401")

    with pytest.raises(ModelAuthError):
        call_with_retry(
            broken,
            policy=RetryPolicy(base_delay=1.0),
            sleep=slept.append,
        )

    assert slept == [], "不可重试就不该等"


def test_call_with_retry_reports_every_attempt():
    """每一次重试都要报告一次——失败必须看得见。"""
    seen: list[tuple[int, str, float]] = []

    def flaky():
        if len(seen) < 2:
            raise ModelRateLimitError("429")
        return "成了"

    call_with_retry(
        flaky,
        policy=RetryPolicy(base_delay=0.5, jitter=0.0),
        on_retry=lambda attempt, exc, delay: seen.append((attempt, type(exc).__name__, delay)),
        sleep=lambda _s: None,
    )

    assert [(a, kind) for a, kind, _ in seen] == [(1, "ModelRateLimitError"), (2, "ModelRateLimitError")]
    assert [d for _, _, d in seen] == [0.5, 1.0]
