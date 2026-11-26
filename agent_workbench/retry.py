"""模型调用失败要不要重试、隔多久重试。

**重试的是模型调用，不是工具。** 这两件事必须分清（ADR-0003）：

  * **工具失败**：永不自动重试。工具可能已经产生了副作用，
    再来一次就是把副作用做两遍（删了两次文件、发了两条消息）。
  * **模型调用失败**：此刻**一个工具都还没被执行过**
    （工具调用是模型**返回**之后才执行的），所以重试不会重复任何副作用。

**只重试「认得出来、且值得重试」的错误**：429 / 5xx / 超时 / 连不上。
401（key 写错了）、400（请求不合法）重试多少次都一样；
认不出来的异常更不该重试——不认识就别替人做主。

**重试放在循环这一侧，不放在适配器里**：适配器里重试 = 重试**看不见**，
而这个仓库的第一原则是「失败要被看见」。每次重试都往轨迹里记一条 warning。
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Any, Callable

from .errors import ModelError

__all__ = [
    "RetryPolicy",
    "call_with_retry",
    "is_retryable",
]


@dataclass(frozen=True)
class RetryPolicy:
    """重试策略。

    `max_attempts` 是**总尝试次数**（第一次算第 1 次）——不是「重试几次」。
    3 = 最多试 3 次 = 连着失败两次之后还有第 3 次机会。

    `jitter` 是抖动的**比例**（0.2 = ±20%）：所有客户端同时被限流时，
    大家一起等同样久再一起冲过去，就是**惊群**。
    """

    max_attempts: int = 3
    base_delay: float = 1.0
    multiplier: float = 2.0
    max_delay: float = 30.0
    jitter: float = 0.2

    def delay_for(self, attempt: int) -> float:
        """第 `attempt` 次失败之后该等多久（秒）。

        `attempt` 从 1 起：第 1 次失败等 `base_delay`，第 2 次等
        `base_delay * multiplier`……**封顶 `max_delay`**，
        再乘一个抖动。

        **封顶是必须的**：没有封顶的话，第 10 次失败要等
        `1 * 2^9 = 512` 秒——比很多部署方的整个超时还长。
        """
        if attempt < 1:
            attempt = 1
        raw = self.base_delay * (self.multiplier ** (attempt - 1))
        capped = min(raw, self.max_delay)
        if self.jitter <= 0:
            return capped
        factor = 1.0 + random.uniform(-self.jitter, self.jitter)
        return max(0.0, capped * factor)


def is_retryable(exc: BaseException) -> bool:
    """这条异常值不值得重试。

    **只有两类重试**：
      * `ModelError` 且 `retryable=True`（429 / 5xx / 超时 / 连不上）；
      * 内置的 `TimeoutError` / `ConnectionError`。

    **其它一切都不重试**——包括裸的 `RuntimeError`。
    一个「不知道是什么」的异常重试三次，往往只是把同一个故障重复三遍，
    还会让人以为「重试机制有问题」（其实是那个异常根本不该重试）。
    """
    if isinstance(exc, ModelError):
        return exc.retryable
    # 内置的两个：网络断了、读超时。厂商 SDK 自己的超时异常已经被
    # 翻译成 `ModelConnectionError` 了（retryable=True）。
    return isinstance(exc, (TimeoutError, ConnectionError))


def call_with_retry(
    fn: Callable[[], Any],
    *,
    policy: RetryPolicy,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """调 `fn`；失败了按策略再来。

    `on_retry(attempt, exc, delay)` 在**每一次重试之前**被调用一次——
    那是「把这次失败记进轨迹」的地方（`retryable` 的错误必须看得见）。

    `sleep` 可注入：测试用它当假的，不真的等。

    重试全部失败 -> **原样抛出最后一个异常**。调用方（循环）照旧
    把它记成 `api_error`，**停止原因的分类一个字都不变**（ADR-0006：
    `api_error` 是可续跑类，人还可以 `resume()` 再试）。
    """
    attempts = max(1, policy.max_attempts)
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:
            # 不可重试，或已经是最后一次 -> 原样抛出去。
            if not is_retryable(exc) or attempt >= attempts:
                raise
            delay = policy.delay_for(attempt)
            if on_retry is not None:
                on_retry(attempt, exc, delay)
            sleep(delay)
    # 走不到这里（每轮要么返回要么抛）——但类型检查器需要一句收尾：
    raise AssertionError("unreachable: call_with_retry 一定返回或抛出")
