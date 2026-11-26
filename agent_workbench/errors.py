"""模型调用失败的错误分类。

**为什么要有这一层**：适配器翻译出来的异常如果只是 `RuntimeError`，
循环就分不出「该重试」和「不该重试」——401（key 写错了）和 429（限流了）
长得一模一样：前者重试三次只是白烧配额，后者不重试就白白失败一次
（见 ADR-0013）。

**为什么继承 `RuntimeError`**：厂商异常历来就被翻译成 `RuntimeError`，
命令行把 `RuntimeError` 打成「配置错误：…」。继承它，
老的断言与老的调用方继续成立。

但**「重试耗尽」不是配置问题**——所以命令行要**先判 `ModelError`**，
再落到通用那一层（`cli.py` 的 except 顺序）。

**认不出来的异常不归这里管**：`classify()` 返回 `None` 时，
那条异常**不会被重试**。不认识就别替人做主（ADR-0003 的同一立场）。
"""

from __future__ import annotations

__all__ = [
    "ModelAuthError",
    "ModelBadRequestError",
    "ModelConnectionError",
    "ModelError",
    "ModelRateLimitError",
    "ModelServerError",
    "classify",
]


class ModelError(RuntimeError):
    """模型调用失败。`retryable` 说清这条能不能重试。

    `kind` 是给人和日志看的分类标签（`rate_limit` / `server` / …），
    不是给代码分支用的——**分支看 `retryable`**。
    """

    retryable: bool = False
    kind: str = "unknown"


class ModelAuthError(ModelError):
    """凭证不对（401 / 403）。

    **不可重试**：key 写错了、过期了、被撤销了——再发一次还是被拒，
    重试只会白烧配额和时间。**该做的是去改配置**。
    """

    kind = "auth"


class ModelBadRequestError(ModelError):
    """请求本身不合法（400）。

    **不可重试**：同样的请求再发一次还是会被拒。要改的是**请求**，
    不是等一会儿再来。
    """

    kind = "bad_request"


class ModelRateLimitError(ModelError):
    """限流（429）。

    **可重试**：等一会儿配额就回来了。这是唯一一个「等一下就好」的失败。
    """

    retryable = True
    kind = "rate_limit"


class ModelServerError(ModelError):
    """厂商服务端故障（5xx）。

    **可重试**：不是我们的问题，等一会儿再试。
    """

    retryable = True
    kind = "server"


class ModelConnectionError(ModelError):
    """连不上 / 超时。

    **可重试**：网络抖一下是常事。
    """

    retryable = True
    kind = "connection"


# 异常**类名** -> 错误类别。
#
# **不 import 厂商 SDK 做 isinstance**：anthropic / openai 都是**可选依赖**，
# 没装的时候也得能分类（自检与离线测试里根本没有它们）。
# 按类名 + status_code 判定，与 `DeepSeekModel._is_bad_request` 的既有做法一致。
_BY_NAME: dict[str, type[ModelError]] = {
    # 认证与权限
    "AuthenticationError": ModelAuthError,
    "PermissionDeniedError": ModelAuthError,
    "ForbiddenError": ModelAuthError,
    # 请求不合法
    "BadRequestError": ModelBadRequestError,
    "UnprocessableEntityError": ModelBadRequestError,
    "InvalidRequestError": ModelBadRequestError,
    # 限流
    "RateLimitError": ModelRateLimitError,
    "TooManyRequests": ModelRateLimitError,
    # 服务端
    "InternalServerError": ModelServerError,
    "ServiceUnavailableError": ModelServerError,
    "ServerError": ModelServerError,
    # 连接
    "APIConnectionError": ModelConnectionError,
    "APITimeoutError": ModelConnectionError,
    "ConnectError": ModelConnectionError,
    "ConnectTimeout": ModelConnectionError,
    "ReadTimeout": ModelConnectionError,
    "Timeout": ModelConnectionError,
    "TimeoutException": ModelConnectionError,
}


def classify(exc: BaseException) -> type[ModelError] | None:
    """把厂商异常归到错误类别。**认不出来就返回 `None`**。

    返回 `None` 意味着「不归我管」——那类异常**不重试**：
    不认识就别替人做主。

    判定顺序：**类名优先，状态码兜底**。
    类名更准（同一个 429 在不同 SDK 里叫不同的名字），
    状态码只是「名字不认识时的第二次尝试」。
    """
    by_name = _BY_NAME.get(type(exc).__name__)
    if by_name is not None:
        return by_name
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and not isinstance(status, bool):
        if status in (401, 403):
            return ModelAuthError
        if status == 400:
            return ModelBadRequestError
        if status == 429:
            return ModelRateLimitError
        if status >= 500:
            return ModelServerError
    return None
