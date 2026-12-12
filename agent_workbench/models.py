"""模型适配层：唯一知道厂商 wire 形状的地方。

适配器做两件事：
  1. 把消息缓冲区与工具注册表渲染成本厂商的形状
     （render_messages / render_tools）；
  2. 把厂商响应翻译成统一的 ModelResponse。

循环本身不认识任何厂商——换厂商只换适配器，不动循环。
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass, field
from typing import Any

try:  # pragma: no cover - 取决于运行环境
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None  # type: ignore[assignment]

try:  # pragma: no cover - DeepSeek 走 OpenAI 兼容接口
    import openai
except ImportError:  # pragma: no cover
    openai = None  # type: ignore[assignment]

from .config import DEFAULT_MODEL
from .errors import (
    ModelAuthError,
    ModelConnectionError,
    ModelRateLimitError,
    classify,
)
from .messages import MessageBuffer, ToolCall
from .tools import ToolRegistry

# ---------------------------------------------------------------------------
# 5. 模型适配层
# ---------------------------------------------------------------------------

@dataclass
class ModelRequest:
    system: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]


@dataclass
class ModelResponse:
    text: str = ""
    thinking: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    # `input_tokens` 是**输入 token 总量**（含命中缓存的那部分），
    # `cached_input_tokens` 是其中命中缓存的数量。
    #
    # **两个厂商的报法不一样**（Anthropic 的 `input_tokens` 不含
    # 缓存读取，DeepSeek 的 `prompt_tokens` 含缓存命中），
    # **归一化在适配器里做**——只有适配器知道厂商的形状。
    # 循环拿到的永远是同一套口径（见 `usage.py`）。
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    stop_reason: str = ""
    stop_details: Any = None
    raw_blocks: list[dict[str, Any]] | None = None


class Model:
    """模型适配器的最小接口。

    适配器负责两件事：
      1. 把消息缓冲区与工具注册表渲染成**本厂商**的 wire 形状
         （render_messages / render_tools）；
      2. 把厂商响应翻译成 ModelResponse。
    循环本身不认识任何厂商——换厂商只换适配器，不动循环。
    """

    name = "model"

    #: 我报回来的 token 数是**真实测量**吗？
    #:
    #: 「服务端把提示词截断了没有」这一整套推断（截断检测、按容量裁历史、
    #: 瘦身工具定义）全靠这个数作依据——它是服务端对**这一次请求**的计量。
    #: 离线脚本模型报的是一个固定值，不是测量：拿它去跟「我们发过去多大」比，
    #: 会得出「服务端装不下」这种**假结论**（见 ADR-0040）。
    #:
    #: 只有适配器知道自己报的是什么数，所以这个口径由适配器声明。
    reports_real_usage = True

    def render_messages(self, buffer: MessageBuffer) -> list[dict[str, Any]]:  # pragma: no cover - 抽象
        raise NotImplementedError

    def render_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:  # pragma: no cover - 抽象
        raise NotImplementedError

    def complete(self, request: ModelRequest) -> ModelResponse:  # pragma: no cover - 抽象
        raise NotImplementedError


class AnthropicModel(Model):
    """真实的 Anthropic Messages API 适配器。

    使用 claude-opus-5；默认开启服务端 refusal fallback（安全分类器拒答时
    自动降级），若账号不支持该 beta 则自动退回普通 messages.create。
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        client: Any | None = None,
        max_tokens: int = 16000,
        server_side_fallback: bool = True,
    ) -> None:
        if anthropic is None:
            raise RuntimeError("需要安装 anthropic SDK：pip install anthropic")
        self.name = model
        self.max_tokens = max_tokens
        self.server_side_fallback = server_side_fallback
        self._client = client or anthropic.Anthropic()

    # -- Anthropic wire 形状 ------------------------------------------------

    def render_messages(self, buffer: MessageBuffer) -> list[dict[str, Any]]:
        return buffer.to_anthropic_messages()

    def render_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        return registry.anthropic_specs()

    def complete(self, request: ModelRequest) -> ModelResponse:
        kwargs: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self.max_tokens,
            "system": request.system,
            "messages": request.messages,
            "tools": request.tools,
        }
        try:
            response = self._call(kwargs)
        except Exception as exc:  # noqa: BLE001 - 翻译成能照着做的提示
            raise self._translate_error(exc) from exc

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        raw_blocks: list[dict[str, Any]] = []
        for block in response.content:
            raw: dict[str, Any] = getattr(block, "model_dump", lambda: {})()
            if raw:
                raw_blocks.append(raw)
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "thinking":
                thinking_parts.append(getattr(block, "thinking", "") or "")
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, input=dict(block.input)))

        usage = response.usage
        # Anthropic 报的是「**没命中缓存**的输入」+「缓存读取」两块，
        # 归一化成「输入总量」+「其中命中多少」。
        cached = getattr(usage, "cache_read_input_tokens", 0) or 0
        fresh = getattr(usage, "input_tokens", 0) or 0
        return ModelResponse(
            text="\n".join(p for p in text_parts if p).strip(),
            thinking="\n".join(p for p in thinking_parts if p).strip() or None,
            tool_calls=tool_calls,
            input_tokens=fresh + cached,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
            cached_input_tokens=cached,
            stop_reason=getattr(response, "stop_reason", "") or "",
            stop_details=getattr(response, "stop_details", None),
            raw_blocks=raw_blocks or None,
        )

    # -- 内部 ---------------------------------------------------------------

    def _call(self, kwargs: dict[str, Any]) -> Any:
        """真正发出去的那次调用（beta 端点 + 降级到普通端点）。

        **单独一个方法**：翻译异常的那层要在**外面**包住整个调用，
        而 beta 降级要在这**里面**——降级换的是**请求形状**，
        不是「失败了就再来一次」（见 ADR-0013：形状降级不是重试）。
        """
        if self.server_side_fallback:
            try:
                return self._client.beta.messages.create(
                    **kwargs,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                )
            except anthropic.BadRequestError:
                # 账号/区域不支持该 beta 时退回普通端点
                return self._client.messages.create(**kwargs)
        return self._client.messages.create(**kwargs)

    @staticmethod
    def _translate_error(exc: BaseException) -> BaseException:
        """把 Anthropic 异常翻译成一句能照着做的提示。

        **这一层以前是空的**——Anthropic 适配器把厂商异常原样抛出，
        于是循环只知道「api_error」，分不出「key 写错了」（改配置才对）
        和「限流了」（等一会儿再来才对）。

        **提示文字一个字节都不改**：那句「请检查 ANTHROPIC_API_KEY」
        才是运维真正用得上的东西——换了个异常类型不该把文案弄丢。
        """
        name = type(exc).__name__
        if name == "AuthenticationError":
            return ModelAuthError(
                f"Anthropic 拒绝了该 API key（401）：{exc}。"
                "请检查 ANTHROPIC_API_KEY 是否写对、是否已失效或被撤销。"
            )
        if name == "PermissionDeniedError":
            return ModelAuthError(
                f"Anthropic 拒绝了该请求（403）：{exc}。请检查这个 key 是否有权访问该模型。"
            )
        if name == "RateLimitError":
            return ModelRateLimitError(
                f"Anthropic 限流（429）：{exc}。稍后重试，或降低并发/轮次预算。"
            )
        if name in {
            "APITimeoutError",
            "APIConnectionError",
            "ConnectError",
            "ConnectTimeout",
            "ReadTimeout",
            "Timeout",
            "TimeoutException",
        }:
            return ModelConnectionError(
                f"连不上 Anthropic（{name}）：{exc}。请检查网络与代理设置。"
            )
        # 名字不认识，但状态码认识：照样分类——只是没有厂商专属的运维提示。
        cls = classify(exc)
        if cls is not None:
            return cls(f"{type(exc).__name__}: {exc}")
        # 真的认不出来 -> 原样抛出：**不重试**。不认识就别替人做主。
        return exc


def _has_reasoning(messages: list[dict[str, Any]]) -> bool:
    return any("reasoning_content" in m for m in messages)


def _strip_reasoning(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """去掉所有消息里的 reasoning_content。

    DeepSeek 的深度思考模型在不同版本/部署上对「回传思维链」的处理不一致：
    有的接受，有的直接 400。回传失败时退回到不回传，代价只是思维链不再
    连续，胜过整轮任务直接失败。
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        if "reasoning_content" not in m:
            out.append(m)
            continue
        stripped = {k: v for k, v in m.items() if k != "reasoning_content"}
        if stripped.get("content") is None and not stripped.get("tool_calls"):
            # 只剩思维链的助手消息，去掉思维链后必须留一个非 null 的 content
            stripped["content"] = ""
        out.append(stripped)
    return out


class DeepSeekModel(Model):
    """DeepSeek 适配器（OpenAI 兼容的 chat-completions 接口）。

    DeepSeek 的接口形状与 OpenAI 一致：
      * 工具定义 `{"type":"function","function":{name, description, parameters}}`；
      * 助手回合 `message.tool_calls = [{"id","type":"function","function":{"name","arguments"}}]`，
        其中 `arguments` 是 **JSON 字符串**；
      * 工具结果 `{"role":"tool","tool_call_id":..., "content":...}`；
      * 思维链走 `message.reasoning_content`（deepseek-reasoner）。

    与 Anthropic 形状的差异（这正是“不能混用 schema”的原因）都在
    `render_messages` / `render_tools` 里显式转换，循环不需要改动。

    实测要点（DeepSeek 侧的行为差异，已在代码里兜住）：
      * `arguments` 偶发为空串或非法 JSON —— 解析失败时不当成合法调用，
        而是回灌一条错误观察，让模型自己改参数；
      * 一次可以返回多个 tool_calls（并行工具调用），本循环按顺序执行、
        逐条回灌，语义等价；
      * 深度思考模型的 reasoning_content 会被原样带回下一轮，保持推理连续。
    """

    def __init__(
        self,
        model: str | None = None,
        client: Any | None = None,
        base_url: str | None = None,
        max_tokens: int = 8192,
        temperature: float = 0.0,
        api_key: str | None = None,
    ) -> None:
        self.name = model or os.environ.get("DEEPSEEK_MODEL") or "deepseek-chat"
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.base_url = (
            base_url or os.environ.get("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
        )
        self._client = client if client is not None else self._build_client(api_key)

    def _build_client(self, api_key: str | None) -> Any:
        if openai is None:
            raise RuntimeError(
                "需要安装 openai SDK（DeepSeek 走 OpenAI 兼容接口）：pip install openai"
            )
        key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError(
                "缺少 DeepSeek 凭证：请设置环境变量 DEEPSEEK_API_KEY，"
                "或在脚本同目录建一个 .env 写一行 DEEPSEEK_API_KEY=sk-..."
            )
        kwargs: dict[str, Any] = {"api_key": key, "base_url": self.base_url}
        # 某些本机代理（Windows 注册表里的 http/https proxy）会在 CONNECT 隧道
        # 建立时重置连接，表现为 httpx.ConnectError [WinError 10054]。
        # 设 DEEPSEEK_NO_PROXY=1 可让本客户端绕过系统代理直连；
        # 反过来，需要走代理才能访问 DeepSeek 的地区就别设这个变量。
        if os.environ.get("DEEPSEEK_NO_PROXY", "").strip().lower() in {"1", "true", "yes", "on"}:
            try:
                import httpx

                kwargs["http_client"] = httpx.Client(trust_env=False, timeout=120.0)
            except ImportError:  # pragma: no cover - httpx 是 openai 的依赖
                pass
        return openai.OpenAI(**kwargs)

    # -- OpenAI 兼容 wire 形状 ---------------------------------------------

    def render_messages(self, buffer: MessageBuffer) -> list[dict[str, Any]]:
        return buffer.to_openai_messages()

    def render_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        return registry.openai_specs()

    def complete(self, request: ModelRequest) -> ModelResponse:
        messages = [{"role": "system", "content": request.system}] + request.messages
        try:
            response = self._create(messages, request)
        except Exception as exc:
            # 少数部署/版本不接受把 reasoning_content 原样回传（400）。
            # 这里做的是**请求形状**的降级，不是工具调用的自动重试：
            # 此刻没有任何工具被执行过，因此不违反「错误必须回灌」那条规则。
            if self._is_bad_request(exc) and _has_reasoning(messages):
                try:
                    response = self._create(_strip_reasoning(messages), request)
                except Exception as exc2:
                    raise self._translate_error(exc2) from exc2
            else:
                raise self._translate_error(exc) from exc

        choice = response.choices[0]
        message = choice.message
        text = (getattr(message, "content", "") or "").strip()
        reasoning = (getattr(message, "reasoning_content", "") or "").strip() or None

        tool_calls: list[ToolCall] = []
        for tc in getattr(message, "tool_calls", None) or []:
            fn = tc.function
            raw_args = getattr(fn, "arguments", "") or ""
            parsed: dict[str, Any] = {}
            parse_error: str | None = None
            if raw_args.strip():
                try:
                    loaded = json.loads(raw_args)
                    if isinstance(loaded, dict):
                        parsed = loaded
                    else:
                        parse_error = f"参数不是 JSON 对象，而是 {type(loaded).__name__}"
                except json.JSONDecodeError as exc:
                    parse_error = f"参数不是合法 JSON：{exc}"
            else:
                # 空参数串：可能是模型漏填参数。交给 schema 校验去报错，
                # 让模型看到失败文本，而不是静默当成 {} 执行。
                parse_error = "参数为空（模型没有给出任何参数字段）"
            tool_calls.append(
                ToolCall(
                    # 厂商没给 id 时自己造一个——要**足够**唯一。
                    # 不能用 `f"call_{i}"`，`i` 是**这一轮里**的下标：
                    # 下一轮的 `call_0` 会和上一轮的撞上，
                    # 于是「同一个 tool_use id 出现了不止一次」那条形状规则
                    # 会被触发——**harness 自己造出来的检查点，
                    # 被自己的形状检查判成非法**（跑得出来、恢复不了）。
                    #
                    # 现在用 `uuid4().hex[:12]`：12 个十六进制字符 = 48 bit
                    # 随机数。这是**概率唯一**——碰撞概率可以忽略
                    # （生日界上大约 2^48 次调用才有一次可观的碰撞概率），
                    # 但**不是数学保证**：注释里不写「必须全局唯一」，
                    # 那是在说一件谁也证明不了的事。
                    id=tc.id or f"call_{uuid.uuid4().hex[:12]}",
                    name=fn.name,
                    input=parsed,
                    raw_arguments=raw_args,
                    parse_error=parse_error,
                )
            )

        usage = getattr(response, "usage", None)
        # DeepSeek 的 `prompt_tokens` **已经含**缓存命中的那部分，
        # 缓存命中数单独报在 `prompt_cache_hit_tokens`。
        # 归一化成「输入总量」+「其中命中多少」（与 Anthropic 同一套口径）。
        cached = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
        return ModelResponse(
            text=text,
            thinking=reasoning,
            tool_calls=tool_calls,
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            cached_input_tokens=cached,
            stop_reason=getattr(choice, "finish_reason", "") or "",
        )

    # -- 内部 ---------------------------------------------------------------

    def _create(self, messages: list[dict[str, Any]], request: ModelRequest) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": messages,
            "tools": request.tools,
            "max_tokens": self.max_tokens,
        }
        if "reasoner" not in self.name:
            # 深度思考模型不接受采样参数，显式传 temperature 会被忽略或报错
            kwargs["temperature"] = self.temperature
        return self._client.chat.completions.create(**kwargs)

    @staticmethod
    def _is_bad_request(exc: BaseException) -> bool:
        status = getattr(exc, "status_code", None)
        if status == 400:
            return True
        return type(exc).__name__ in {"BadRequestError", "UnprocessableEntityError"}

    @staticmethod
    def _translate_error(exc: BaseException) -> BaseException:
        """把厂商异常翻译成一句能照着做的提示。

        循环会把任何异常记成 api_error，所以这是唯一能让用户看懂
        「到底是自己没配好还是网络不通」的地方。

        **翻译出来的类型说清「能不能重试」**：401 与 429 都是 RuntimeError，
        但前者重试只是白烧配额（key 写错了要去改配置），
        后者等一会儿就该再试一次（见 ADR-0013）。

        **提示文字一个字节都不改**：那句「请检查 DEEPSEEK_API_KEY」
        才是运维真正用得上的东西——换了个异常类型不该把文案弄丢。
        """
        name = type(exc).__name__
        if name == "AuthenticationError":
            return ModelAuthError(
                f"DeepSeek 拒绝了该 API key（401）：{exc}。"
                "请检查 DEEPSEEK_API_KEY 是否写对、是否已失效或被撤销。"
            )
        if name == "PermissionDeniedError":
            return ModelAuthError(
                f"DeepSeek 拒绝了该请求（403）：{exc}。请检查这个 key 是否有权访问该模型。"
            )
        if name == "RateLimitError":
            return ModelRateLimitError(
                f"DeepSeek 限流（429）：{exc}。稍后重试，或降低并发/轮次预算。"
            )
        if name in {"APITimeoutError", "APIConnectionError", "ConnectError"}:
            return ModelConnectionError(
                f"连不上 DeepSeek（{name}）：{exc}。"
                "请检查网络与 base_url；若本机代理会重置 CONNECT 隧道，"
                "设 NO_PROXY=api.deepseek.com 或 DEEPSEEK_NO_PROXY=1 可直连。"
            )
        # 名字不认识，但状态码认识：照样分类——只是没有厂商专属的运维提示。
        cls = classify(exc)
        if cls is not None:
            return cls(f"{type(exc).__name__}: {exc}")
        # 真的认不出来 -> 原样抛出：**不重试**。不认识就别替人做主。
        return exc


class ScriptedModel(Model):
    """离线确定性模型：按剧本逐回合返回工具调用，用于测试与演示。

    剧本项形如 {"text": "...", "tools": [{"name": ..., "input": {...}}]}。

    **它报回来的 token 数不是测量**：脚本模型没有服务端窗口，
    `input_tokens` 只是一个固定值（剧本里可以逐项覆盖）。
    所以 ``reports_real_usage`` 是 ``False``——服务端窗口那一整套推断
    在它身上没有依据（见 ADR-0040）。
    """

    reports_real_usage = False

    def __init__(self, script: list[dict[str, Any]], name: str = "scripted") -> None:
        self.name = name
        self._script = script
        self._i = 0
        # 每个实例一个短随机 token：tool_call 的 id 必须全局唯一到「跨进程」这一层，
        # 否则跨进程恢复时新实例从 0 重新计数，会和检查点里旧的那次撞 id，
        # 被「同一 tool_use id 不得出现两次」判成 invalid_tool_use。
        self._token = uuid.uuid4().hex[:8]
        self.requests: list[ModelRequest] = []

    def render_messages(self, buffer: MessageBuffer) -> list[dict[str, Any]]:
        return buffer.to_anthropic_messages()

    def render_tools(self, registry: ToolRegistry) -> list[dict[str, Any]]:
        return registry.anthropic_specs()

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if self._i >= len(self._script):
            return ModelResponse(text="（剧本已耗尽）", stop_reason="end_turn")
        item = self._script[self._i]
        self._i += 1
        calls = [
            ToolCall(id=f"call_{self._token}_{self._i}_{j}", name=c["name"], input=c.get("input", {}))
            for j, c in enumerate(item.get("tools", []))
        ]
        return ModelResponse(
            text=item.get("text", ""),
            thinking=item.get("thinking"),
            tool_calls=calls,
            input_tokens=item.get("input_tokens", 120),
            output_tokens=item.get("output_tokens", 40),
            cached_input_tokens=item.get("cached_input_tokens", 0),
            stop_reason=item.get("stop_reason", "tool_use" if calls else "end_turn"),
        )
