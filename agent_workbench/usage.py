"""token 怎么算，成本怎么算。

**为什么单独一个模块**：token 计数在轨迹里，金额在价格表里，
两者要在一处合账——分开放的话，「这次运行花了多少钱」只能靠人自己算。

**两个立场**：

  1. **算不出来就说算不出来**（`cost_usd is None`）。
     报 0 是在撒谎：0 会被读成「这次免费」，
     而真相是「这个模型没有价格」。**token 数照样记**——
     钱算不出来，消耗是实打实的。
  2. **价格表是带日期的快照，不是承诺**。厂商随时会调价，
     所以每一条价格都带 `as_of`（快照日期）与 `source`（厂商定价页）。
     算出来的金额是「按这个价目表算的这次运行的 token 花费」，**不是账单**。

**峰谷价**：DeepSeek 有高峰 / 闲时两套价（高峰是闲时的两倍）。
写死一个数，一半时间是错的——所以价格条目上可以挂一个 `RateWindow`
（UTC 的小时 + 星期几），`price_for()` 按时刻挑价。

**缓存命中**：命中缓存的输入 token 便宜几十倍。
不区分，成本可能差一个数量级——所以 `Usage` 把「输入」拆成
「命中缓存」与「没命中」两笔，分别按各自的价算。

**输入 token 的口径**：`Usage.input_tokens` 是**输入 token 总量**
（含命中缓存的那部分），`cached_input_tokens` 是其中的命中数。
两个厂商的报法不一样（Anthropic 的 `input_tokens` 不含缓存读取，
DeepSeek 的 `prompt_tokens` 含缓存命中），**归一化在适配器里做**——
只有适配器知道厂商的形状（见 `models.py`）。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping

#: 内置价格表的快照日期。厂商调价后这里要跟着改——
#: **它是一个事实的记录，不是对价格的承诺**。
PRICE_AS_OF = "2026-11-26"

#: 各厂商的定价页（价格从哪儿抄来的）。
PRICE_SOURCE = {
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
    "deepseek": "https://api-docs.deepseek.com/quick_start/pricing",
}

#: 环境变量名：用来覆盖内置价格表。
PRICE_ENV_VAR = "AGENT_WORKBENCH_PRICES"


# ---------------------------------------------------------------------------
# 价格
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Price:
    """一个模型在某一套价目下的单价（美元 / 100 万 token）。

    `cached_input_per_mtok` 是**缓存命中**的输入价；
    `None` = 厂商不单独计缓存价（按输入价算，偏保守——宁可高估）。
    """

    input_per_mtok: float
    output_per_mtok: float
    cached_input_per_mtok: float | None = None
    as_of: str = PRICE_AS_OF
    source: str = ""

    def cost(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: int = 0,
    ) -> float:
        """算这一笔的金额（美元）。

        **命中数不会超过输入总数**：脏数据（自己 new 出来的 Usage、
        旧检查点里对不上的数）不该让金额变成负数。
        """
        hit = max(0, min(cached_input_tokens, input_tokens))
        miss = max(0, input_tokens - hit)
        cached_price = (
            self.cached_input_per_mtok
            if self.cached_input_per_mtok is not None
            else self.input_per_mtok
        )
        total = miss * self.input_per_mtok / 1_000_000
        total += hit * cached_price / 1_000_000
        total += max(0, output_tokens) * self.output_per_mtok / 1_000_000
        return total


@dataclass(frozen=True)
class RateWindow:
    """一段「用另一套价」的时段。

    `hours` 是 **UTC** 的小时（0-23），`weekdays` 是星期几
    （0 = 周一，与 `datetime.weekday()` 一致）。
    """

    hours: tuple[int, ...]
    weekdays: tuple[int, ...]
    price: Price

    def covers(self, when: datetime) -> bool:
        return when.weekday() in self.weekdays and when.hour in self.hours


@dataclass(frozen=True)
class PriceEntry:
    """价格表里的一条：基础价 + 可选的高峰时段。"""

    price: Price
    peak: RateWindow | None = None


# -- Anthropic -------------------------------------------------------------
# 价格抄自 platform.claude.com/docs/en/about-claude/pricing（快照见 PRICE_AS_OF）。
# 缓存命中价 = 官方口径的 cache read（0.1 倍输入价）。

_ANTHROPIC = {
    "claude-opus-5": Price(5.00, 25.00, 0.50, source=PRICE_SOURCE["anthropic"]),
    "claude-opus-5-5": Price(4.00, 20.00, 0.20, source=PRICE_SOURCE["anthropic"]),
    "claude-sonnet-5": Price(2.00, 10.00, 0.20, source=PRICE_SOURCE["anthropic"]),
    "claude-sonnet-5-5": Price(2.00, 10.00, 0.10, source=PRICE_SOURCE["anthropic"]),
    # Haiku 5.5 的输入价按提示长度分档（<=100K 是 $0.10，更长是 $0.50）。
    # 这里取**低档**：本工作台的提示词远不到 100K token。
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, source=PRICE_SOURCE["anthropic"]),
    "claude-haiku-4-5": Price(1.00, 5.00, 0.10, source=PRICE_SOURCE["anthropic"]),
    "claude-fable-5-1": Price(10.00, 50.00, 0.25, source=PRICE_SOURCE["anthropic"]),
}

# -- DeepSeek --------------------------------------------------------------
# 价格抄自 api-docs.deepseek.com/quick_start/pricing（快照见 PRICE_AS_OF）。
# **高峰 = 闲时的两倍**：高峰时段是 UTC 工作日 01:00-04:00 与 06:00-10:00。
#
# 官方口径里「公共假日不算高峰」——本模块**不查假日表**：
# 假日按普通工作日算（也就是按高峰价算）。
# 代价是假日那两小时最多高估一倍，偏保守（宁可高估，不要低估）。

_DS_PEAK_HOURS = (1, 2, 3, 6, 7, 8, 9)
_DS_PEAK_WEEKDAYS = (0, 1, 2, 3, 4)

_DS_FLASH_OFF = Price(0.15, 0.60, 0.003, source=PRICE_SOURCE["deepseek"])
_DS_FLASH_PEAK = Price(0.30, 1.20, 0.006, source=PRICE_SOURCE["deepseek"])
_DS_PRO_OFF = Price(0.66, 1.98, 0.022, source=PRICE_SOURCE["deepseek"])
_DS_PRO_PEAK = Price(1.32, 3.96, 0.044, source=PRICE_SOURCE["deepseek"])

_DEEPSEEK = {
    "deepseek-flash": PriceEntry(
        price=_DS_FLASH_OFF,
        peak=RateWindow(_DS_PEAK_HOURS, _DS_PEAK_WEEKDAYS, _DS_FLASH_PEAK),
    ),
    "deepseek-v4-pro": PriceEntry(
        price=_DS_PRO_OFF,
        peak=RateWindow(_DS_PEAK_HOURS, _DS_PEAK_WEEKDAYS, _DS_PRO_PEAK),
    ),
}

#: 内置价格表：模型名 -> 价格条目。
#:
#: Anthropic 没有峰谷价，条目就是一条平价；
#: DeepSeek 有，条目上挂着高峰时段。
PRICE_TABLE: dict[str, PriceEntry] = {
    **{name: PriceEntry(price=price) for name, price in _ANTHROPIC.items()},
    **_DEEPSEEK,
}

#: 别名 -> 规范模型名。
#:
#: `deepseek-chat` / `deepseek-reasoner` 已于 2026-07-24 退役，
#: 现在路由到 `deepseek-flash`（旧名仍能跑，README 里那条命令不用改）。
#: `deepseek-v4-flash` 是更早的别名，同样按 flash 的价算。
MODEL_ALIASES: dict[str, str] = {
    "deepseek-chat": "deepseek-flash",
    "deepseek-reasoner": "deepseek-flash",
    "deepseek-v4-flash": "deepseek-flash",
    "deepseek-v4-flash-vision-exp": "deepseek-flash",
}


def price_override_problem() -> str | None:
    """环境变量里的价格覆盖是不是坏的。坏的话说一句，**不静默忽略**。

    价格覆盖写错了却没人吭声 = 用户以为自己按自定义价算的，
    实际算的是内置价——那笔账对不上。
    """
    raw = os.environ.get(PRICE_ENV_VAR, "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return f"{PRICE_ENV_VAR} 不是合法 JSON（{exc}）"
    if not isinstance(data, dict):
        return f"{PRICE_ENV_VAR} 必须是一个 JSON 对象"
    for model, entry in data.items():
        if not isinstance(entry, dict):
            return f"{PRICE_ENV_VAR} 里 {model!r} 的价格必须是一个对象"
        for key in ("input", "output"):
            value = entry.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                return f"{PRICE_ENV_VAR} 里 {model!r} 的 {key} 必须是数字"
    return None


def _load_price_overrides() -> dict[str, PriceEntry]:
    """读环境变量里的价格覆盖。

    覆盖**整个条目**：给了就是一套平价（不再分峰谷）——
    覆盖表通常来自用户自己签的价，峰谷那套规则对他们没有意义。

    坏数据不抛异常（不该因为价格写错就让整次运行崩掉），
    但 `price_override_problem()` 会把话说出来。
    """
    raw = os.environ.get(PRICE_ENV_VAR, "").strip()
    if not raw or price_override_problem() is not None:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:  # pragma: no cover - 上面已经查过了
        return {}
    out: dict[str, PriceEntry] = {}
    for model, entry in data.items():
        out[str(model)] = PriceEntry(
            price=Price(
                input_per_mtok=float(entry.get("input", 0.0)),
                output_per_mtok=float(entry.get("output", 0.0)),
                cached_input_per_mtok=(
                    float(entry["cached"]) if entry.get("cached") is not None else None
                ),
                as_of=PRICE_AS_OF,
                source=f"{PRICE_ENV_VAR}（环境变量覆盖）",
            )
        )
    return out


def price_table() -> dict[str, PriceEntry]:
    """当前生效的价格表：内置表 + 环境变量覆盖。"""
    table = dict(PRICE_TABLE)
    table.update(_load_price_overrides())
    return table


def _resolve(model: str, table: Mapping[str, PriceEntry]) -> PriceEntry | None:
    """按名字找到价格条目：精确 -> 别名 -> 最长前缀。

    **最长前缀**是为了认得带日期后缀的模型 id
    （`claude-opus-5-20260101`、`claude-haiku-4-5-20251001`），
    同时不认错 `claude-opus-5-5`（它比 `claude-opus-5` 更长，优先命中它）。
    """
    entry = table.get(model)
    if entry is not None:
        return entry
    canonical = MODEL_ALIASES.get(model)
    if canonical is not None:
        entry = table.get(canonical)
        if entry is not None:
            return entry
    candidates = [key for key in table if model.startswith(key)]
    if not candidates:
        return None
    return table[max(candidates, key=len)]


def price_for(
    model: str,
    *,
    when: datetime | None = None,
    table: Mapping[str, PriceEntry] | None = None,
) -> Price | None:
    """这个模型在**这一刻**该用哪套价。

    `when` 缺省是「现在」（UTC）。认不出来的模型返回 `None`
    ——**不是 0**：0 会被读成「免费」。
    """
    table = table if table is not None else price_table()
    entry = _resolve(model, table)
    if entry is None:
        return None
    when = when or datetime.now(timezone.utc)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    if entry.peak is not None and entry.peak.covers(when):
        return entry.peak.price
    return entry.price


# ---------------------------------------------------------------------------
# 用量
# ---------------------------------------------------------------------------

@dataclass
class ModelTokens:
    """一个模型烧掉的 token。"""

    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_input_tokens": self.cached_input_tokens,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelTokens":
        if not isinstance(data, Mapping):
            raise ValueError(f"token 统计必须是一个对象，得到 {type(data).__name__}")
        out = cls()
        for key in ("input_tokens", "output_tokens", "cached_input_tokens"):
            value = data.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} 必须是整数，得到 {value!r}")
            if value < 0:
                raise ValueError(f"{key} 不能是负数，得到 {value!r}")
            setattr(out, key, value)
        return out


@dataclass
class Usage:
    """一次运行烧掉的 token（按模型分开记）。

    **按模型分开**是因为价格按模型算：续跑时换了模型（只有显式
    绕过漂移核对才可能），两边的 token 不能混进同一笔账。

    **金额是算出来的，不是记下来的**（`cost_usd` 是属性）：
    价格会变，而 token 不会——所以检查点里只存 token，
    金额在报出来的时候按**当前**价格表算。
    """

    tokens_by_model: dict[str, ModelTokens] = field(default_factory=dict)

    # -- 累加 ---------------------------------------------------------------

    def add(
        self,
        *,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
    ) -> None:
        """记一笔消耗。"""
        key = model or "（未知模型）"
        tokens = self.tokens_by_model.setdefault(key, ModelTokens())
        tokens.input_tokens += max(0, int(input_tokens))
        tokens.output_tokens += max(0, int(output_tokens))
        tokens.cached_input_tokens += max(0, int(cached_input_tokens))

    # -- 汇总 ---------------------------------------------------------------

    @property
    def input_tokens(self) -> int:
        return sum(t.input_tokens for t in self.tokens_by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(t.output_tokens for t in self.tokens_by_model.values())

    @property
    def cached_input_tokens(self) -> int:
        return sum(t.cached_input_tokens for t in self.tokens_by_model.values())

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def models(self) -> list[str]:
        return sorted(self.tokens_by_model)

    # -- 金额 ---------------------------------------------------------------

    @property
    def cost_usd(self) -> float | None:
        """这次运行的 token 折合多少钱（美元）。

        **认不出来的模型 -> `None`**（不是 0）。
        """
        return estimate_cost(self)

    @property
    def unpriced_models(self) -> list[str]:
        """哪些模型的价格表里没有。"""
        table = price_table()
        return [m for m in self.models if _resolve(m, table) is None]

    # -- 序列化 -------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens_by_model": {
                model: tokens.to_dict() for model, tokens in sorted(self.tokens_by_model.items())
            }
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Usage":
        """从序列化结果还原。

        **形状不对就抛 ValueError**：用量是账，账错了不能糊过去。
        """
        if not isinstance(data, Mapping):
            raise ValueError(f"用量必须是一个对象，得到 {type(data).__name__}")
        raw = data.get("tokens_by_model")
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"tokens_by_model 必须是一个对象，得到 {type(raw).__name__}")
        usage = cls()
        for model, tokens in raw.items():
            usage.tokens_by_model[str(model)] = ModelTokens.from_dict(tokens)
        return usage

    # -- 呈现 ---------------------------------------------------------------

    def render(self) -> str:
        """一行人话：token 怎么分的、钱是多少。"""
        return f"{self.token_text()} | {self.cost_text()}"

    def token_text(self) -> str:
        """token 的分账：输入 / 输出 / 缓存命中。"""
        parts = [
            f"输入 {self.input_tokens}",
            f"输出 {self.output_tokens}",
        ]
        if self.cached_input_tokens:
            parts.append(f"缓存命中 {self.cached_input_tokens}")
        return " / ".join(parts)

    def cost_text(self) -> str:
        """金额（带「成本: 」标签）。算不出来就说算不出来（**不报 0**）。"""
        return f"成本: {self.amount_text()}"

    def amount_text(self) -> str:
        """金额本身，**不带标签**。

        轨迹那一行自带上下文（`| 成本: $0.0016`），
        而命令行那一行自带 `[成本]` 前缀——
        两处都带标签会变成「[成本] 成本: $0.0016」。
        """
        cost = self.cost_usd
        if cost is None:
            unknown = "、".join(self.unpriced_models) or "（未知）"
            return f"未知（模型 {unknown} 不在价格表里）"
        as_of = self.price_as_of
        suffix = f"（价格快照 {as_of}）" if as_of else ""
        return f"${cost:.4f}{suffix}"

    @property
    def price_as_of(self) -> str:
        """用的价格表的快照日期（认不出来的模型没有日期）。"""
        table = price_table()
        dates = []
        for model in self.models:
            entry = _resolve(model, table)
            if entry is None:
                continue
            dates.append(entry.price.as_of)
        return max(dates) if dates else ""


def estimate_cost(
    usage: Usage,
    *,
    when: datetime | None = None,
    table: Mapping[str, PriceEntry] | None = None,
) -> float | None:
    """这次运行折合多少钱（美元）。

    **只要有一个模型的价格表里没有，整体就是 `None`**：
    报一个「已知部分」的总数会让人以为那是全部——
    那是在撒谎（ADR-0015）。
    """
    table = table if table is not None else price_table()
    total = 0.0
    for model, tokens in usage.tokens_by_model.items():
        price = price_for(model, when=when, table=table)
        if price is None:
            return None
        total += price.cost(
            input_tokens=tokens.input_tokens,
            output_tokens=tokens.output_tokens,
            cached_input_tokens=tokens.cached_input_tokens,
        )
    return total


__all__ = [
    "MODEL_ALIASES",
    "PRICE_AS_OF",
    "PRICE_ENV_VAR",
    "PRICE_SOURCE",
    "PRICE_TABLE",
    "ModelTokens",
    "Price",
    "PriceEntry",
    "RateWindow",
    "Usage",
    "estimate_cost",
    "price_for",
    "price_override_problem",
    "price_table",
]
