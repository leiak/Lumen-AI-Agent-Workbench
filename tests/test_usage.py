"""token 分账与成本核算。

**要盯住的四件事**：

  1. **算不出来就说算不出来**（`cost_usd is None`）——报 0 是在撒谎；
  2. **峰谷价**：写死一个数，一半时间是错的；
  3. **缓存命中**便宜几十倍，不区分就差一个数量级；
  4. **价格表是带日期的快照**，认不出来的模型**不猜**。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from agent_workbench.usage import (
    PRICE_AS_OF,
    PRICE_ENV_VAR,
    PRICE_TABLE,
    ModelTokens,
    Price,
    Usage,
    estimate_cost,
    price_for,
    price_override_problem,
    price_table,
)


# --- 价格 -------------------------------------------------------------------


def test_a_price_costs_input_and_output():
    price = Price(input_per_mtok=5.0, output_per_mtok=25.0)
    cost = price.cost(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost == pytest.approx(30.0)


def test_a_cache_hit_is_cheaper_than_a_cache_miss():
    """命中缓存的输入便宜几十倍——不区分就差一个数量级。"""
    price = Price(input_per_mtok=0.15, output_per_mtok=0.60, cached_input_per_mtok=0.003)

    miss = price.cost(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=0)
    hit = price.cost(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=1_000_000)

    assert miss == pytest.approx(0.15)
    assert hit == pytest.approx(0.003)
    assert hit < miss / 10


def test_a_vendor_without_a_cache_price_falls_back_to_the_input_price():
    """厂商不单独计缓存价 -> 按输入价算（偏保守，宁可高估）。"""
    price = Price(input_per_mtok=2.0, output_per_mtok=10.0)
    cost = price.cost(input_tokens=1_000_000, output_tokens=0, cached_input_tokens=1_000_000)
    assert cost == pytest.approx(2.0)


def test_a_cache_hit_count_larger_than_the_input_count_does_not_make_it_negative():
    """脏数据不该让金额变成负数（命中数按输入总数封顶）。"""
    price = Price(input_per_mtok=1.0, output_per_mtok=1.0)
    cost = price.cost(input_tokens=10, output_tokens=0, cached_input_tokens=999)
    assert cost >= 0.0
    assert cost == pytest.approx(10 / 1_000_000)


# --- 查价 -------------------------------------------------------------------


def test_a_known_model_has_a_price():
    price = price_for("claude-opus-5")
    assert price is not None
    assert price.input_per_mtok == 5.00
    assert price.output_per_mtok == 25.00


def test_an_unknown_model_has_no_price():
    """认不出来 -> `None`。**不是 0**——0 会被读成「免费」。"""
    assert price_for("some-model-nobody-priced") is None


def test_a_retired_deepseek_name_prices_like_the_model_it_routes_to():
    """`deepseek-chat` 退役了，但旧名仍能跑——价格要按现在的模型算。"""
    old = price_for("deepseek-chat")
    new = price_for("deepseek-flash")
    assert old is not None and new is not None
    assert old.input_per_mtok == new.input_per_mtok


def test_a_dated_model_id_finds_its_base_model():
    """`claude-opus-5-20260101` 这种带日期的 id 要认得出来。"""
    price = price_for("claude-opus-5-20260101")
    assert price is not None
    assert price.input_per_mtok == 5.00


def test_the_longest_matching_prefix_wins():
    """`claude-opus-5-5` 不能被当成 `claude-opus-5`（价格差一倍）。"""
    price = price_for("claude-opus-5-5")
    assert price is not None
    assert price.input_per_mtok == 4.00


# --- 峰谷价 -----------------------------------------------------------------


def test_the_peak_hours_use_the_peak_price():
    """DeepSeek 高峰时段（UTC 工作日 01:00-04:00 / 06:00-10:00）是闲时的两倍。"""
    peak = price_for("deepseek-flash", when=datetime(2026, 11, 26, 2, 0, tzinfo=timezone.utc))
    assert peak is not None
    assert peak.input_per_mtok == 0.30
    assert peak.output_per_mtok == 1.20


def test_the_off_peak_hours_use_the_cheap_price():
    off_peak = price_for(
        "deepseek-flash", when=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc)
    )
    assert off_peak is not None
    assert off_peak.input_per_mtok == 0.15
    assert off_peak.output_per_mtok == 0.60


def test_the_weekend_is_never_a_peak():
    """周末没有高峰价。"""
    weekend = price_for(
        "deepseek-flash", when=datetime(2026, 11, 28, 2, 0, tzinfo=timezone.utc)
    )
    assert weekend is not None
    assert weekend.input_per_mtok == 0.15


def test_a_flat_priced_model_ignores_the_peak():
    """Anthropic 没有峰谷价——同一时刻一个价。"""
    morning = price_for("claude-opus-5", when=datetime(2026, 11, 26, 2, 0, tzinfo=timezone.utc))
    evening = price_for("claude-opus-5", when=datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc))
    assert morning is not None and evening is not None
    assert morning == evening


# --- 价格表本身 --------------------------------------------------------------


def test_the_builtin_table_is_dated():
    """价格表是**带日期的快照**，不是一个承诺。"""
    assert PRICE_AS_OF == "2026-11-26"
    for name, entry in PRICE_TABLE.items():
        assert entry.price.as_of == PRICE_AS_OF, name
        assert entry.price.source, f"{name} 的价格得说清是从哪儿抄的"


def test_the_table_has_entries_for_the_models_this_project_uses():
    """README 里写的那几个模型都要算得出钱。"""
    for name in ("claude-opus-5", "deepseek-chat", "deepseek-reasoner", "deepseek-flash"):
        assert price_for(name) is not None, name


# --- 环境变量覆盖 ------------------------------------------------------------


def test_the_environment_variable_overrides_the_builtin_table(monkeypatch):
    monkeypatch.setenv(
        PRICE_ENV_VAR, json.dumps({"deepseek-chat": {"input": 2.0, "output": 8.0}})
    )
    price = price_for("deepseek-chat")
    assert price is not None
    assert price.input_per_mtok == 2.0
    assert price.output_per_mtok == 8.0


def test_a_broken_override_is_reported_and_does_not_break_the_run(monkeypatch):
    """价格覆盖写坏了：**说出来**，但别让整次运行崩掉。"""
    monkeypatch.setenv(PRICE_ENV_VAR, "{不是 JSON")
    assert price_override_problem() is not None
    # 内置表照旧能用（覆盖没生效，但运行不受影响）。
    assert price_for("claude-opus-5") is not None


def test_an_override_with_a_non_numeric_price_is_reported(monkeypatch):
    monkeypatch.setenv(PRICE_ENV_VAR, json.dumps({"deepseek-chat": {"input": "便宜"}}))
    assert price_override_problem() is not None


def test_no_override_means_no_problem(monkeypatch):
    monkeypatch.delenv(PRICE_ENV_VAR, raising=False)
    assert price_override_problem() is None


# --- 用量 -------------------------------------------------------------------


def test_usage_accumulates_per_model():
    usage = Usage()
    usage.add(model="claude-opus-5", input_tokens=100, output_tokens=20)
    usage.add(model="claude-opus-5", input_tokens=50, output_tokens=5)
    usage.add(model="deepseek-chat", input_tokens=7, output_tokens=3)

    assert usage.input_tokens == 157
    assert usage.output_tokens == 28
    assert usage.total_tokens == 185
    assert usage.models == ["claude-opus-5", "deepseek-chat"]


def test_usage_round_trips():
    usage = Usage()
    usage.add(model="claude-opus-5", input_tokens=100, output_tokens=20, cached_input_tokens=30)

    restored = Usage.from_dict(usage.to_dict())
    assert restored.input_tokens == 100
    assert restored.output_tokens == 20
    assert restored.cached_input_tokens == 30


def test_usage_rejects_broken_data():
    """用量是账——账错了不能糊过去。"""
    with pytest.raises(ValueError):
        Usage.from_dict({"tokens_by_model": {"m": {"input_tokens": "很多"}}})
    with pytest.raises(ValueError):
        Usage.from_dict({"tokens_by_model": {"m": {"input_tokens": -1}}})
    with pytest.raises(ValueError):
        Usage.from_dict({"tokens_by_model": []})
    with pytest.raises(ValueError):
        ModelTokens.from_dict({"input_tokens": 1.5})


def test_the_cost_of_a_known_model_is_a_number():
    usage = Usage()
    usage.add(model="claude-opus-5", input_tokens=1_000_000, output_tokens=0)
    cost = estimate_cost(usage)
    assert cost is not None
    assert cost == pytest.approx(5.0)


def test_an_unknown_model_makes_the_whole_cost_unknown():
    """报一个「已知部分」的总数会让人以为那是全部——那是在撒谎。"""
    usage = Usage()
    usage.add(model="claude-opus-5", input_tokens=1_000_000, output_tokens=0)
    usage.add(model="some-unpriced-model", input_tokens=1_000_000, output_tokens=0)

    assert estimate_cost(usage) is None
    assert usage.unpriced_models == ["some-unpriced-model"]


def test_the_cost_text_never_says_zero_for_an_unknown_model():
    """「算不出来」不能被读成「免费」。"""
    usage = Usage()
    usage.add(model="some-unpriced-model", input_tokens=100, output_tokens=10)

    text = usage.cost_text()
    assert "未知" in text
    assert "$" not in text


def test_the_cost_text_carries_the_price_snapshot_date():
    usage = Usage()
    usage.add(model="claude-opus-5", input_tokens=1_000_000, output_tokens=0)
    assert PRICE_AS_OF in usage.cost_text()


def test_the_price_table_is_rebuilt_from_the_environment_each_time(monkeypatch):
    """覆盖是**运行时**读 env 的——不是导入时读一次。"""
    monkeypatch.delenv(PRICE_ENV_VAR, raising=False)
    assert "custom-model" not in price_table()
    monkeypatch.setenv(
        PRICE_ENV_VAR, json.dumps({"custom-model": {"input": 1.0, "output": 2.0}})
    )
    assert "custom-model" in price_table()
