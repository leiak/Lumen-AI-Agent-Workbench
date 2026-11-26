"""token 用量接进循环之后的行为。

**要盯住的四件事**：

  1. 每次模型调用都记进用量（输入 / 输出 / 缓存命中分开记）；
  2. 检查点里带着用量——**续跑时账要接上**，不是从头再算一遍；
  3. **金额不存进检查点**：价格会变，金额是报出来的时候按当前价格算的；
  4. 命令行上要有一行能看懂的金额。
"""

from __future__ import annotations

import json

import pytest

from agent_workbench import cli, workbench
from agent_workbench.checkpoint import MemoryCheckpointStore
from agent_workbench.loop import AgentConfig, ReActLoop
from agent_workbench.models import ScriptedModel
from agent_workbench.tools import ToolRegistry
from agent_workbench.usage import PRICE_ENV_VAR

#: 一个**价格表里有**的模型名——不然算不出钱，测的就不是钱的事了。
PRICED = "claude-opus-5"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(
        "echo",
        "回显。",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )
    def echo(args):
        return args["text"]

    return registry


def _script(text: str = "好了。", **tokens) -> list[dict]:
    item = {"text": text}
    item.update(tokens)
    return [item]


def _loop(script: list[dict], store=None, **cfg) -> ReActLoop:
    kwargs = {"model": PRICED, "max_turns": 10, "checkpoint_store": store}
    kwargs.update(cfg)
    config = AgentConfig(**kwargs)
    return ReActLoop(
        model=ScriptedModel(script, name=PRICED), registry=_registry(), config=config
    )


# --- 记进账 -----------------------------------------------------------------


def test_a_run_records_the_tokens_of_every_model_call():
    result = _loop(
        _script(input_tokens=100, output_tokens=20)
    ).run("做点事")

    assert result.usage.input_tokens == 100
    assert result.usage.output_tokens == 20
    assert result.usage.total_tokens == 120


def test_the_tokens_are_recorded_under_the_model_that_was_actually_called():
    """按**实际用的模型**记——价格是按模型算的。"""
    result = _loop(_script()).run("做点事")
    assert result.usage.models == [PRICED]


def test_the_cache_hits_are_counted_separately():
    """缓存命中的输入便宜几十倍——不分开就白算。"""
    result = _loop(_script(input_tokens=100, output_tokens=20, cached_input_tokens=30)).run(
        "做点事"
    )
    assert result.usage.cached_input_tokens == 30


def test_the_trajectory_and_the_usage_agree_on_the_token_total():
    """`total_tokens` 是权威的那一行——两处不能对不上。"""
    result = _loop(_script(input_tokens=100, output_tokens=20)).run("做点事")
    assert result.trajectory.total_tokens == result.usage.total_tokens


# --- 检查点与续跑 ------------------------------------------------------------


def test_the_checkpoint_carries_the_usage():
    store = MemoryCheckpointStore()
    loop = _loop(_script(input_tokens=100, output_tokens=20), store=store)
    loop.run("做点事")

    cp = store.load("run")
    assert cp is not None
    assert cp.usage is not None
    assert cp.usage["tokens_by_model"][PRICED]["input_tokens"] == 100


def test_the_checkpoint_does_not_store_the_amount():
    """**金额不存**：价格会变，而 token 不会。"""
    store = MemoryCheckpointStore()
    loop = _loop(_script(), store=store)
    loop.run("做点事")

    cp = store.load("run")
    assert cp is not None
    assert "cost" not in json.dumps(cp.usage)


def test_a_resume_keeps_the_account_from_the_first_run():
    """续跑时账要**接上**——不是从头再算一遍。"""
    store = MemoryCheckpointStore()
    # 第一轮要调用工具才会「撞上轮次上限」停下来（直接交答案的运行已经结束了）。
    first = _loop(
        [
            {
                "tools": [{"name": "echo", "input": {"text": "hi"}}],
                "input_tokens": 100,
                "output_tokens": 20,
            }
        ],
        store=store,
        max_turns=1,
    )
    first.run("做点事")

    cp = store.load("run")
    assert cp is not None

    second = _loop(_script(input_tokens=7, output_tokens=3), store=store, max_turns=5)
    result = second.resume(cp)

    assert result.usage.input_tokens == 107, "续跑的 token 要加上先前那次的"
    assert result.usage.output_tokens == 23


# --- 金额 -------------------------------------------------------------------


def test_the_amount_comes_from_the_current_price_table(monkeypatch):
    """金额是**算出来的**：换一张价格表，同一份 token 算出不同的钱。"""
    result = _loop(_script(input_tokens=1_000_000)).run("做点事")
    before = result.usage.cost_usd
    assert before is not None and before > 0

    monkeypatch.setenv(
        PRICE_ENV_VAR, json.dumps({PRICED: {"input": 100.0, "output": 100.0}})
    )
    after = result.usage.cost_usd
    assert after is not None
    # 覆盖后的价：输入 $100/百万、输出 $100/百万。
    assert after == pytest.approx(1_000_000 * 100 / 1e6 + 40 * 100 / 1e6)
    assert after > before


def test_an_unpriced_model_makes_the_amount_unknown():
    """模型不在价格表里 -> **未知**，不是 0。"""
    config = AgentConfig(model="scripted", max_turns=10)
    loop = ReActLoop(
        model=ScriptedModel(_script(), name="scripted"), registry=_registry(), config=config
    )
    result = loop.run("做点事")

    assert result.usage.cost_usd is None
    assert "未知" in result.usage.cost_text()


# --- 命令行 -----------------------------------------------------------------


def test_the_command_line_prints_the_amount(monkeypatch, capsys):
    """命令行上要有一行能看懂的金额。"""
    monkeypatch.setattr(
        workbench,
        "build_model",
        lambda provider, model_name=None: ScriptedModel(_script(), name=PRICED),
    )
    assert cli.main(["--deepseek"]) == 0

    out = capsys.readouterr().out
    assert "[成本]" in out
    assert "$" in out


def test_the_command_line_says_how_to_add_a_price_when_it_cannot_compute_one(
    monkeypatch, capsys
):
    """算不出来时要说**怎么才能算出来**——而不是只说「未知」。"""
    monkeypatch.setattr(
        workbench,
        "build_model",
        lambda provider, model_name=None: ScriptedModel(_script(), name="scripted"),
    )
    assert cli.main(["--deepseek"]) == 0

    out = capsys.readouterr().out
    assert PRICE_ENV_VAR in out
