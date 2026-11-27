"""续跑时的配置漂移核对。

**为什么要有这一层**：`Checkpoint` 只存轨迹和计数器，**不存「这次运行是怎么配的」**。
于是 `resume()` 用的是**调用方现在的**配置——续跑的可能已经不是原来那次运行
（换了模型、换了提示词、门不见了），而且**没有任何提示**。

看上去一切正常，结果却不是同一次运行的后半段。

这里盯住的规矩：

  * **只拦「变松的」**（门少了、护栏没了、模型换了）；
  * **变严的放行**（门多了、护栏多了）——那不是风险；
  * **预算旋钮不拦**（轮次、token 预算）——ADR-0006 明文把
    「撞了轮次上限 -> 调大 `max_turns` 再 `resume()`」写成被采纳的运维路径；
  * **旧检查点（没有快照）不拦**，但要说一声「这次没核对过」；
  * **绕过是显式的**：放行了也要在轨迹里留痕迹。
"""

from __future__ import annotations

import pytest

from agent_workbench.checkpoint import Checkpoint, MemoryCheckpointStore
from agent_workbench.gates import RegexGate
from agent_workbench.loop import (
    STOP_COMPLETED,
    STOP_MAX_TURNS,
    STOP_PENDING_APPROVAL,
    AgentConfig,
    ReActLoop,
)
from agent_workbench.models import ScriptedModel
from agent_workbench.run_config import ConfigDriftError
from agent_workbench.tools import ToolRegistry


# --- 替身 -------------------------------------------------------------------


def _registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool(
        "echo",
        "回显一段文字。",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )
    def echo(args):
        return args["text"]

    return registry


#: 第一轮就调工具——这样 `max_turns=1` 会撞上限，
#: 留下的是一份**还没跑完**的检查点（终态的检查点不会被驱动）。
_FIRST_SCRIPT = [{"tools": [{"name": "echo", "input": {"text": "hi"}}]}]


def _destructive_registry() -> ToolRegistry:
    """带一个**破坏性**工具的注册表——审批闸门只对破坏性工具发问。"""
    registry = ToolRegistry()

    @registry.tool(
        "delete_file",
        "删掉一个文件。",
        {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        destructive=True,
    )
    def delete_file(args):
        return "已删除"

    return registry


#: 第一轮就调破坏性工具——审批闸门会在这里发问。
_DESTRUCTIVE_SCRIPT = [{"tools": [{"name": "delete_file", "input": {"path": "/tmp/x"}}]}]


class _Undecidable:
    """「问不到人」的审批策略：既不批准，也不拒绝。

    这正是「管道里跑、stdin 不是终端」时的真实情形——
    循环会暂停、留下带挂起事项的检查点。
    """

    def decide(self, request):
        return None


def _loop(model_name: str = "model-a", **cfg):
    script = cfg.pop("script", _FIRST_SCRIPT)
    options = {"model": model_name, "max_turns": 1}
    options.update(cfg)
    return ReActLoop(
        model=ScriptedModel(script),
        registry=_registry(),
        config=AgentConfig(**options),
    )


def _checkpoint_from(**cfg):
    """跑一次（撞轮次上限）拿到一份带配置快照的检查点。"""
    store = MemoryCheckpointStore()
    loop = _loop(checkpoint_store=store, **cfg)
    result = loop.run("任务")
    assert result.stop_reason == STOP_MAX_TURNS
    assert result.checkpoint is not None
    return result.checkpoint


def _warnings(result) -> list[str]:
    return [e.text for e in result.trajectory.events if e.kind == "warning"]


# --- 配置一致 ---------------------------------------------------------------


def test_the_same_configuration_resumes_normally():
    """配置没变 -> 正常续跑（顺带证明预算调大是被支持的）。"""
    cp = _checkpoint_from()
    loop = _loop(max_turns=5, script=[{"text": "好了"}])
    result = loop.resume(cp)

    assert result.stop_reason == STOP_COMPLETED
    assert result.answer == "好了"


def test_raising_the_turn_budget_is_not_a_drift():
    """**预算不是世界观**：ADR-0006 明文支持「调大 `max_turns` 再 resume」。

    把预算纳入漂移拦截 = 把一条被 ADR 背书的运维动作变成硬错误。
    """
    cp = _checkpoint_from()
    loop = _loop(max_turns=5, script=[{"text": "好了"}])
    result = loop.resume(cp)

    assert result.stop_reason == STOP_COMPLETED
    assert not any("漂移" in w for w in _warnings(result))


def test_raising_the_token_budget_is_not_a_drift():
    cp = _checkpoint_from()
    loop = _loop(max_turns=5, max_total_tokens=999_999, script=[{"text": "好了"}])
    result = loop.resume(cp)

    assert result.stop_reason == STOP_COMPLETED


# --- 漂移：会报错的几条 ------------------------------------------------------


def test_a_changed_model_is_a_drift():
    cp = _checkpoint_from(model="model-a")
    loop = _loop("model-b", max_turns=5, script=[{"text": "好了"}])

    with pytest.raises(ConfigDriftError) as exc:
        loop.resume(cp)

    message = str(exc.value)
    assert "模型" in message, message
    assert "model-a" in message and "model-b" in message, message
    assert "run" in message, "消息里要带上 run_id："
    assert exc.value.run_id == cp.run_id
    assert exc.value.drifts


def test_a_changed_system_prompt_is_a_drift():
    cp = _checkpoint_from()
    loop = _loop(max_turns=5, system_prompt="你是一个会计。", script=[{"text": "好了"}])

    with pytest.raises(ConfigDriftError) as exc:
        loop.resume(cp)

    assert "提示词" in str(exc.value)


def test_a_removed_gate_is_a_drift():
    """门少了 = 验收变松 = 报错。"""
    cp = _checkpoint_from(gates=(RegexGate("regex", "人民币"),))
    loop = _loop(max_turns=5, script=[{"text": "好了"}])

    with pytest.raises(ConfigDriftError) as exc:
        loop.resume(cp)

    assert "验证门少了" in str(exc.value)


def test_a_changed_gate_is_a_drift():
    cp = _checkpoint_from(gates=(RegexGate("regex", "人民币"),))
    loop = _loop(
        max_turns=5, gates=(RegexGate("regex", "美元"),), script=[{"text": "好了"}]
    )

    with pytest.raises(ConfigDriftError) as exc:
        loop.resume(cp)

    assert "验证门变了" in str(exc.value)


def test_a_removed_guardrail_is_a_drift():
    """护栏没了 = 安全降级 = 报错。"""

    def _guardrail(tool_name: str, observation: str) -> str | None:
        return None

    cp = _checkpoint_from(guardrail=_guardrail)
    loop = _loop(max_turns=5, script=[{"text": "好了"}])

    with pytest.raises(ConfigDriftError) as exc:
        loop.resume(cp)

    assert "护栏没了" in str(exc.value)


def test_a_removed_approval_channel_is_a_drift_when_nothing_is_pending():
    """**真的降级**：当初要审批，现在不审了 -> 后续的破坏性调用会静悄悄执行。"""
    cp = _checkpoint_from(approval_policy=object())
    loop = _loop(max_turns=5, script=[{"text": "好了"}])

    with pytest.raises(ConfigDriftError) as exc:
        loop.resume(cp)

    assert "审批通道没了" in str(exc.value)


def test_a_removed_approval_channel_is_not_a_drift_when_something_is_pending():
    """挂着待批的调用时，审批通道没了**不拦**——只说一声。

    那次调用一定停着等人（没人批准就不会执行，ADR-0003 的 fail-closed），
    通道没了不改变它的命运。**拦它反而是误伤**：
    命令行印出来的续跑命令总是带 `--with-approval`，
    而「当初那次」如果是开着审批停下来的，去掉审批通道去续跑
    是最自然的一种操作。
    """
    registry = _destructive_registry()
    loop = ReActLoop(
        model=ScriptedModel(_DESTRUCTIVE_SCRIPT),
        registry=registry,
        config=AgentConfig(
            model="model-a",
            max_turns=5,
            approval_policy=_Undecidable(),
        ),
    )
    paused = loop.run("删掉 /tmp/x")
    assert paused.stop_reason == STOP_PENDING_APPROVAL
    assert paused.checkpoint is not None
    assert paused.checkpoint.pending_approval is not None

    # 续跑时**没有**审批策略了。
    loop2 = ReActLoop(
        model=ScriptedModel(_FIRST_SCRIPT),
        registry=registry,
        config=AgentConfig(model="model-a", max_turns=5),
    )
    result = loop2.resume(paused.checkpoint)

    # 通道没了 = **决定不了**（继续停着等人），不是放行，也不是拒绝。
    assert result.stop_reason == STOP_PENDING_APPROVAL
    assert any("审批通道没了" in w for w in _warnings(result))


def test_naming_the_same_model_explicitly_is_not_a_drift():
    """把**同一个**模型写出来两次，不算换模型。

    这一条是被一条 README 例子逼出来的：那条例子写着
    「续跑时配置对不上会报错退出」，用的却是 `--model deepseek-chat`——
    而那正是默认模型，于是配置**根本没对不上**，那条报错从来没发生过。

    钉住它：模型名一样 -> 不是漂移。**换模型才算**。
    """
    cp = _checkpoint_from(model="deepseek-chat")
    loop = _loop("deepseek-chat", max_turns=5, script=[{"text": "好了"}])
    result = loop.resume(cp)

    assert result.stop_reason == STOP_COMPLETED


# --- 漂移：只提醒、不拦的几条 ------------------------------------------------


def test_an_added_gate_is_not_a_drift():
    """多一道门 = 更严 = 放行，但要说一声。"""
    cp = _checkpoint_from()
    loop = _loop(
        max_turns=5,
        gates=(RegexGate("regex", "人民币"),),
        script=[{"text": "好了，人民币"}],
    )
    result = loop.resume(cp)

    assert result.stop_reason == STOP_COMPLETED
    assert any("验证门多了" in w for w in _warnings(result))


def test_an_added_approval_channel_is_not_a_drift():
    """命令行印出来的续跑命令**总是**带 `--with-approval`——
    那条命令自己印自己就够呛，绝不能因此被拦下。"""
    cp = _checkpoint_from()
    loop = _loop(max_turns=5, approval_policy=object(), script=[{"text": "好了"}])
    result = loop.resume(cp)

    assert result.stop_reason == STOP_COMPLETED
    assert any("审批通道多了" in w for w in _warnings(result))


# --- 旧检查点与绕过 ---------------------------------------------------------


def test_an_old_checkpoint_without_a_snapshot_is_not_a_drift():
    """旧检查点没有快照 -> **不报错**（否则所有旧检查点都续跑不了），
    但要说清楚「这次没核对过」。"""
    store = MemoryCheckpointStore()
    loop = _loop(checkpoint_store=store)
    loop.run("任务")
    cp = store.load("run")
    assert cp is not None
    # 造一份「旧版」检查点：没有配置快照。
    old = Checkpoint.from_dict({**cp.to_dict(), "config_snapshot": None})

    resumed = _loop(max_turns=5, script=[{"text": "好了"}]).resume(old)

    assert resumed.stop_reason == STOP_COMPLETED
    assert any("没有配置快照" in w for w in _warnings(resumed))


def test_the_bypass_switch_lets_the_run_through_and_leaves_a_trace():
    """绕过是**显式**的——但不能静默：痕迹要留在轨迹里。"""
    cp = _checkpoint_from(model="model-a")
    loop = _loop("model-b", max_turns=5, script=[{"text": "好了"}])
    result = loop.resume(cp, allow_config_drift=True)

    assert result.stop_reason == STOP_COMPLETED
    assert any("配置漂移被显式忽略" in w for w in _warnings(result))
    assert any("模型" in w for w in _warnings(result))


def test_the_bypass_switch_can_also_live_in_the_configuration():
    cp = _checkpoint_from(model="model-a")
    loop = _loop("model-b", max_turns=5, allow_config_drift=True, script=[{"text": "好了"}])
    result = loop.resume(cp)

    assert result.stop_reason == STOP_COMPLETED
    assert any("配置漂移被显式忽略" in w for w in _warnings(result))


def test_the_snapshot_is_not_overwritten_by_a_resume():
    """快照描述的是「这次运行最初是怎么配的」——续跑不该改写它。"""
    cp = _checkpoint_from(model="model-a")
    assert cp.config_snapshot is not None
    assert cp.config_snapshot["model"] == "model-a"

    loop = _loop("model-b", max_turns=5, script=[{"text": "好了"}])
    loop.resume(cp, allow_config_drift=True)

    assert cp.config_snapshot is not None
    assert cp.config_snapshot["model"] == "model-a", "快照是身份，不是状态"


def test_the_snapshot_survives_a_round_trip_through_the_store():
    """存进去、读出来，还是那份快照。"""
    store = MemoryCheckpointStore()
    loop = _loop(checkpoint_store=store)
    loop.run("任务")

    loaded = store.load("run")
    assert loaded is not None
    assert loaded.config_snapshot is not None
    assert loaded.config_snapshot["model"] == "model-a"
    assert "gates" in loaded.config_snapshot
    assert "system_prompt_sha256" in loaded.config_snapshot


def test_a_broken_snapshot_is_rejected_when_the_checkpoint_is_read(tmp_path):
    """坏数据在**读盘**时就炸——别潜伏到续跑时才炸。

    那时报错会离真正的原因十万八千里（续跑时的报错看着像「配置不对」），
    而读盘时的报错直接指着「这份检查点里的快照形状不对」。
    """
    import json

    from agent_workbench.checkpoint import CheckpointError, FileCheckpointStore

    store = FileCheckpointStore(tmp_path)
    loop = _loop(checkpoint_store=store)
    loop.run("任务")

    path = tmp_path / "run.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["config_snapshot"] = {"gates": "不是一个列表"}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(CheckpointError):
        store.load("run")
