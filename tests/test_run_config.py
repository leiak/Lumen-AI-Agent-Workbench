"""运行配置的快照与比对。

**快照要跨进程稳定**：存进检查点的指纹，下次读出来必须还是同一个——
否则每次续跑都会报「配置漂移」，而其实什么都没变。
所以指纹只能由**值**算出来，不能由内存地址算出来。
"""

from __future__ import annotations

import pytest

from agent_workbench.gates import CallableGate, RegexGate, SubprocessGate
from agent_workbench.run_config import (
    ConfigSnapshot,
    callable_signature,
    diff_snapshots,
    digest,
    gate_signature,
    safe_name,
    snapshot_config,
    text_digest,
)


def _answer_is_long(answer: str) -> bool:
    return len(answer) > 10


def _answer_is_short(answer: str) -> bool:
    return len(answer) <= 10


# --- 指纹 -------------------------------------------------------------------


def test_the_digest_is_stable_for_the_same_value():
    """同一个值算两次必须一样——这是快照能用的前提。"""
    assert digest({"a": 1, "b": [1, 2]}) == digest({"a": 1, "b": [1, 2]})


def test_the_digest_ignores_key_order():
    """字典的键顺序不是语义的一部分。"""
    assert digest({"a": 1, "b": 2}) == digest({"b": 2, "a": 1})


def test_the_digest_changes_with_the_value():
    assert digest({"a": 1}) != digest({"a": 2})


def test_the_text_digest_changes_with_the_text():
    assert text_digest("你好") != text_digest("你好呀")
    assert text_digest("你好") == text_digest("你好")


# --- 门的签名 ---------------------------------------------------------------


def test_two_identical_gates_have_the_same_signature():
    """两个配置一样的门，指纹必须一样——否则每次续跑都报漂移。"""
    a = RegexGate("regex", "人民币")
    b = RegexGate("regex", "人民币")
    assert gate_signature(a) == gate_signature(b)


def test_a_gate_with_another_pattern_has_another_signature():
    a = RegexGate("regex", "人民币")
    b = RegexGate("regex", "美元")
    assert gate_signature(a) != gate_signature(b)


def test_a_gate_with_another_name_has_another_signature():
    """名字也是身份的一部分：换名字 = 换了一道门。"""
    a = RegexGate("regex", "人民币")
    b = RegexGate("other", "人民币")
    assert gate_signature(a) != gate_signature(b)


def test_changing_the_gate_type_changes_the_signature():
    """`RegexGate` 换成 `SubprocessGate` 是换了验收方式——类型变了也算变了。"""
    a = RegexGate("check", "x")
    b = SubprocessGate("check", ["true"])
    assert gate_signature(a) != gate_signature(b)


def test_a_subprocess_gate_with_another_command_has_another_signature():
    a = SubprocessGate("cmd", ["pytest", "-q"])
    b = SubprocessGate("cmd", ["pytest", "-x"])
    assert gate_signature(a) != gate_signature(b)


def test_a_callable_gate_tracks_its_function():
    """判定函数换了，指纹必须跟着变。"""
    a = CallableGate("fn", _answer_is_long)
    b = CallableGate("fn", _answer_is_short)
    assert gate_signature(a) != gate_signature(b)


def test_the_same_callable_gate_keeps_its_signature():
    a = CallableGate("fn", _answer_is_long)
    b = CallableGate("fn", _answer_is_long)
    assert gate_signature(a) == gate_signature(b)


def test_a_callable_signature_changes_when_the_function_body_changes():
    """函数体改了要看得出来——否则「换了判定逻辑」会被漏掉。"""

    def _before(answer: str) -> bool:
        return len(answer) > 10

    def _after(answer: str) -> bool:
        return len(answer) > 20

    assert callable_signature(_before) != callable_signature(_after)


def test_a_callable_signature_does_not_depend_on_the_address():
    """**不能**用内存地址算指纹——每次进程启动都变，存进检查点就是存噪声。"""
    def _f(answer: str) -> bool:
        return True

    first = callable_signature(_f)
    second = callable_signature(_f)
    assert first == second


def test_a_gate_whose_name_raises_does_not_break_the_snapshot():
    """门的 `name` 属性可以抛异常——拍快照**不能**因此把整次运行带崩。

    门跑不动是门的事；拍快照只是记个指纹，指纹拿不到就记个占位。
    """

    class _Exploding:
        @property
        def name(self) -> str:
            raise RuntimeError("名字炸了")

    gate = _Exploding()
    assert "名字取不到" in safe_name(gate)
    # 指纹照样算得出来（占位是稳定的，不是内存地址）。
    assert gate_signature(gate) == gate_signature(_Exploding())


def test_a_gate_whose_name_str_raises_does_not_break_the_snapshot():
    """名字取回来之后，`str()` 本身也可能炸——一样不能带崩快照。"""

    class _BadStr:
        def __str__(self) -> str:
            raise RuntimeError("str 炸了")

    class _Gate:
        @property
        def name(self):
            return _BadStr()

    gate = _Gate()
    assert "名字取不到" in safe_name(gate)
    assert isinstance(gate_signature(gate), str)


# --- 快照 -------------------------------------------------------------------


def test_a_snapshot_round_trips_through_a_dict():
    """快照要能存进 JSON 再读回来——那正是检查点存它的方式。"""
    snapshot = snapshot_config(
        model="deepseek-chat",
        system_prompt="你是一个助手。",
        gates=(RegexGate("regex", "人民币"),),
        guardrail=None,
        approval_policy=object(),
    )
    data = snapshot.to_dict()
    again = ConfigSnapshot.from_dict(data)

    assert again == snapshot
    assert again.model == "deepseek-chat"
    assert again.gates[0].name == "regex"
    assert again.approval_policy is True


def test_a_snapshot_without_a_guardrail_says_so():
    snapshot = snapshot_config(model="m", system_prompt="")
    assert snapshot.guardrail == ""
    assert snapshot.approval_policy is False


def test_a_broken_snapshot_dict_is_rejected():
    """坏数据要立刻炸——别让它潜伏到续跑时才炸。"""
    with pytest.raises(ValueError):
        ConfigSnapshot.from_dict({"gates": "不是一个列表"})
    with pytest.raises(ValueError):
        ConfigSnapshot.from_dict({"approval_policy": "是"})


# --- 比对 -------------------------------------------------------------------


def _snap(**kwargs) -> ConfigSnapshot:
    base = dict(
        model="deepseek-chat",
        system_prompt="你是一个助手。",
        gates=(RegexGate("regex", "人民币"),),
        guardrail=None,
        approval_policy=None,
    )
    base.update(kwargs)
    return snapshot_config(**base)


def test_two_identical_configurations_do_not_drift():
    diff = diff_snapshots(_snap(), _snap())
    assert diff.drifted is False
    assert diff.drifts == ()


def test_a_changed_model_drifts():
    diff = diff_snapshots(_snap(), _snap(model="claude-opus-5"))
    assert diff.drifted is True
    assert any("模型" in d for d in diff.drifts)


def test_a_changed_system_prompt_drifts():
    diff = diff_snapshots(_snap(), _snap(system_prompt="你是一个会计。"))
    assert diff.drifted is True
    assert any("提示词" in d for d in diff.drifts)


def test_a_removed_gate_drifts():
    diff = diff_snapshots(_snap(), _snap(gates=()))
    assert diff.drifted is True
    assert any("验证门少了" in d for d in diff.drifts)


def test_a_changed_gate_drifts():
    diff = diff_snapshots(_snap(), _snap(gates=(RegexGate("regex", "美元"),)))
    assert diff.drifted is True
    assert any("验证门变了" in d for d in diff.drifts)


def test_an_added_gate_is_only_a_note():
    """多一道门 = 更严——放行，但要说一声。"""
    diff = diff_snapshots(
        _snap(),
        _snap(gates=(RegexGate("regex", "人民币"), RegexGate("more", "美元"))),
    )
    assert diff.drifted is False
    assert any("验证门多了" in n for n in diff.notes)


def test_a_removed_guardrail_drifts():
    def _guardrail(text: str) -> bool:
        return True

    old = _snap(guardrail=_guardrail)
    diff = diff_snapshots(old, _snap())
    assert diff.drifted is True
    assert any("护栏没了" in d for d in diff.drifts)


def test_a_changed_guardrail_drifts():
    def _one(text: str) -> bool:
        return True

    def _two(text: str) -> bool:
        return False

    diff = diff_snapshots(_snap(guardrail=_one), _snap(guardrail=_two))
    assert diff.drifted is True
    assert any("护栏换了" in d for d in diff.drifts)


def test_an_added_guardrail_is_only_a_note():
    def _guardrail(text: str) -> bool:
        return True

    diff = diff_snapshots(_snap(), _snap(guardrail=_guardrail))
    assert diff.drifted is False
    assert any("护栏多了" in n for n in diff.notes)


def test_a_removed_approval_channel_drifts_when_nothing_is_pending():
    """**真的降级**：当初要审批，现在不审了，后续的破坏性调用会静悄悄执行。"""
    old = _snap(approval_policy=object())
    diff = diff_snapshots(old, _snap(), pending_approval=False)
    assert diff.drifted is True
    assert any("审批通道没了" in d for d in diff.drifts)


def test_a_removed_approval_channel_is_only_a_note_when_something_is_pending():
    """挂着待批的调用 -> 这次调用一定停着等人（fail-closed），通道没了不改变它的命运。"""
    old = _snap(approval_policy=object())
    diff = diff_snapshots(old, _snap(), pending_approval=True)
    assert diff.drifted is False
    assert any("审批通道没了" in n for n in diff.notes)


def test_an_added_approval_channel_is_only_a_note():
    old = _snap()
    diff = diff_snapshots(old, _snap(approval_policy=object()))
    assert diff.drifted is False
    assert any("审批通道多了" in n for n in diff.notes)
