"""命令行入口的边界：开关互斥、错误分类。

这里守的是两条**曾经会伤到用户**的行为：

1. **动作开关互斥**。如果用一条 if/elif 链，同时给两个演示开关时，
   多的那个会被**静默吃掉**——`--approval --gate` 只跑 approval，
   `--approval --live` 连 `--live` 也没了。用户以为自己跑了两场，
   其实只跑了一场，而且**没有任何提示**。
2. **错误分类**。`RuntimeError` 一律报成「配置错误」是给「缺 key / 缺依赖」
   看的说法；用它报「内部不变式被破坏」会把人引向 `.env`，
   而真正该看的是循环本身。
"""

from __future__ import annotations

import pytest

from agent_workbench import cli
from agent_workbench.demo import DemoInvariantError


def test_two_demo_switches_are_rejected_instead_of_silently_dropped():
    """两个动作开关同时给 → 报错退出，而不是悄悄只跑一个。"""
    with pytest.raises(SystemExit) as exc:
        cli.main(["--approval", "--gate"])
    assert exc.value.code == 2, "参数冲突该按配置错误退出（2）"


def test_a_demo_switch_swallows_nothing_when_combined_with_live():
    """容易被忽略的那个具体场景：`--approval --live` 不能把 `--live` 吃掉。

    如果 `--live` 排在链子后面，`--approval` 先命中，`--live` 就没了——
    而 `--live` 要花钱、要 key。用户以为在跑在线演示，其实跑的是离线审批。
    """
    with pytest.raises(SystemExit) as exc:
        cli.main(["--approval", "--live"])
    assert exc.value.code == 2


def test_self_test_conflicts_with_a_demo_switch():
    """自检也是一个动作，同样互斥。"""
    with pytest.raises(SystemExit) as exc:
        cli.main(["--self-test", "--approval"])
    assert exc.value.code == 2


def test_model_is_a_modifier_not_a_conflicting_action():
    """`--model` 是修饰符，不参与互斥——它本来就该跟 `--live` 搭配。

    它要是进了互斥组，`--live --model claude-opus-5` 就成了非法用法。
    """
    assert cli.main(["--approval", "--model", "some-model"]) == 0


def test_internal_invariant_failure_is_not_reported_as_a_config_error(capsys, monkeypatch):
    """内部不变式被破坏 → 退出码 1 + 「内部错误」，不是「配置错误」。

    用猴补丁把演示换成会抛内部错误的版本：真跑一遍演示没法制造这个局面，
    但**分类逻辑**必须被钉住——它正是「报错的说法要指向真正该看的地方」
    这条规则的落点。
    """

    def boom():
        raise DemoInvariantError("暂停之后没有留下检查点，无法续跑")

    monkeypatch.setattr(cli, "demo_resume", boom)
    assert cli.main(["--resume"]) == 1
    err = capsys.readouterr().err
    assert "内部错误" in err, "内部问题该说成内部错误"
    assert "配置错误" not in err, "别把内部问题说成配置问题——那会把人引向 .env"
    assert "暂停之后没有留下检查点" in err, "错误文本要原样带出来"
