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

from agent_workbench import cli, workbench
from agent_workbench.demo import DemoInvariantError
from agent_workbench.errors import ModelRateLimitError
from agent_workbench.models import ScriptedModel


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


# ---------------------------------------------------------------------------
# 配置漂移
# ---------------------------------------------------------------------------


def _patch_model(monkeypatch, name: str = "model-a") -> None:
    """把命令行用的模型换成脚本模型——离线，不联网。

    名字跟着 `--model` 走：这样「换了个模型续跑」在命令行上真的发生，
    而不是模型适配器内部换了剧本、名字没变。
    """

    def fake_build_model(provider: str, model_name: str | None = None):
        return ScriptedModel([{"text": "好了"}], name=model_name or name)

    monkeypatch.setattr(workbench, "build_model", fake_build_model)


def test_allow_config_drift_without_a_resume_is_rejected():
    """这个开关只对续跑有意义——没有「当初那次」，就没有可比的东西。

    静默忽略 = 用户以为放行了什么，其实什么都没发生。
    """
    assert cli.main(["--deepseek", "--allow-config-drift"]) == 2


def test_a_config_drift_on_the_command_line_is_reported_as_such(
    monkeypatch, tmp_path, capsys
):
    """换了模型续跑 -> 退出码 2 + 「配置不一致」，别混进「配置错误」里。

    「配置错误」会把人引向 `.env`，而真正该做的是决定要不要换配置。
    """
    _patch_model(monkeypatch)
    assert (
        cli.main(
            [
                "--deepseek",
                "--with-checkpoint",
                str(tmp_path),
                "--run-id",
                "job-1",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # 这次换个模型续跑。
    assert (
        cli.main(
            [
                "--deepseek",
                "--with-checkpoint",
                str(tmp_path),
                "--resume-run",
                "job-1",
                "--model",
                "model-b",
            ]
        )
        == 2
    )
    err = capsys.readouterr().err
    assert "配置不一致" in err, err
    assert "模型" in err, err


def test_the_bypass_flag_lets_the_command_line_run_through(
    monkeypatch, tmp_path, capsys
):
    """确认过差异还要续跑 -> `--allow-config-drift` 放行。"""
    _patch_model(monkeypatch)
    cli.main(["--deepseek", "--with-checkpoint", str(tmp_path), "--run-id", "job-1"])
    capsys.readouterr()

    assert (
        cli.main(
            [
                "--deepseek",
                "--with-checkpoint",
                str(tmp_path),
                "--resume-run",
                "job-1",
                "--model",
                "model-b",
                "--allow-config-drift",
            ]
        )
        == 0
    )


# ---------------------------------------------------------------------------
# 重试次数
# ---------------------------------------------------------------------------


def test_retry_attempts_without_a_real_model_run_is_rejected():
    """修饰符单独给 -> 报错退出，不静默忽略。"""
    assert cli.main(["--retry-attempts", "5"]) == 2


# ---------------------------------------------------------------------------
# 任务文本：--prompt 与位置参数
# ---------------------------------------------------------------------------


def test_the_task_can_be_given_as_a_positional_argument(monkeypatch, capsys):
    """位置参数是任务文本的第二个入口。

    早先 `python main.py --live --model X "任务"` 报的是 argparse 的
    「unrecognized arguments」——那句话说的是「参数不认识」，
    而人真正想问的是「任务怎么给我」。
    """
    _patch_model(monkeypatch)
    assert cli.main(["--deepseek", "把 100 美元换算成人民币"]) == 0
    assert "把 100 美元换算成人民币" in capsys.readouterr().out


def test_the_positional_task_is_the_same_thing_as_the_prompt(monkeypatch, capsys):
    """两个入口给的是**同一个**任务——跑出来的轨迹应该一模一样。"""
    _patch_model(monkeypatch)
    assert cli.main(["--deepseek", "同一个任务"]) == 0
    positional = capsys.readouterr().out
    assert cli.main(["--deepseek", "--prompt", "同一个任务"]) == 0
    assert capsys.readouterr().out == positional


def test_giving_the_task_twice_is_rejected():
    """位置参数与 --prompt 同时给 -> 说清楚用哪个，不默默挑一个。"""
    assert cli.main(["--deepseek", "--prompt", "甲", "乙"]) == 2


def test_a_positional_task_without_a_real_model_run_is_rejected():
    """任务文本只对真实模型运行有意义——离线演示里它没有对象。"""
    assert cli.main(["分析一下这个项目"]) == 2


def test_a_positional_task_cannot_be_combined_with_a_resume():
    """续跑的任务来自检查点——再给一个任务文本会被静默忽略，所以要报错。"""
    assert cli.main(["--deepseek", "--resume-run", "job-1", "另一个任务"]) == 2


def test_retry_attempts_below_one_is_rejected():
    """0 次尝试 = 一次都不试——那不是「重试」，那是「不跑」。"""
    assert cli.main(["--deepseek", "--retry-attempts", "0"]) == 2


def test_retry_attempts_of_one_is_allowed():
    """1 = 只试一次（不重试）——那是合法的。"""
    args = cli.build_parser().parse_args(["--deepseek", "--retry-attempts", "1"])
    assert args.retry_attempts == 1


def test_the_retry_count_is_shown_in_the_run_notes(monkeypatch, capsys):
    """给了几次就要说出来——这次运行到底怎么配的。"""
    _patch_model(monkeypatch)
    assert cli.main(["--deepseek", "--retry-attempts", "5"]) == 0
    out = capsys.readouterr().out
    assert "最多试 5 次" in out


# ---------------------------------------------------------------------------
# 模型调用失败
# ---------------------------------------------------------------------------


class _FailingModel(ScriptedModel):
    """每次调用都失败的模型。"""

    def __init__(self, error: BaseException) -> None:
        super().__init__([{"text": "用不到"}], name="failing")
        self._error = error

    def complete(self, request):  # type: ignore[override]
        raise self._error


def test_the_api_error_says_what_the_last_failure_was(monkeypatch, capsys):
    """「api_error」不告诉人是谁在失败——把最后一次失败的原因印出来。

    异常文本原本只进了轨迹，命令行上根本看不到。
    """
    monkeypatch.setattr(
        workbench,
        "build_model",
        lambda provider, model_name=None: _FailingModel(
            ModelRateLimitError("429 被限流了")
        ),
    )
    # `--retry-attempts 1`：不重试，免得自检真的等退避。
    assert cli.main(["--deepseek", "--retry-attempts", "1"]) == 4

    out = capsys.readouterr().out
    assert "api_error" in out
    assert "429 被限流了" in out, "要把最后一次失败的原因说出来"


def test_a_model_failure_is_not_reported_as_a_config_error(monkeypatch, capsys):
    """「模型调用失败」不是配置问题——说成「配置错误」会把人引向 `.env`。"""
    monkeypatch.setattr(cli, "_run_online", _raise_model_error)
    assert cli.main(["--deepseek"]) == 4
    err = capsys.readouterr().err
    assert "模型调用失败" in err
    assert "配置错误" not in err


def _raise_model_error(args):
    raise ModelRateLimitError("429 被限流了")
