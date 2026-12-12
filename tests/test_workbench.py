"""真实模型 + 三件套那条组合：装配得对不对。

这里**不联网**：模型用 `ScriptedModel` 顶替，只测装配——
「验证门接上了吗」「检查点落盘了吗」「暂停与续跑接得上吗」。

**规则只住一份**：这里断言的是**公开可观察的事实**
（停止原因、轨迹里的观察、检查点文件），不复制 `gates.py` /
`approval.py` / `checkpoint.py` 内部的判定规则。
"""

from __future__ import annotations

import io
import json

import pytest

from agent_workbench import cli, workbench
from agent_workbench.approval import ApprovalDecision, ApprovalRequest
from agent_workbench.checkpoint import Checkpoint, FileCheckpointStore
from agent_workbench.checkpoint_writer import BackgroundCheckpointWriter
from agent_workbench.loop import (
    STOP_COMPLETED,
    STOP_GATE_FAILED,
    STOP_MAX_TURNS,
    STOP_PENDING_APPROVAL,
    AgentResult,
)
from agent_workbench.messages import MessageBuffer
from agent_workbench.models import ScriptedModel
from agent_workbench.tools import ToolRegistry
from agent_workbench.trajectory import Trajectory


def _request(tool: str = "delete_file") -> ApprovalRequest:
    return ApprovalRequest(
        call_id="call-1",
        tool_name=tool,
        args={"path": "report.txt"},
        turn=2,
        reason="删除一个文件（破坏性操作）。",
    )


class _Nobody:
    """问不到人的审批策略：返回 None = 决定不了（要暂停等人）。"""

    def decide(self, request: ApprovalRequest) -> ApprovalDecision | None:
        return None


def _destructive_registry() -> tuple[ToolRegistry, list[str]]:
    """一个带破坏性工具的注册表，外加一份「它真的执行过哪些」的记录。"""
    registry = ToolRegistry()
    calls: list[str] = []

    @registry.tool(
        "delete_file",
        "删除一个文件（破坏性操作）。",
        {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        destructive=True,
    )
    def delete_file(args):
        calls.append(args["path"])
        return f"已删除 {args['path']}"

    return registry, calls


# ---------------------------------------------------------------------------
# 终端里问人
# ---------------------------------------------------------------------------


def test_interactive_approval_approves_on_yes():
    policy = workbench.InteractiveApproval(
        stream=io.StringIO(), reader=io.StringIO("y\n"), interactive=True
    )
    decision = policy.decide(_request())
    assert decision is not None, "问得到人就得给个决定"
    assert decision.approved is True


def test_interactive_approval_denies_on_no():
    policy = workbench.InteractiveApproval(
        stream=io.StringIO(), reader=io.StringIO("n\n"), interactive=True
    )
    decision = policy.decide(_request())
    assert decision is not None
    assert decision.approved is False


def test_interactive_approval_denies_when_the_answer_is_unclear():
    """空回车 / 看不懂的词 -> 拒绝（fail-closed），不是放行。"""
    policy = workbench.InteractiveApproval(
        stream=io.StringIO(), reader=io.StringIO("\n"), interactive=True
    )
    decision = policy.decide(_request())
    assert decision is not None, "问得到人就必须有决定"
    assert decision.approved is False, "没明确批准就不放行"


def test_interactive_approval_pauses_when_there_is_nobody_to_ask():
    """问不到人（不是终端）-> **决定不了**，不是放行，也不是拒绝。

    这是「暂停等人」那条路的入口：循环会存下检查点、停着等。
    """
    policy = workbench.InteractiveApproval(
        stream=io.StringIO(), reader=io.StringIO("y\n")
    )
    assert policy.decide(_request()) is None


def test_interactive_approval_does_not_read_a_non_terminal_stdin():
    """不是终端的 stdin 可能是一根永远不关闭的管道——不能去读它。

    读一次 `readline()` 就会永远等下去：一个卡住的 CLI 比停下来糟糕得多。
    """
    reader = io.StringIO("y\n")
    policy = workbench.InteractiveApproval(stream=io.StringIO(), reader=reader)
    assert policy.decide(_request()) is None
    assert reader.read() == "y\n", "问不到人的时候，输入不该被消费掉"


def test_interactive_approval_says_whether_it_can_ask():
    """`can_ask()` 得能问出「这次能不能批准」——命令行要靠它说清楚话。"""
    terminal = workbench.InteractiveApproval(
        stream=io.StringIO(), reader=io.StringIO("y\n"), interactive=True
    )
    pipe = workbench.InteractiveApproval(stream=io.StringIO(), reader=io.StringIO("y\n"))
    assert terminal.can_ask() is True
    assert pipe.can_ask() is False


# ---------------------------------------------------------------------------
# 装配：示例工具有没有破坏性的那个
# ---------------------------------------------------------------------------


def test_the_example_registry_has_a_destructive_tool():
    """示例里必须有一个破坏性工具——否则审批闸门永远不会被问到。

    而且它删的是**注册表自己的内存字典**，不碰磁盘。
    """
    registry = workbench.build_demo_registry()
    destructive = registry.get("kv_delete")
    assert destructive is not None, "示例里得有破坏性工具"
    assert destructive.destructive is True
    # 普通工具**不该**是破坏性的：审批闸门只问破坏性的那些。
    normal = registry.get("kv_get")
    assert normal is not None
    assert normal.destructive is False


# ---------------------------------------------------------------------------
# 装配：验证门 + 检查点
# ---------------------------------------------------------------------------


def test_run_workbench_wires_the_gate_and_writes_the_checkpoint(tmp_path):
    """第一版答案缺单位 -> 门打回 -> 第二版带单位 -> 通过；检查点落盘。"""
    script = [
        {"text": "100 美元等于 725。"},
        {"text": "100 美元按汇率 7.25 约合 725.00 元人民币。"},
    ]
    result = workbench.run_workbench(
        provider="deepseek",
        model=ScriptedModel(script, name="scripted-workbench"),
        gate_pattern="人民币",
        checkpoint_dir=str(tmp_path),
        run_id="job-42",
    )

    assert result.stop_reason == STOP_COMPLETED
    assert "人民币" in result.answer

    # 门**真的**打回过一次（不是「压根没开门所以直接过了」）。
    assert result.checkpoint is not None
    assert result.checkpoint.gate_attempts == 1

    # 检查点落了盘，文件名就是 run_id。
    saved = json.loads((tmp_path / "job-42.json").read_text(encoding="utf-8"))
    assert saved["run_id"] == "job-42"
    assert saved["gate_attempts"] == 1


def test_run_workbench_without_a_gate_lets_the_first_answer_through(tmp_path):
    """没开门就不该拦——「门不通过不是终点」的前提是**有门**。"""
    script = [{"text": "100 美元等于 725。"}]
    result = workbench.run_workbench(
        provider="deepseek",
        model=ScriptedModel(script, name="scripted-no-gate"),
        checkpoint_dir=str(tmp_path),
    )
    assert result.stop_reason == STOP_COMPLETED
    assert result.answer == "100 美元等于 725。"


def test_run_workbench_rejects_an_unknown_provider():
    """厂商名拼错要立刻说清楚，不能默默回落到别的厂商。"""
    with pytest.raises(ValueError):
        workbench.run_workbench(provider="deepseek-chat")


# ---------------------------------------------------------------------------
# 装配：审批暂停与续跑
# ---------------------------------------------------------------------------


def test_run_workbench_pauses_and_then_resumes_the_same_run(tmp_path):
    """破坏性工具要审批 -> 暂停并存检查点 -> 批准 -> 从断点续跑并真的执行。

    **两次跑用同一个模型身份**：续跑时的配置漂移核对会看「当初那次」
    用的模型是谁（见 `tests/test_config_drift.py`）。这里测的是
    「暂停 -> 续跑」这条流程，模型身份保持不变才不会先被漂移拦下。
    """
    registry, calls = _destructive_registry()
    script = [
        {
            "thinking": "要删文件。",
            "tools": [{"name": "delete_file", "input": {"path": "report.txt"}}],
        },
    ]

    paused = workbench.run_workbench(
        provider="deepseek",
        model=ScriptedModel(script, name="scripted-workbench"),
        registry=registry,
        approval_policy=_Nobody(),
        checkpoint_dir=str(tmp_path),
        run_id="job-7",
    )

    assert paused.stop_reason == STOP_PENDING_APPROVAL
    assert paused.pending_approval is not None
    assert paused.pending_approval.tool_name == "delete_file"
    assert (tmp_path / "job-7.json").is_file(), "暂停必须留下检查点，否则无从续跑"
    assert calls == [], "暂停时破坏性工具不该已经执行"

    # 续跑：同一个 run_id，同一个目录。策略这次能拍板了。
    class _Yes:
        def decide(self, request: ApprovalRequest) -> ApprovalDecision | None:
            return ApprovalDecision.approve("人批准了")

    resumed = workbench.run_workbench(
        provider="deepseek",
        model=ScriptedModel([{"text": "已经删掉了 report.txt。"}], name="scripted-workbench"),
        registry=registry,
        approval_policy=_Yes(),
        checkpoint_dir=str(tmp_path),
        resume_run="job-7",
    )

    assert resumed.stop_reason == STOP_COMPLETED
    assert calls == ["report.txt"], "批准后挂起的那次调用要真的执行"


def test_run_workbench_says_so_when_the_checkpoint_is_missing(tmp_path):
    """续跑一个不存在的运行 -> 说清楚，别当成「从头开始」。"""
    with pytest.raises(RuntimeError) as exc:
        workbench.run_workbench(
            provider="deepseek",
            model=ScriptedModel([], name="scripted"),
            checkpoint_dir=str(tmp_path),
            resume_run="nope",
        )
    assert "nope" in str(exc.value)


# ---------------------------------------------------------------------------
# 命令行：修饰符的用法
# ---------------------------------------------------------------------------


def test_modifiers_without_a_real_model_run_are_rejected(capsys):
    """修饰符单独给 -> 报错退出，而不是静默忽略。

    静默忽略的后果是「用户以为开上了验证门，其实没开」——
    那种失败看起来完全正常。
    """
    assert cli.main(["--with-gate"]) == 2
    err = capsys.readouterr().err
    assert "--with-gate" in err
    assert "--live" in err, "错误里要说出正确的用法"


def test_self_test_does_not_silently_swallow_a_modifier(capsys):
    """`--self-test --with-gate` 也要报错：修饰符被吃掉等于没给。"""
    assert cli.main(["--self-test", "--with-gate"]) == 2
    assert "--with-gate" in capsys.readouterr().err


def test_resume_and_prompt_cannot_be_combined():
    """续跑的任务来自检查点——再给一个任务文本就会被静默忽略。"""
    assert cli.main(["--deepseek", "--resume-run", "job-1", "--prompt", "做点事"]) == 2


def test_resume_and_run_id_cannot_be_combined():
    """续跑哪一次运行由检查点自己决定，不能两个都指定。"""
    assert cli.main(["--deepseek", "--resume-run", "job-1", "--run-id", "job-2"]) == 2


def test_a_modifier_does_not_swallow_the_next_flag():
    """`--with-gate` 后面跟别的开关时，前者**不吃**后者的名字。

    `--with-gate` 的值是可选的（不给就是默认正则），
    但「可选」不能变成「把下一个开关当成正则吃掉」——
    那会让 `--with-gate --with-approval` 变成「门 = '--with-approval'」，
    于是验证门永远匹配不上，答案被反复打回。
    """
    args = cli.build_parser().parse_args(
        ["--deepseek", "--with-gate", "--with-approval"]
    )
    assert args.with_gate == "人民币", "不给值时用默认正则"
    assert args.with_approval is True, "后面的开关没被当成正则吃掉"


def test_with_gate_takes_an_explicit_pattern():
    args = cli.build_parser().parse_args(["--deepseek", "--with-gate", "美元|人民币"])
    assert args.with_gate == "美元|人民币"


# ---------------------------------------------------------------------------
# 命令行：退出码
# ---------------------------------------------------------------------------


def _result(stop_reason: str, **kwargs):
    return AgentResult(
        kwargs.get("answer", ""),
        stop_reason,
        Trajectory(),
        MessageBuffer(),
        checkpoint=kwargs.get("checkpoint"),
        pending_approval=kwargs.get("pending_approval"),
    )


def test_exit_codes_distinguish_delivered_paused_and_not_delivered(capsys):
    """0 = 交付了答案；3 = 暂停等人审批；4 = 跑完了但没交付。

    这三个要分得开：脚本得能区分「完了」「等我批」「黄了」。
    """
    args = cli.build_parser().parse_args(
        ["--deepseek", "--with-approval", "--with-checkpoint", "runs/", "--run-id", "job-1"]
    )

    assert cli._run_exit_code(_result(STOP_COMPLETED), args, None) == 0

    paused = _result(
        STOP_PENDING_APPROVAL,
        checkpoint=Checkpoint(run_id="job-1"),
        pending_approval=ApprovalRequest("c1", "kv_delete", {"key": "fx_rate"}, 2),
    )
    assert cli._run_exit_code(paused, args, "runs/") == 3
    out = capsys.readouterr().out
    assert "kv_delete" in out, "暂停要说清楚在等哪个工具"
    assert "--resume-run job-1" in out, "要给出可以直接粘的续跑命令"

    assert cli._run_exit_code(_result(STOP_GATE_FAILED), args, None) == 4
    assert "gate_failed" in capsys.readouterr().out


def test_running_out_of_turns_says_how_to_give_the_model_more_room(capsys):
    """「跑了一点就停了」最常见的原因是轮次用完了——要说下一步怎么办。

    只印一个 ``max_turns`` 等于把话咽回去：
    用户不知道是该加轮次、还是该换个模型。
    """
    args = cli.build_parser().parse_args(["--deepseek"])

    assert cli._run_exit_code(_result(STOP_MAX_TURNS), args, None) == 4
    out = capsys.readouterr().out
    assert "--max-turns" in out, out


def test_a_pause_in_a_pipe_says_that_the_resume_command_needs_a_terminal(capsys):
    """管道里问不到人 -> 别只印一条「粘上去就能续跑」的命令。

    那条命令在管道里再跑一遍还是原地暂停（闸门照样问不到人），
    说清楚「要在终端里跑」比让人反复重跑同一句有用。
    """
    args = cli.build_parser().parse_args(
        ["--deepseek", "--with-approval", "--with-checkpoint", "runs/", "--run-id", "job-1"]
    )
    paused = _result(
        STOP_PENDING_APPROVAL,
        checkpoint=Checkpoint(run_id="job-1"),
        pending_approval=ApprovalRequest("c1", "kv_delete", {"key": "fx_rate"}, 2),
    )
    pipe = workbench.InteractiveApproval(stream=io.StringIO(), reader=io.StringIO(""))
    assert cli._run_exit_code(paused, args, "runs/", pipe) == 3
    out = capsys.readouterr().out
    assert "不是交互式终端" in out
    assert "终端里" in out


# ---------------------------------------------------------------------------
# 命令行：暂停 -> 续跑（全程离线，模型用脚本顶替）
# ---------------------------------------------------------------------------


def _patch_model(monkeypatch, scripts: list[list[dict]]) -> None:
    """让 `run_workbench` 造出来的模型是脚本模型，不联网。

    每次调用 `build_model` 换一段剧本——第一段负责「请求破坏性工具」，
    第二段负责「工具执行完之后给出答案」。

    **模型身份保持不变**：续跑时的配置漂移核对会看「当初那次」用的模型是谁
    （见 `tests/test_config_drift.py`）。这里测的是命令行上的「暂停 -> 续跑」
    流程，剧本换了、身份不能换。
    """
    state = {"n": 0}

    def fake_build_model(provider: str, model_name: str | None = None):
        index = min(state["n"], len(scripts) - 1)
        state["n"] += 1
        return ScriptedModel(scripts[index], name="scripted-cli")

    monkeypatch.setattr(workbench, "build_model", fake_build_model)


def test_cli_resumes_and_finishes_when_the_terminal_approves(monkeypatch, tmp_path, capsys):
    """命令行上的暂停 -> 续跑：终端里批准 -> 挂起的那次调用**真的执行**。

    这条路径之前只有库接口的版本（用的是手写的策略），
    命令行这一侧——`--resume-run` 真的把检查点读回来、真的执行了工具——
    没有被测到。
    """
    _patch_model(
        monkeypatch,
        [
            [
                {
                    "thinking": "要删掉这个键。",
                    "tools": [{"name": "kv_delete", "input": {"key": "fx_rate"}}],
                }
            ],
            [{"text": "已经删掉了 fx_rate。"}],
        ],
    )
    # 第一次跑：闸门问不到人（pytest 的 stdin 不是终端）-> 暂停、存检查点。
    assert (
        cli.main(
            [
                "--deepseek",
                "--with-approval",
                "--with-checkpoint",
                str(tmp_path),
                "--run-id",
                "job-cli",
            ]
        )
        == 3
    )
    assert (tmp_path / "job-cli.json").is_file(), "暂停必须留下检查点"
    out = capsys.readouterr().out
    assert "不是交互式终端" in out
    assert "--resume-run job-cli" in out

    # 第二次跑：终端里批准。命令行这条命令本身只认终端——
    # 这里把它换成「像终端一样」的策略，走的是同一段代码。
    monkeypatch.setattr(
        cli,
        "InteractiveApproval",
        lambda: workbench.InteractiveApproval(
            stream=io.StringIO(), reader=io.StringIO("y\n"), interactive=True
        ),
    )
    assert (
        cli.main(
            [
                "--deepseek",
                "--with-approval",
                "--with-checkpoint",
                str(tmp_path),
                "--resume-run",
                "job-cli",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "已经删掉了 fx_rate" in out, "批准之后模型得真给出答案"


# ---------------------------------------------------------------------------
# 装配：后台写入
# ---------------------------------------------------------------------------


def _spy_on_loops(monkeypatch) -> list:
    """装一个会记账的循环——看入口到底把什么交给了循环。"""
    created: list = []
    original = workbench.ReActLoop

    class _Spy(original):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            created.append(self)

    monkeypatch.setattr(workbench, "ReActLoop", _Spy)
    return created


def test_run_workbench_writes_in_the_background_by_default(monkeypatch, tmp_path):
    """入口默认开后台写入——命令行走的是真实部署路径。

    卡住的存储不该卡住整个循环（见 `checkpoint_writer.py`）。
    """
    created = _spy_on_loops(monkeypatch)
    workbench.run_workbench(
        provider="deepseek",
        model=ScriptedModel([{"text": "好了"}], name="scripted-bg"),
        checkpoint_dir=str(tmp_path),
    )

    assert created, "应该造出过循环"
    assert isinstance(created[0].config.checkpoint_store, BackgroundCheckpointWriter)


def test_the_background_writer_can_be_turned_off(monkeypatch, tmp_path):
    """`--sync-checkpoint` / `background_checkpoint=False` -> 回到同步落盘。"""
    created = _spy_on_loops(monkeypatch)
    workbench.run_workbench(
        provider="deepseek",
        model=ScriptedModel([{"text": "好了"}], name="scripted-sync"),
        checkpoint_dir=str(tmp_path),
        background_checkpoint=False,
    )

    store = created[0].config.checkpoint_store
    assert isinstance(store, FileCheckpointStore)
    assert not isinstance(store, BackgroundCheckpointWriter)


def test_the_checkpoint_still_lands_on_disk_with_the_background_writer(tmp_path):
    """后台写入**也要真的落盘**——「检查点已存到」这句话得是真的。"""
    result = workbench.run_workbench(
        provider="deepseek",
        model=ScriptedModel([{"text": "好了"}], name="scripted-bg"),
        checkpoint_dir=str(tmp_path),
        run_id="job-bg",
    )

    assert result.stop_reason == STOP_COMPLETED
    assert (tmp_path / "job-bg.json").is_file()


def test_max_tokens_can_be_lowered_by_env(monkeypatch):
    """`AGENT_MAX_TOKENS` 能把单次响应的输出上限调小（本地模型常用）。"""
    monkeypatch.setenv("AGENT_MAX_TOKENS", "2048")
    assert workbench._max_tokens() == 2048


def test_max_tokens_falls_back_on_a_broken_env_value(monkeypatch):
    """写错的值不该把整条链路搞坏——回落到默认值。"""
    monkeypatch.setenv("AGENT_MAX_TOKENS", "很多")
    assert workbench._max_tokens() == workbench.DEFAULT_MAX_TOKENS
    monkeypatch.setenv("AGENT_MAX_TOKENS", "0")
    assert workbench._max_tokens() == workbench.DEFAULT_MAX_TOKENS
