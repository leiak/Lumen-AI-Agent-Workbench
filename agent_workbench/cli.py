"""命令行入口：`python main.py --deepseek` 等。

参数与退出码：
  --live / --deepseek  选在线演示的厂商
  --skill              跑 skill 调用演示（本地 markdown 技能文件）
  --fetch              跑抓取演示（skill 去官网取实时汇率，用本地假接口代替外网）
  --approval           跑审批闸门演示（破坏性工具先问人）
  --gate               跑验证门演示（答案没过验收就回灌反馈）
  --resume             跑检查点演示（暂停等人审批 -> 批准 -> 从断点续跑）
  --model              覆盖模型 ID
  --self-test          跑自检

上面这些**动作开关互斥**：一次只跑一个，同时给两个会报错退出（退出码 2）。
`--model` 是修饰符，不参与互斥。

**修饰符**（可以叠加，只对 `--live` / `--deepseek` 有意义）：

  --prompt TEXT           任务文本（默认是那条汇率换算任务）
  --with-gate [PATTERN]   打开验证门：答案必须匹配 PATTERN（默认「人民币」）
  --with-checkpoint [DIR] 打开检查点：每轮落盘到 DIR（默认 runs/）
  --with-approval         打开审批闸门：破坏性工具在终端里问人
  --run-id ID             运行标识（检查点的文件名，默认 run）
  --resume-run ID         从检查点续跑某次运行
  --allow-config-drift    续跑时跳过配置漂移核对（确认要换配置时才加）
  --sync-checkpoint       检查点同步写盘（默认后台写，不阻塞循环）
  --retry-attempts N      模型调用失败最多试几次（默认 3；1 = 不重试）

修饰符**只给真实模型运行时**才有意义；单独给会报错退出（退出码 2），
不静默忽略——静默忽略就是「用户以为开上了验证门，其实没有」。

退出码：
  0 = 交付了答案
  1 = 自检失败或内部不变式被破坏
  2 = 配置问题（缺 key / 缺依赖 / 参数用错）
  3 = 暂停等人审批（检查点已存，用 --resume-run 续跑）
  4 = 跑完了但没交付答案（门没过 / 轮次耗尽 / 护栏拦下 / API 报错）
"""
from __future__ import annotations

import argparse
import os
import sys

from .config import DEFAULT_MODEL, load_dotenv
from .demo import (
    DemoInvariantError,
    demo_approval,
    demo_fetch,
    demo_gate,
    demo_guardrail,
    demo_offline,
    demo_resume,
    demo_skill,
)
from .errors import ModelError
from .loop import STOP_API_ERROR, STOP_COMPLETED, STOP_FINISH, STOP_PENDING_APPROVAL
from .run_config import ConfigDriftError
from .self_test import self_test
from .usage import PRICE_ENV_VAR, price_override_problem
from .workbench import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_GATE_PATTERN,
    DEFAULT_TASK,
    InteractiveApproval,
    run_workbench,
)


def _modifier_problem(args: argparse.Namespace) -> str | None:
    """检查修饰符的用法。返回一句错误说明；没问题就返回 None。

    **为什么修饰符单独给要报错**：静默忽略修饰符 =
    「用户以为开上了验证门，其实没开」——
    那种失败比报错糟糕得多：它看起来完全正常。
    """
    used = [
        name
        for name, given in (
            ("--prompt", args.prompt is not None),
            ("--with-gate", args.with_gate is not None),
            ("--with-checkpoint", args.with_checkpoint is not None),
            ("--with-approval", bool(args.with_approval)),
            ("--run-id", args.run_id is not None),
            ("--resume-run", args.resume_run is not None),
            ("--allow-config-drift", bool(getattr(args, "allow_config_drift", False))),
            ("--sync-checkpoint", bool(getattr(args, "sync_checkpoint", False))),
            ("--retry-attempts", getattr(args, "retry_attempts", None) is not None),
        )
        if given
    ]
    if not used:
        return None
    if not (args.live or args.deepseek):
        return (
            f"{'、'.join(used)} 只对真实模型运行（--live / --deepseek）有意义；"
            "离线演示里三件套各有各的开关"
        )
    attempts = getattr(args, "retry_attempts", None)
    if attempts is not None and attempts < 1:
        # 0 次尝试 = 一次都不试——那不是「重试」，那是「不跑」。
        # 1 = 只试一次（不重试）——那是合法的。
        return f"--retry-attempts 至少是 1（1 = 不重试），得到 {attempts}"
    if getattr(args, "allow_config_drift", False) and args.resume_run is None:
        # 没有续跑就没有「当初那次」——这个开关没有对象。
        # 静默忽略 = 用户以为放行了什么，其实什么都没发生。
        return "--allow-config-drift 只对续跑（--resume-run）有意义"
    if args.resume_run is not None and args.prompt is not None:
        return (
            "--resume-run 与 --prompt 不能同时给：续跑的任务来自检查点，"
            "再给一个任务文本会被静默忽略"
        )
    if args.resume_run is not None and args.run_id is not None:
        return (
            "--resume-run 与 --run-id 不能同时给："
            "续跑的是哪一次运行由检查点自己决定"
        )
    return None


def _run_notes(
    args: argparse.Namespace, checkpoint_dir: str | None, run_id: str
) -> list[str]:
    """这次运行开了哪些东西——摆出来，别让人猜。"""
    notes: list[str] = []
    if args.prompt is not None:
        notes.append(f"任务：{args.prompt}")
    if args.with_gate is not None:
        notes.append(f"验证门：答案必须匹配正则「{args.with_gate}」")
    if checkpoint_dir:
        if args.resume_run is not None:
            # 续跑时是哪一次运行**由检查点自己决定**，不是命令行——
            # 这里印一个 run_id 会印错（命令行给的那个根本没被用上）。
            notes.append(f"检查点：{checkpoint_dir}（续跑 {args.resume_run}）")
        else:
            notes.append(f"检查点：{checkpoint_dir}（run_id={run_id}）")
    if args.with_approval:
        notes.append("审批闸门：破坏性工具在终端里问人")
    if args.resume_run is not None:
        notes.append(f"续跑：{args.resume_run}")
    attempts = getattr(args, "retry_attempts", None)
    if attempts is not None:
        notes.append(f"模型重试：最多试 {attempts} 次")
    return notes


def _resume_command(args: argparse.Namespace, checkpoint_dir: str, run_id: str) -> str:
    """把「怎么续跑」拼成一条可以直接粘的命令。

    **审批开关必须带上**：审批策略住在配置里，**不在检查点里**——
    少带一个 `--with-approval`，恢复时会「决定不了」而再次停下。

    **模型也必须带上**（给了 `--model` 的时候）：续跑时配置要对得上
    （换了模型会被漂移核对拦下，见 `run_config.py`），
    而模型 id 也不在检查点里——这条命令得**自己复现**当初那次配置，
    否则它自己印出来的命令就会被自己拦下。
    """
    parts = ["python main.py", "--deepseek" if args.deepseek else "--live"]
    if args.with_gate is not None:
        parts.append(f'--with-gate "{args.with_gate}"')
    if args.model is not None:
        parts.append(f"--model {args.model}")
    parts.append(f"--with-checkpoint {checkpoint_dir}")
    parts.append("--with-approval")
    parts.append(f"--resume-run {run_id}")
    return " ".join(parts)


def _run_exit_code(
    result,
    args: argparse.Namespace,
    checkpoint_dir: str | None,
    policy: InteractiveApproval | None = None,
) -> int:
    """把停止原因翻译成退出码，并把「暂停」这件事讲清楚。"""
    reason = result.stop_reason
    if reason in (STOP_COMPLETED, STOP_FINISH):
        return 0
    if reason == STOP_PENDING_APPROVAL:
        pending = result.pending_approval
        tool = pending.tool_name if pending is not None else "（未知工具）"
        turn = pending.turn if pending is not None else 0
        print(f"\n[暂停] 停下来等审批：工具 {tool}（第 {turn} 轮）")
        checkpoint = result.checkpoint
        run_id = (
            checkpoint.run_id
            if checkpoint is not None
            else (args.run_id or "run")
        )
        if checkpoint_dir:
            path = os.path.join(checkpoint_dir, run_id + ".json")
            # **先看文件在不在**：后台写入 + 等待超时都可能让「存好了」变成谎话。
            # 印一句「已存到」而文件其实没落盘，人照着续跑命令跑一遍才发现——
            # 那时候已经晚了（检查点里没有挂起事项，人批过的批准也丢了）。
            if os.path.isfile(path):
                print(f"[暂停] 检查点已存到 {path}")
            else:
                print(f"[暂停] 检查点**没能确认落盘**：{path}")
                print("       写入超时或失败了。续跑前请先确认这个文件存在。")
            print("[暂停] 批完之后这样续跑：")
            print("  " + _resume_command(args, checkpoint_dir, run_id))
            if policy is not None and not policy.can_ask():
                # **别印一条在原地打转的命令**：管道 / CI 里 stdin 不是终端，
                # 闸门根本问不到人——这条续跑命令再跑一遍还是暂停。
                # 说清楚在哪儿能批，比让人反复重跑同一句有用。
                print(
                    "[暂停] 注意：当前 stdin 不是交互式终端，闸门问不到人——"
                    "上面那条命令要在**终端里**跑才会批准；"
                    "脚本里请用库接口 run_workbench(approval_policy=…) 自己决定。"
                )
        else:
            print("[暂停] 这次没开检查点——加 --with-checkpoint 才续得上")
        return 3
    if reason == STOP_API_ERROR:
        # 把**最后一次失败的原因**印出来：异常文本只进了轨迹，
        # 命令行上原本根本看不到——用户只知道「api_error」，
        # 不知道是限流了、key 不对，还是网络断了。
        last = _last_error_text(result.trajectory)
        print(f"\n[未交付] 停止原因：{reason}")
        if last:
            print(f"        最后一次失败：{last}")
        return 4
    print(f"\n[未交付] 停止原因：{reason}")
    return 4


def _last_error_text(trajectory) -> str:
    """轨迹里最后一条 `error` 事件的文本（没有就空串）。"""
    for event in reversed(getattr(trajectory, "events", []) or []):
        if event.kind == "error":
            return event.text
    return ""


def _run_online(args: argparse.Namespace) -> int:
    """跑一次**真实模型**的运行，三件套按命令行给的接上。"""
    provider = "deepseek" if args.deepseek else "anthropic"
    checkpoint_dir = args.with_checkpoint
    if args.resume_run is not None and checkpoint_dir is None:
        checkpoint_dir = DEFAULT_CHECKPOINT_DIR
    run_id = args.run_id or "run"

    model_name = args.model
    if model_name is None:
        model_name = (
            os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
            if args.deepseek
            else DEFAULT_MODEL
        )

    notes = _run_notes(args, checkpoint_dir, run_id)
    print("=" * 78)
    print(
        "在线运行（真实 "
        f"{'DeepSeek' if args.deepseek else 'Anthropic'} API，模型 {model_name}）"
    )
    print("=" * 78)
    for note in notes:
        print(f"  {note}")
    if notes:
        print("-" * 78)

    policy = InteractiveApproval() if args.with_approval else None
    result = run_workbench(
        provider=provider,
        model_name=args.model,
        task=args.prompt or DEFAULT_TASK,
        gate_pattern=args.with_gate,
        checkpoint_dir=checkpoint_dir,
        approval_policy=policy,
        run_id=run_id,
        resume_run=args.resume_run,
        allow_config_drift=bool(getattr(args, "allow_config_drift", False)),
        background_checkpoint=not bool(getattr(args, "sync_checkpoint", False)),
        retry_attempts=getattr(args, "retry_attempts", None),
    )
    print(result.trajectory.render())
    print("\n最终答案:", result.answer)
    _print_cost(result)
    return _run_exit_code(result, args, checkpoint_dir, policy)


def _print_cost(result) -> None:
    """单独一行成本：**算不出来就说算不出来**，并给出覆盖的办法。

    金额算不出来**不是**「这次免费」——报 0 会被读成免费，
    而真相是「这个模型的价格表里没有它」（见 ADR-0015）。
    """
    usage = result.usage
    print(f"[成本] {usage.amount_text()}")
    problem = price_override_problem()
    if problem is not None:
        # 覆盖写坏了却没人吭声 = 用户以为自己按自定义价算的。
        print(f"       价格覆盖没生效：{problem}")
    elif usage.cost_usd is None:
        print(
            f"       用 {PRICE_ENV_VAR} 覆盖价格表"
            '（JSON，如 {"deepseek-chat": {"input": 2.0, "output": 8.0}}）'
        )


def build_parser() -> argparse.ArgumentParser:
    """造命令行解析器。

    **单独一个函数**（而不是塞在 `main` 里）：参数怎么解析是可以单独验的，
    而「`--with-gate` 会不会把下一个开关当成正则吃掉」这种问题，
    只有拿到真正的解析器才问得出来。
    """
    parser = argparse.ArgumentParser(
        prog="agentworkbench",
        description="智能体工作台（Agent Workbench）——可中断、可验证、人在环的最小智能体工作台",
    )
    # 演示开关**互斥**：一次只跑一个。
    # 这里如果是一条 if/elif 链——同时给两个，多的那个会被**静默吃掉**：
    # `--approval --gate` 只跑 approval，`--approval --live` 连 `--live` 也没了。
    # 用户以为自己跑了两场，其实只跑了一场，而且没有任何提示。
    # 宁可报错退出，也不替用户猜他要哪个。
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true", help="调用真实 Anthropic API（claude-opus-5）")
    group.add_argument("--deepseek", action="store_true", help="调用真实 DeepSeek API（OpenAI 兼容）")
    group.add_argument("--skill", action="store_true", help="skill 调用演示（本地 markdown 技能文件）")
    group.add_argument("--fetch", action="store_true", help="抓取演示（skill 去官网取实时汇率）")
    group.add_argument("--approval", action="store_true", help="审批闸门演示（破坏性工具先问人）")
    group.add_argument("--gate", action="store_true", help="验证门演示（答案没过验收就回灌反馈）")
    group.add_argument("--resume", action="store_true", help="检查点与恢复演示（暂停 -> 批准 -> 续跑）")
    group.add_argument("--self-test", action="store_true", help="运行自检")
    # `--model` 是**修饰符**不是动作：它跟 `--live` / `--deepseek` 搭配使用，
    # 所以不能进互斥组。
    parser.add_argument("--model", default=None, help="覆盖模型 ID（--live / --deepseek 通用）")
    # 下面这几个也是**修饰符**：它们不选「跑哪一场演示」，只改「这一场怎么跑」。
    # 单独给它们（不配 --live / --deepseek）会报错退出，不静默忽略。
    parser.add_argument(
        "--prompt",
        default=None,
        metavar="TEXT",
        help="任务文本（--live / --deepseek 用）",
    )
    parser.add_argument(
        "--with-gate",
        nargs="?",
        const=DEFAULT_GATE_PATTERN,
        default=None,
        metavar="PATTERN",
        help=f"打开验证门：答案必须匹配 PATTERN（默认「{DEFAULT_GATE_PATTERN}」）",
    )
    parser.add_argument(
        "--with-checkpoint",
        nargs="?",
        const=DEFAULT_CHECKPOINT_DIR,
        default=None,
        metavar="DIR",
        help=f"打开检查点：每轮落盘到 DIR（默认 {DEFAULT_CHECKPOINT_DIR}）",
    )
    parser.add_argument(
        "--with-approval",
        action="store_true",
        help="打开审批闸门：破坏性工具在终端里问人",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        metavar="ID",
        help="运行标识：检查点的文件名（默认 run）",
    )
    parser.add_argument(
        "--resume-run",
        default=None,
        metavar="ID",
        help="从检查点续跑某次运行（配合 --with-checkpoint 的目录）",
    )
    parser.add_argument(
        "--allow-config-drift",
        action="store_true",
        help="续跑时跳过配置漂移核对（确认要换模型/换门时才加，必须配 --resume-run）",
    )
    parser.add_argument(
        "--sync-checkpoint",
        action="store_true",
        help="检查点同步写盘（默认后台写：卡住的存储不会卡住循环）",
    )
    parser.add_argument(
        "--retry-attempts",
        type=int,
        default=None,
        metavar="N",
        help="模型调用失败最多试几次（默认 3；1 = 不重试）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # 修饰符的用法检查**在一切动作之前**：
    # 放在后面的话，`--self-test --with-gate` 会把 `--with-gate` 静默吃掉。
    problem = _modifier_problem(args)
    if problem is not None:
        print(f"配置错误：{problem}", file=sys.stderr)
        return 2

    # 允许用脚本同目录的 .env 提供凭证；已存在的环境变量优先
    load_dotenv()
    if args.self_test:
        return self_test()
    try:
        if args.approval:
            demo_approval()
        elif args.gate:
            demo_gate()
        elif args.resume:
            demo_resume()
        elif args.deepseek or args.live:
            return _run_online(args)
        elif args.skill:
            demo_skill()
        elif args.fetch:
            demo_fetch()
        else:
            demo_offline()
            print()
            demo_guardrail()
    except DemoInvariantError as exc:
        # 内部不变式被破坏——**不是**配置问题。
        # 说成「配置错误」会把人引向 `.env`，而真正该看的是循环本身。
        print(f"内部错误：{exc}", file=sys.stderr)
        return 1
    except ConfigDriftError as exc:
        # 配置漂移**不是**「配置写错了」——是你要的两件事对不上。
        # 说成「配置错误」会把人引向 `.env`，而真正该做的是决定要不要换配置。
        # 单独一个分支：它自带该怎么做的说明（绕过开关）。
        print(f"配置不一致：{exc}", file=sys.stderr)
        return 2
    except ModelError as exc:
        # 「模型调用失败」**不是**配置问题。
        # 说成「配置错误」会把人引向 `.env`，而真正该看的是配额、
        # 网络还是上游服务（key 不对的那部分文案里已经说了）。
        print(f"模型调用失败：{exc}", file=sys.stderr)
        return 4
    except RuntimeError as exc:
        # 缺凭证/缺依赖这类配置问题，给一行清楚的提示，而不是一屏 traceback
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
