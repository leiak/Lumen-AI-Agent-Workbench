"""检查点接进循环后的行为：每轮落盘 + 运行结束留终态 + 恢复后续跑。

这一组测试各自守着一条**不能被悄悄拆掉的防线**——
「防线在，就要有测试在守」：

  * `test_checkpoint_is_saved_each_turn`
      检查点确实落了盘。
  * `test_resume_continues_from_checkpoint` / `test_resume_restores_buffer_roles`
      恢复路径没被落盘机制改坏。
  * `test_file_store_persists_across_loops`
      落盘的**跨进程**那一半（文件存储）。
  * `test_checkpoint_write_failure_does_not_break_the_loop`
      **坑五**：写盘失败不许拖垮主链路（记 warning，运行照常完成）。
  * `test_the_result_carries_a_final_checkpoint`
      **终态保存**本身——拿掉 `run()` 里那一段，这条就红。
  * `test_the_pause_checkpoint_is_not_overwritten_by_the_final_save`
      **坑一**：终态保存**不能**覆盖暂停时存的那一份
      （挂起事项与 `decided` 都是不可再推导的，冲掉 = 人批过的批准丢了）。
  * `test_the_checkpoint_is_written_during_the_run_not_only_at_the_end`
      **每轮末落盘**——拿掉 `_drive()` 里那三行，这条就红。
  * `test_the_invalid_tool_use_path_also_leaves_a_checkpoint`
      **坑四**：`invalid_tool_use` 那条中止路径也要留下现场。
  * `test_the_gate_retry_turns_also_leave_a_checkpoint`
      **门重试轮也落盘**——门重试期间被杀，预算不能被清零。
  * `test_the_per_turn_save_only_happens_when_a_store_is_configured`
      **每轮落盘只有配了存储才做**——这条规则有测试在守。
"""

from collections.abc import Sequence
import threading
import time
from typing import Any

from agent_workbench.approval import ApprovalDecision, ScriptedApproval
from agent_workbench.checkpoint import (
    Checkpoint,
    CheckpointStore,
    FileCheckpointStore,
    MemoryCheckpointStore,
)
from agent_workbench.checkpoint_writer import BackgroundCheckpointWriter
from agent_workbench.gates import Gate, GateVerdict
from agent_workbench.loop import (
    STOP_CHECKPOINT_INVALID,
    STOP_COMPLETED,
    STOP_GATE_FAILED,
    STOP_INVALID_TOOL_USE,
    STOP_PENDING_APPROVAL,
    AgentConfig,
    ReActLoop,
    wire_shape_problems,
)
from agent_workbench.messages import MessageBuffer, ToolCall
from agent_workbench.models import Model, ModelRequest, ModelResponse, ScriptedModel
from agent_workbench.tools import ToolRegistry
from agent_workbench.trajectory import Trajectory


def _registry() -> ToolRegistry:
    """一个带**非破坏性**工具（`echo`）的注册表。"""
    registry = ToolRegistry()

    @registry.tool(
        "echo",
        "回显。",
        {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    )
    def echo(args):
        return args["text"]

    return registry


def _destructive_pair() -> ToolRegistry:
    """两个**破坏性**工具（`delete_file` / `drop_table`）。

    要两个，是因为「阶段 A 先问到一个、第二个问不出来」才产出 `decided`——
    只有一个破坏性调用时它要么全被批准（不暂停），要么直接暂停（没有 `decided`）。
    """
    registry = ToolRegistry()

    @registry.tool(
        "delete_file",
        "删除一个文件。",
        {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        destructive=True,
    )
    def delete_file(args):
        return f"已删除 {args['path']}"

    @registry.tool(
        "drop_table",
        "删一张表。",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        destructive=True,
    )
    def drop_table(args):
        return f"已删表 {args['name']}"

    return registry


def _loop(store, script, **cfg):
    config = AgentConfig(model="scripted", max_turns=10, checkpoint_store=store, **cfg)
    return ReActLoop(model=ScriptedModel(script), registry=_registry(), config=config)


class _RecordingStore:
    """一个**记账型**存储：把每次 `save` 的轮次记下来。

    为什么要自己写：`MemoryCheckpointStore` 只留**最后一份**，
    「运行**过程中**落过盘」这件事在它身上看不见。
    记账型存储才能把「每次保存发生在第几轮」这条时间线留下来。

    `snapshots` 留的是每次保存的**内容**（各存一份拷贝）：
    只记轮次看不出「存出来的那份形状对不对」——
    而「存出来的形状能恢复」恰恰是落盘这件事的**全部意义**。

    实际存取**委托**给 `MemoryCheckpointStore`：这样「存的是快照、
    拿到的是副本」这些语义和别的测试用的一模一样，
    记账只是多出来的一层旁路，不改变存储本身的语义。
    """

    def __init__(self) -> None:
        self.saves: list[int] = []
        self.snapshots: list[Checkpoint] = []
        # 每次保存发生在**哪个线程**——「默认仍是同步」这条规矩要看得见。
        self.threads: list[str] = []
        self._inner = MemoryCheckpointStore()

    def save(self, cp: Checkpoint) -> None:
        self.saves.append(cp.turns_used)
        self.threads.append(threading.current_thread().name)
        # 拷一份再留：存的是**快照**，事后改原对象改不到这一份。
        self.snapshots.append(Checkpoint.from_dict(cp.to_dict()))
        self._inner.save(cp)

    def load(self, run_id: str) -> Checkpoint | None:
        return self._inner.load(run_id)


class _AlwaysFailGate:
    """一个**永远不通过**的门。

    用来把运行逼进「门重试」那条路：模型交候选答案 -> 门不过 ->
    反馈回灌 -> 下一轮再交。整条路**没有工具调用**，
    所以缓冲区里只有「用户指令 / 候选答案 / 门反馈」三种消息。
    """

    name = "always-fail"

    def check(self, *, answer: str, trajectory: Trajectory, turn: int) -> GateVerdict:
        return GateVerdict(passed=False, findings=("不通过",))


class _CountingLoop(ReActLoop):
    """一个**数着** `_save_checkpoint` 被调了几次的循环。

    为什么自己写个子类，而不是在实例上包一层：
    包一层要往实例属性上塞一个函数（绕过了方法解析，mypy 也会拦），
    子类只覆写一个方法，语义干净。
    """

    def __init__(self, model: Model, registry: ToolRegistry, config: AgentConfig) -> None:
        super().__init__(model=model, registry=registry, config=config)
        self.save_calls = 0

    def _save_checkpoint(
        self,
        *,
        pending_approval: dict[str, Any] | None = None,
        cp: Checkpoint | None = None,
    ) -> Checkpoint:
        self.save_calls += 1
        return super()._save_checkpoint(pending_approval=pending_approval, cp=cp)


class _DuplicateIdModel(Model):
    """一个会吐出**重复 tool_use id** 的模型。

    `ScriptedModel` 造不出这种局面——它的 id 是按「轮次 + 下标」编的，
    同一轮里的两次调用必然不同 id。所以这条测试必须自己写一个模型。
    """

    def __init__(self, calls: list[ToolCall]) -> None:
        self.name = "duplicate-id"
        self._calls = calls
        self.requests: list[ModelRequest] = []

    def render_messages(self, buffer: MessageBuffer) -> list[dict]:
        return buffer.to_anthropic_messages()

    def render_tools(self, registry: ToolRegistry) -> list[dict]:
        return registry.anthropic_specs()

    def complete(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        if len(self.requests) > 1:
            return ModelResponse(text="好了", stop_reason="end_turn")
        return ModelResponse(text="", tool_calls=list(self._calls), stop_reason="tool_use")


# --- 计划里的五条 ---------------------------------------------------------


def test_checkpoint_is_saved_each_turn():
    store = MemoryCheckpointStore()
    script = [
        {"tools": [{"name": "echo", "input": {"text": "hi"}}]},
        {"text": "完成"},
    ]
    _loop(store, script).run("说 hi")
    cp = store.load("run")
    assert cp is not None
    assert cp.user_task == "说 hi"
    assert cp.turns_used >= 1
    assert cp.messages, "检查点里应该有消息"


def test_resume_continues_from_checkpoint():
    """一个跑完的运行可以从它的检查点再跑一遍（缓冲区已重建）。"""
    store = MemoryCheckpointStore()
    script = [{"text": "完成"}]
    model = ScriptedModel(script)
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(model="scripted", max_turns=10, checkpoint_store=store),
    )
    first = loop.run("你好")
    assert first.stop_reason == STOP_COMPLETED

    cp = store.load("run")
    assert cp is not None
    resumed = loop.resume(cp)
    # 恢复一个**已经跑完**的运行：不再驱动模型（省一次调用，也免得模型
    # 重新发起一次破坏性动作），直接返回那份终态结果。
    #
    # **必须是相等，不是「大于等于」**：相等时 `>=` 也成立，
    # 那条断言等于**什么都没钉**——变异用例 M9（把 `STOP_COMPLETED`
    # 从 `_TERMINAL_STOP_REASONS` 里去掉 -> 恢复时又调了一次模型）
    # 就是从这儿溜过去的，而模型**可能重新发起一次破坏性动作**。
    assert resumed.trajectory.turns_used == first.trajectory.turns_used
    assert resumed.stop_reason == STOP_COMPLETED
    # 模型**一次都没被再叫**：`ScriptedModel` 记着收到过几次请求。
    # 轮次相等但模型被多叫了一次（重新交了个答案），
    # 上一条断言是钉不住的——这条才钉得住。
    assert len(model.requests) == 1, (
        f"恢复一个跑完的运行不该再驱动模型，实际调用次数：{len(model.requests)}"
    )


def test_resume_restores_buffer_roles():
    store = MemoryCheckpointStore()
    script = [
        {"tools": [{"name": "echo", "input": {"text": "hi"}}]},
        {"text": "完成"},
    ]
    loop = _loop(store, script)
    loop.run("说 hi")
    cp = store.load("run")
    resumed = loop.resume(cp)
    roles = [m.role for m in resumed.buffer]
    assert roles[0] == "user"


def test_file_store_persists_across_loops(tmp_path):
    store = FileCheckpointStore(tmp_path)
    script = [{"text": "完成"}]
    _loop(store, script, run_id="job-7").run("你好")
    assert (tmp_path / "job-7.json").is_file()
    # **文件在 != 内容对**：内容坏掉时「文件存在」这条照样是绿的。
    # 所以要**读回来**核对内容——「跨进程可恢复」的另一半在这儿。
    cp = store.load("job-7")
    assert cp is not None, "文件在，但读不出检查点——那等于没存"
    assert cp.turns_used == 1
    assert cp.user_task == "你好"


def test_resume_from_a_checkpoint_read_back_off_disk(tmp_path):
    """**跨进程**恢复：暂停 → 落盘 → 读回来 → 续跑，挂起的那次调用真的执行了。

    这是「检查点与恢复」的**全部意义**：进程死了，新进程把那份检查点
    读回来，还能把那次挂起的调用接着做完。

    前面那些测试各自只钉住一半：
      * `test_file_store_persists_across_loops` 钉住「存出来的**内容**对」；
      * `test_resume_continues_from_checkpoint` 钉住「**内存里那份**能续」。
    **没有一个测试把这两半接起来**——它们之间隔着的正是
    「序列化 → 反序列化」这一段，而挂起事项（`pending_approval`）
    恰恰是最容易在往返中丢掉的东西（它不是消息，是运行状态）。

    所以这里用**另一个循环对象**恢复（模拟新进程），并且只从磁盘取检查点。
    """
    store = FileCheckpointStore(tmp_path)
    policy = ScriptedApproval({"delete_file": None})  # 决定不了 -> 暂停等人
    config = AgentConfig(
        model="scripted",
        max_turns=10,
        approval_policy=policy,
        checkpoint_store=store,
    )
    script = [{"tools": [{"name": "delete_file", "input": {"path": "report.txt"}}]}]
    loop = ReActLoop(model=ScriptedModel(script), registry=_destructive_pair(), config=config)

    paused = loop.run("删掉 report.txt")
    assert paused.stop_reason == STOP_PENDING_APPROVAL

    # --- 新进程：新的循环对象，检查点只从磁盘上读 -------------------------
    fresh = ReActLoop(
        model=ScriptedModel([{"text": "删掉了。"}]),
        registry=_destructive_pair(),
        config=AgentConfig(
            model="scripted",
            max_turns=10,
            approval_policy=policy,
            checkpoint_store=store,
        ),
    )
    cp = store.load("run")
    assert cp is not None, "暂停之后磁盘上应该有一份检查点"
    # 挂起事项必须**跟着检查点活过序列化**——它不是消息，是运行状态，
    # 靠缓冲区重建不出来。
    assert cp.pending_approval is not None, "挂起的事项没跟着检查点活下来"

    resumed = fresh.resume(cp, approval=ApprovalDecision.approve())

    assert resumed.stop_reason == STOP_COMPLETED
    # 挂起的那次调用**真的执行了**——这是整个机制存在的理由。
    # 光断言「跑完了」不够：不执行也可能是因为「压根没调那个工具」。
    assert any("已删除 report.txt" in e.text for e in resumed.trajectory.events), (
        "批准后，挂起的那次调用要真的执行"
    )
    # 轮次接着数，不是从头再来。
    assert paused.trajectory.turns_used == 1
    assert resumed.trajectory.turns_used == 2


def test_checkpoint_write_failure_does_not_break_the_loop():
    """检查点是辅助设施——写失败不该拖垮主链路。"""

    class BrokenStore:
        def save(self, cp):
            raise OSError("磁盘满了")

        def load(self, run_id):
            return None

    script = [{"text": "完成"}]
    result = _loop(BrokenStore(), script).run("你好")
    assert result.stop_reason == STOP_COMPLETED
    warnings = [e.text for e in result.trajectory.events if e.kind == "warning"]
    assert any("磁盘满了" in w for w in warnings)


# --- 补的四条：每条都对着一个「拿掉就红」的坑 ---------------------------


def test_the_result_carries_a_final_checkpoint():
    """运行结束时**留一份终态检查点**，并挂在结果上。

    守的是「终态保存」这整个机制：拿掉 `run()` 里那段
    （`if result.checkpoint is None: result.checkpoint = self._save_checkpoint()`），
    `result.checkpoint` 就是 `None` -> 这条红。

    为什么要有终态：调用方拿到结果时**进程可能马上就没了**
    （一次性 CLI、serverless 里的 handler）。没有终态检查点，
    「跑完了」这件事只活在内存里，事后谁也拿不到。
    """
    store = MemoryCheckpointStore()
    script = [
        {"tools": [{"name": "echo", "input": {"text": "hi"}}]},
        {"text": "完成"},
    ]
    result = _loop(store, script).run("说 hi")

    assert result.stop_reason == STOP_COMPLETED
    assert result.checkpoint is not None, "跑完就该挂上一份终态检查点"
    assert result.checkpoint.user_task == "说 hi", "终态检查点要记得这次的任务"
    assert result.checkpoint.turns_used >= 1
    # 终态那份也要**落过盘**——挂在结果上还不够，存储里也得有一份。
    saved = store.load("run")
    assert saved is not None
    assert saved.turns_used == result.checkpoint.turns_used


def test_the_pause_checkpoint_is_not_overwritten_by_the_final_save():
    """**坑一**：终态保存不能覆盖暂停时存的那一份。

    `_pause()` 存的是一份**带 `pending_approval`** 的检查点，
    里面还带着这一轮**已经拿到**的决定（`decided`）——
    人批过的批准是**不可再推导**的（策略问不出「这个人批过了」）。
    终态保存若无条件执行，就会写一份 `pending_approval=None` 的新检查点，
    把挂起事项和 `decided` **一起冲掉**：
    批准丢了 -> 恢复时重新问策略 -> 策略说「不知道」-> 再暂停 -> 无限乒乓。

    守法：把 `if result.checkpoint is None:` 那道保护拿掉，这条就红。

    **顺带钉住坑二**：每轮落盘点在阶段 B（工具执行）之后，
    而暂停发生在阶段 A（审批）——暂停那条路**根本走不到**每轮落盘点。
    所以暂停这一轮只该落**一份**盘（`_pause()` 自己存的那份）。
    """
    store = _RecordingStore()

    class MixedPolicy:
        """`delete_file` 批掉，`drop_table` 决定不了（逼出暂停）。"""

        def decide(self, request):
            if request.tool_name == "delete_file":
                return ApprovalDecision.approve("自动批准删除")
            return None

    loop = ReActLoop(
        model=ScriptedModel(
            [
                {
                    "thinking": "两个破坏性动作",
                    "tools": [
                        {"name": "delete_file", "input": {"path": "/tmp/x"}},
                        {"name": "drop_table", "input": {"name": "t1"}},
                    ],
                },
                {"text": "都干完了"},
            ]
        ),
        registry=_destructive_pair(),
        config=AgentConfig(
            model="scripted",
            max_turns=5,
            approval_policy=MixedPolicy(),
            checkpoint_store=store,
        ),
    )

    paused = loop.run("任务")
    assert paused.stop_reason == STOP_PENDING_APPROVAL

    # **坑二**：暂停发生在阶段 A，走不到阶段 B 之后的每轮落盘点。
    assert len(store.saves) == 1, (
        f"暂停这条路只该落一份盘（`_pause()` 那份），实际：{store.saves}"
    )

    # 结果上挂的那一份：带着挂起事项。
    assert paused.checkpoint is not None
    assert paused.checkpoint.pending_approval is not None, "暂停的那份要带挂起事项"

    # **存储里**的那一份也一样：终态保存不能把它冲掉。
    saved = store.load("run")
    assert saved is not None, "暂停时存过的那份还在"
    assert saved.pending_approval is not None, (
        "存储里那份被终态保存冲掉了——挂起事项丢了"
    )
    assert saved.pending_approval["tool_name"] == "drop_table"
    decided = saved.pending_approval.get("decided")
    assert decided, "这一轮已经拿到的决定（人批过的批准）不能被冲掉"
    decided_item = next(iter(decided.values()))
    assert decided_item["approved"] is True


def test_the_checkpoint_is_written_during_the_run_not_only_at_the_end():
    """**每轮末落盘**：运行**过程中**就该有快照，而不是只在结束时补一份。

    守的是 `_drive()` 里阶段 B 之后那三行。拿掉它，
    运行**中途**被杀掉（进程崩了、机器断了）就什么也留不下——
    「每轮末落盘」的全部意义就在这里。

    守法：用记账型存储看**保存的时间线**——
    一次两轮的运行（第 1 轮发工具调用，第 2 轮交答案），
    必须有一次保存发生在 `turns_used == 1`（每轮落盘点），
    而不只是最后那次（`turns_used == 2`）。
    """
    store = _RecordingStore()
    script = [
        {"tools": [{"name": "echo", "input": {"text": "hi"}}]},
        {"text": "完成"},
    ]
    _loop(store, script).run("说 hi")

    assert store.saves, "配了存储就该落盘"
    assert 1 in store.saves, (
        f"第 1 轮结束时就该落一份（每轮末落盘），实际保存记录：{store.saves}"
    )
    # 而且**不止一次**：最后一次是运行结束时的终态保存。
    assert len(store.saves) >= 2, f"保存记录：{store.saves}"
    assert store.saves[-1] == 2, f"最后一次保存应该是终态（第 2 轮之后）：{store.saves}"


def test_the_invalid_tool_use_path_also_leaves_a_checkpoint():
    """**坑四**：`invalid_tool_use` 那条中止路径也要留下现场。

    那一轮**不进缓冲区**（`add_assistant` 被跳过），所以检查点里的缓冲区
    形状仍然是合法的——但这一轮的信息（错误、停止原因）值得留下来：
    事后要能看出「这次运行是怎么死的」。

    这一轮**走不到**每轮落盘点（它在阶段 B 之前就返回了），
    所以留下现场的是**终态保存**（在 `run()` 里）。
    """
    store = MemoryCheckpointStore()
    model = _DuplicateIdModel(
        [
            ToolCall(id="X", name="echo", input={"text": "一"}),
            ToolCall(id="X", name="echo", input={"text": "二"}),
        ]
    )
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(model="duplicate-id", max_turns=5, checkpoint_store=store),
    )

    result = loop.run("说两遍")
    assert result.stop_reason == STOP_INVALID_TOOL_USE

    cp = store.load("run")
    assert cp is not None, "这条中止路径也要留下现场"
    assert cp.turns_used >= 1
    assert cp.trajectory["stop_reason"] == STOP_INVALID_TOOL_USE, (
        f"检查点里要记得是怎么死的：{cp.trajectory.get('stop_reason')!r}"
    )


def test_the_gate_retry_turns_also_leave_a_checkpoint():
    """**门重试轮也落盘**：门不过、回灌反馈、准备下一轮时，也得留一份快照。

    为什么这是**洞**不是细节：进程在门重试期间被杀 -> 存储里最新的一份
    还是**更早**的工具轮快照 -> 模型前几次交的候选答案、几次门反馈、
    **`gate_attempts` 计数**全都不在快照里 -> 恢复后门从头再问一遍，
    **门重试预算被清零**。仓库自己的口径是「轮次/token/尝试次数就是熔断器」，
    而这条正是**唯一被清零**的那个熔断器。

    守法：拿掉 `_drive()` 门失败分支里那三行（门重试轮的落盘），
    存储里就只剩终态那一份 -> 第一条断言就红。

    **形状必须是合法的**：落盘点在 `add_user(反馈)` **之后**，
    所以缓冲区末尾是一条 user 消息（门反馈），没有悬空的 tool_use——
    这样的快照才**恢复得了**（下面最后一段就是在验这件事）。
    """
    store = _RecordingStore()
    model = ScriptedModel(
        [
            {"text": "候选一"},
            {"text": "候选二"},
            {"text": "候选三"},
            {"text": "候选四"},
        ]
    )
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(
            model="scripted",
            max_turns=10,
            gates=(_AlwaysFailGate(),),
            checkpoint_store=store,
        ),
    )

    result = loop.run("交个答案")
    # 门重试预算（`gate_max_retries` 默认 3）耗尽 -> 停下。
    assert result.stop_reason == STOP_GATE_FAILED

    # **每一次门重试都落了一份**（第 1、2、3 轮），
    # 最后一份是运行结束时的终态保存（第 4 轮）。
    assert store.saves == [1, 2, 3, 4], (
        f"门重试的每一轮都要落一份（1、2、3），终态那一份是 4；实际：{store.saves}"
    )

    # 存储里最新那一份：末尾是**门反馈**（一条 user 消息）。
    latest = store.load("run")
    assert latest is not None
    assert latest.messages[-1]["role"] == "user", (
        f"最新的快照末尾应该是门反馈（user 消息），实际：{latest.messages[-1]!r}"
    )
    assert "不通过" in latest.messages[-1]["content"]

    # **门重试轮那几份**也要单独断言：进程在门重试期间被杀时，
    # 被读到的就是它们（`store.load` 读到的是终态那一份），
    # 只断言终态那一份等于**什么都没验**。
    for cp in store.snapshots[:3]:
        assert cp.messages[-1]["role"] == "user", (
            f"门重试轮的快照末尾应该是门反馈（user 消息），实际：{cp.messages[-1]!r}"
        )
        assert "不通过" in cp.messages[-1]["content"]

    # 门重试期间落的那些份：末尾同样是门反馈，`gate_attempts` 是**累积**的
    # ——被清零 = 门重试预算被清零（唯一被清零的熔断器）。
    assert [cp.gate_attempts for cp in store.snapshots[:3]] == [1, 2, 3], (
        f"门重试轮的快照要带着累积的尝试次数，实际："
        f"{[cp.gate_attempts for cp in store.snapshots]}"
    )
    assert latest.gate_attempts == 4

    # **形状合法**：每一份存下来的快照都要能被恢复
    # （`wire_shape_problems` 返回空列表 = 没有违反 Anthropic 的形状规则）。
    for cp in store.snapshots:
        problems = wire_shape_problems(MessageBuffer.from_dict(cp.messages))
        assert problems == [], f"落下来的快照形状不合法（恢复不了）：{problems}"

    # **这份快照能恢复**：拿门重试中间那一份（第 3 轮）恢复，
    # 不该被判成「检查点不可用」。
    retry_cp = store.snapshots[2]
    resumed = loop.resume(retry_cp)
    assert resumed.stop_reason != STOP_CHECKPOINT_INVALID, (
        f"门重试轮落下的快照必须能恢复，实际停在了：{resumed.stop_reason}"
    )
    # 而且**预算还在**：恢复后计数从 3 加到 4，门立刻判定预算耗尽。
    # 如果 `gate_attempts` 被清零，恢复后会从头再问门（预算被清零了），
    # 那就轮不到 `gate_failed` 了。
    assert resumed.stop_reason == STOP_GATE_FAILED
    assert resumed.checkpoint is not None
    assert resumed.checkpoint.gate_attempts == 4


def test_the_per_turn_save_only_happens_when_a_store_is_configured():
    """**每轮落盘只有配了存储才做**——这条规则要有测试在守。

    为什么值得守：每轮序列化一遍缓冲区是 O(n) 的开销。
    没有存储时那份快照**没人拿得到**（`_persist` 直接返回），
    白花这份开销不划算。但「不白花」不能只写在注释里——
    注释是**说明**，不是**防线**；仓库的规矩是「防线在，就要有测试在守」。

    **规则只住一份**（`_save_turn_snapshot()` 里那个守卫），落盘点却有**两处**
    （工具轮、门重试轮）。所以这条测试必须**两条路都看**：
    少看一条，就等于给另一处开了一个**没有测试守**的口子
    （实测：拿掉门重试轮那处的守卫，全绿）。

    怎么观察：数 `_save_checkpoint` 被调了几次。
      * **不配存储**：两条路都只该有运行结束时那一次
        （**每轮落盘点一次都不该落**）；
      * **配了存储**：两条路都该看得见每轮那一次。

    **守的是「省下的是整个快照，不只是写盘」**：守卫在 `_save_checkpoint()`
    **之前**。挪到它后面的话，没有存储时照样会序列化一遍缓冲区
    （省下的只是写盘，那份 O(n) 开销还在）。

    守法：
      * 拿掉 `_save_turn_snapshot()` 里的守卫 -> 不配存储那两半红；
      * 拿掉某个落盘点对 helper 的调用 -> 配了存储那半红
        （工具轮那条另有 `test_the_checkpoint_is_written_during_the_run_not_only_at_the_end`
        守，门重试轮那条另有 `test_the_gate_retry_turns_also_leave_a_checkpoint` 守）。
    """
    # 工具轮那条路：第 1 轮发工具调用，第 2 轮交答案。
    tool_script = [
        {"tools": [{"name": "echo", "input": {"text": "hi"}}]},
        {"text": "完成"},
    ]
    # 门重试那条路：连续四轮交候选答案，门永远不过（预算在第 4 轮耗尽）。
    gate_script = [{"text": f"候选{i}"} for i in range(1, 5)]

    # --- 不配存储：每轮落盘点一次都不该落 ---------------------------
    # 两条路都只剩运行结束时那一次（终态快照）。
    tool_without = _count_saves(None, tool_script)
    gate_without = _count_saves(
        None, gate_script, gates=(_AlwaysFailGate(),), expected_stop=STOP_GATE_FAILED
    )
    assert tool_without == 1, (
        f"没配存储时工具轮不该落盘（只有终态那一次），实际次数：{tool_without}"
    )
    assert gate_without == 1, (
        f"没配存储时门重试轮不该落盘（只有终态那一次），实际次数：{gate_without}"
    )

    # --- 配了存储：每轮落盘点都落 -----------------------------------
    # 工具轮：每轮那一次 + 终态那一次。
    tool_with = _count_saves(_RecordingStore(), tool_script)
    # 门重试轮：三轮重试各一次 + 终态那一次
    #（**得配一个永远不通过的门**，否则第 1 轮就通过了，只剩终态那一次）。
    gate_with = _count_saves(
        _RecordingStore(), gate_script, gates=(_AlwaysFailGate(),), expected_stop=STOP_GATE_FAILED
    )
    assert tool_with >= 2, f"配了存储就该有「每轮那一次 + 终态那一次」，实际：{tool_with}"
    assert gate_with >= 4, f"门重试轮也该每轮落一份，实际次数：{gate_with}"
    assert tool_with > tool_without, (
        f"配了存储必须比没配存储多落盘：{tool_with} vs {tool_without}"
    )


def _count_saves(
    store: CheckpointStore | None,
    script: list[dict[str, Any]],
    gates: Sequence[Gate] = (),
    expected_stop: str = STOP_COMPLETED,
) -> int:
    """跑一次运行，数一数 `_save_checkpoint` 被调了几次。

    为什么要自己数而不是看存储里存了几份：存储只留**最后一份**，
    「运行**过程中**落过盘」这件事在它身上看不见。

    **数的是 `_save_checkpoint` 而不是「存了几份」**：守卫要省下的是
    **整个快照**（造它要序列化一遍缓冲区），不是只省下写盘那一步。
    数调用次数才看得见这一层差别。

    **顺带断言停止原因**：数出来的次数只有在「运行确实按预期走完了」时
    才有意义——运行要是中途停了（比如第一轮就报错），次数照样可能对得上，
    但那测的就不是「每轮落盘」了。所以这里顺手把「这次运行是怎么结束的」
    也钉住（门那条路是 `STOP_GATE_FAILED`，工具那条路是 `STOP_COMPLETED`）。

    **这条断言守的是「门没过 ≠ 完成」**：它看起来「跟数次数没关系」，
    但下一个人若嫌它多余把它删掉，门失败就会报成 `completed`——
    而 `AgentResult.ok` 只认 `completed` / `finish`，于是
    **没通过验证门的答案会被当成已交付**。所以它不是装饰，别删。
    """
    loop = _CountingLoop(
        model=ScriptedModel(script),
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=10, checkpoint_store=store, gates=gates
        ),
    )
    result = loop.run("说 hi")
    assert result.stop_reason == expected_stop, (
        f"这次运行的停止原因该是 {expected_stop}，实际：{result.stop_reason}"
    )
    return loop.save_calls


# ---------------------------------------------------------------------------
# 后台写入
# ---------------------------------------------------------------------------


class _BlockingStore:
    """写盘会一直卡着——模拟「网络后端连不上又不返回」。"""

    def __init__(self) -> None:
        self.released = threading.Event()
        self.entered = threading.Event()

    def save(self, cp: Checkpoint) -> None:
        self.entered.set()
        self.released.wait(10.0)

    def load(self, run_id: str) -> Checkpoint | None:
        return None


class _TimingModel(ScriptedModel):
    """记下**第一次被调用**的时刻。"""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        super().__init__(script)
        self.first_call_at: float | None = None

    def complete(self, request: ModelRequest) -> ModelResponse:
        if self.first_call_at is None:
            self.first_call_at = time.monotonic()
        return super().complete(request)


def test_the_store_is_called_on_the_calling_thread_by_default():
    """**默认仍是同步**：循环**不自动包装**存储。

    自动包装会改掉既有语义（同步写才能数清落了几次盘），
    而且库用户自己选 store，也就自己承担那个风险——
    包装是**入口**的选择，不是循环的强制。
    """
    store = _RecordingStore()
    _loop(store, [{"text": "好了"}]).run("说 hi")

    assert store.saves, "应该落过盘"
    assert store.threads == [threading.current_thread().name] * len(store.threads), (
        "默认的写入应该还在调用方线程里"
    )


def test_a_blocked_store_does_not_stall_the_loop_itself():
    """存储卡住时，**循环本身照样往前跑**。

    收尾时仍会等写盘（上限 `checkpoint_flush_timeout` 秒）——
    「检查点已存到」这句话必须是真的。但那是在**跑完之后**，
    不是在跑的过程中把整个运行卡住。
    """
    store = _BlockingStore()
    writer = BackgroundCheckpointWriter(store, flush_timeout=0.2)
    model = _TimingModel([{"text": "好了"}])
    loop = ReActLoop(
        model=model,
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=10, checkpoint_store=writer
        ),
    )

    started = time.monotonic()
    result = loop.run("说 hi")
    elapsed_to_first_call = (model.first_call_at or time.monotonic()) - started

    assert result.stop_reason == STOP_COMPLETED
    assert elapsed_to_first_call < 0.5, (
        f"模型在 {elapsed_to_first_call:.2f} 秒后才被调用——循环被存储拖住了"
    )
    warnings = [e.text for e in result.trajectory.events if e.kind == "warning"]
    assert any("没能确认落盘" in w for w in warnings), warnings

    store.released.set()
    writer.close()


def test_the_checkpoint_is_on_disk_when_the_run_pauses(tmp_path):
    """暂停返回时文件真的在——命令行会印「检查点已存到 …」。"""
    store = FileCheckpointStore(tmp_path)
    writer = BackgroundCheckpointWriter(store)

    class _Nobody:
        def decide(self, request):
            return None

    loop = ReActLoop(
        model=ScriptedModel(
            [
                {
                    "thinking": "要删文件",
                    "tools": [
                        {"name": "delete_file", "input": {"path": "/tmp/x"}},
                    ],
                },
                {"text": "都干完了"},
            ]
        ),
        registry=_destructive_pair(),
        config=AgentConfig(
            model="scripted",
            max_turns=5,
            approval_policy=_Nobody(),
            checkpoint_store=writer,
        ),
    )

    paused = loop.run("任务")
    assert paused.stop_reason == STOP_PENDING_APPROVAL
    assert (tmp_path / "run.json").is_file(), "暂停返回时检查点应该已经落盘"
    writer.close()


def test_the_checkpoint_is_on_disk_when_the_run_ends(tmp_path):
    """运行结束时也一样：文件在。"""
    store = FileCheckpointStore(tmp_path)
    writer = BackgroundCheckpointWriter(store)

    loop = ReActLoop(
        model=ScriptedModel([{"text": "好了"}]),
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=10, checkpoint_store=writer
        ),
    )
    result = loop.run("说 hi")

    assert result.stop_reason == STOP_COMPLETED
    assert (tmp_path / "run.json").is_file()
    writer.close()


def test_a_failing_background_write_is_recorded_as_a_warning():
    """后台写失败**不冒泡**，但要变成一条 warning。"""

    class _Failing:
        def save(self, cp: Checkpoint) -> None:
            raise OSError("磁盘满了")

        def load(self, run_id: str) -> Checkpoint | None:
            return None

    writer = BackgroundCheckpointWriter(_Failing(), flush_timeout=2.0)
    loop = ReActLoop(
        model=ScriptedModel([{"text": "好了"}]),
        registry=_registry(),
        config=AgentConfig(
            model="scripted", max_turns=10, checkpoint_store=writer
        ),
    )
    result = loop.run("说 hi")

    assert result.stop_reason == STOP_COMPLETED, "写盘失败不该拖垮主链路"
    warnings = [e.text for e in result.trajectory.events if e.kind == "warning"]
    assert any("检查点写入失败" in w for w in warnings), warnings
    writer.close()
