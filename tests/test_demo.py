"""三个新演示：审批闸门、验证门、检查点与恢复。

演示是离线的（脚本化模型），不需要 API key、不需要联网。

**断言要断言「理由」**：只断言 `stop_reason == STOP_COMPLETED` 是钉不住什么的——
它没被拒绝也可能是因为「压根没调那个工具」。所以每条断言都成对出现：
一条钉住「事情发生过」（模型调了 / 交上来了 / 停下来等了），
另一条钉住「结果如何」（没执行 / 被改到通过 / 续跑完了）。
少了前半条，后半条就变成恒真的摆设。

**规则只住一份**：演示负责「把行为摆出来看」，行为本身住在
`approval.py` / `gates.py` / `checkpoint.py` 里。所以这里断言的是
**公开可观察的事实**（轨迹里的观测、停止原因、检查点），
不复制那些模块内部的判定规则。
"""

from agent_workbench import demo
from agent_workbench.loop import STOP_COMPLETED, STOP_PENDING_APPROVAL


def _events(result) -> list:
    """一次运行的全部轨迹事件。"""
    return list(result.trajectory.events)


def _observations(result, *, tool: str | None = None) -> list:
    """观测事件（可选按工具名过滤）。"""
    return [
        e
        for e in result.trajectory.events
        if e.kind == "observation" and (tool is None or e.tool == tool)
    ]


def _actions(result) -> list:
    """动作事件——「模型调了什么」。"""
    return [e for e in result.trajectory.events if e.kind == "action"]


# ---------------------------------------------------------------------------
# 审批闸门
# ---------------------------------------------------------------------------


def test_demo_approval_denies_the_destructive_tool_and_the_model_changes_course():
    """破坏性工具被拒 -> 拒绝回灌给模型 -> 模型改用不破坏的方式 -> 正常完成。"""
    result = demo.demo_approval()

    # 被拒不是终止：模型看到失败之后改路，最后正常完成。
    assert result.stop_reason == STOP_COMPLETED

    events = _events(result)

    # 前提：模型**确实**调了那个破坏性工具。
    # 没有这一条，下面「没被执行」就钉不住任何东西——
    # 压根没调过的工具自然也不会被执行，测试照样绿。
    assert any(e.tool == "delete_file" for e in _actions(result)), (
        "模型应该先调过 delete_file，否则下面的断言是空的"
    )

    # 破坏性工具**一次都没真执行**：它成功时的输出是「已删除 report.txt」，
    # 轨迹里没有这一条。
    assert not any("已删除" in e.text for e in events), (
        "被拒的工具不该真被执行"
    )

    # 但**拒绝这件事本身**被回灌给了模型——这是「拒绝不是终止」的关键。
    denied = [e for e in events if e.kind == "observation" and 'status="denied"' in e.text]
    assert len(denied) == 1, "应当恰好有一次拒绝"
    assert denied[0].ok is False, "拒绝是一条**失败**观察"
    assert "删除需要先备份" in denied[0].text, "模型得看得到拒绝的理由"

    # 模型改路：换了不破坏的工具，而且它真的跑成功了。
    # （没有这一条的话，「被拒 -> 终止」和「被拒 -> 改路」会长得一模一样。）
    assert any(e.tool == "list_files" for e in _observations(result)), (
        "模型应该改用不破坏的 list_files"
    )
    assert any(
        e.tool == "list_files" and e.ok for e in _observations(result)
    ), "改用的那条路应该真的跑成功了"


# ---------------------------------------------------------------------------
# 验证门
# ---------------------------------------------------------------------------


def test_demo_gate_rejects_the_first_candidate_and_accepts_the_second():
    """第一版答案缺单位 -> 门打回并回灌反馈 -> 第二版带单位 -> 通过。"""
    result = demo.demo_gate()

    assert result.stop_reason == STOP_COMPLETED

    events = _events(result)

    # 前提：第一版答案**真的交上来过**。
    # 否则「打回」这件事无从谈起——没交过的东西不会被门打回。
    thoughts = [e.text for e in events if e.kind == "thought"]
    assert any("100 美元等于 725。" in t for t in thoughts), (
        "第一版答案应该真的交上来过"
    )

    # 门恰好打回一次，而且那条反馈是**失败**的。
    gate_events = _observations(result, tool="<verification>")
    assert len(gate_events) == 1, "门应当恰好打回一次"
    assert gate_events[0].ok is False, "打回是一条**失败**观察"
    assert 'status="failed"' in gate_events[0].text, "反馈要写明没过"
    # 反馈里要点名是**哪个门**在抱怨：模型面对一段合并后的文字，
    # 不知道是谁在抱怨就无从下手（见 gates.py 的 `_attribute`）。
    assert "currency" in gate_events[0].text, "反馈里要点名是哪个门"

    # 门打回的次数（权威口径在检查点的计数器上，不是数出来的）。
    assert result.checkpoint is not None
    assert result.checkpoint.gate_attempts == 1, "门应当只打回过一次"

    # 最终被接受的是**第二版**答案（含单位的那版），不是被打回的第一版。
    assert "人民币" in result.answer
    assert "100 美元等于 725。" not in result.answer, (
        "被打回的第一版不该成为最终答案"
    )


# ---------------------------------------------------------------------------
# 检查点与恢复
# ---------------------------------------------------------------------------


def test_demo_resume_pauses_then_continues_after_approval():
    """破坏性工具要审批 -> 暂停并存检查点 -> 批准 -> 从断点续跑并真的执行。"""
    paused, resumed = demo.demo_resume()

    # --- 暂停那一次 ---------------------------------------------------
    assert paused.stop_reason == STOP_PENDING_APPROVAL
    assert paused.pending_approval is not None
    assert paused.pending_approval.tool_name == "delete_file"
    assert paused.checkpoint is not None, "暂停必须留下检查点，否则无从续跑"

    # 暂停这件事在轨迹里留了痕：停在哪、等谁。
    stops = [e.text for e in _events(paused) if e.kind == "stop"]
    assert any("pending_approval" in t for t in stops), (
        "轨迹里要写明为什么停下来"
    )

    # **注意**：这里**不能**断言 `paused.checkpoint.pending_approval` 还在——
    # `resume()` 会把调用方手里那份检查点**就地推进**（挂起事项被清掉，
    # 这正是「同一份检查点重复 resume 不会重复跑工具」那条不变式）。
    # 演示把「暂停 -> 恢复」整段做完了，测试就只能查
    # `pending_approval` 这个请求本身。

    # 暂停时**一个工具都还没执行**：破坏性工具成功时的输出
    # （「已删除 report.txt」）不该出现在暂停那次的轨迹里。
    assert not any("已删除" in e.text for e in _events(paused)), (
        "暂停时破坏性工具不该已经执行"
    )

    # --- 恢复那一次 ---------------------------------------------------
    assert resumed.stop_reason == STOP_COMPLETED

    # 批准之后，那次挂起的调用**真的执行了**——
    # 光断言「完成了」不够：没执行也可能是「压根没调那个工具」。
    assert any("已删除 report.txt" in e.text for e in _events(resumed)), (
        "批准后挂起的那次调用要真的执行"
    )

    # 轮次**接着数**，不是从头再来：恢复是一次运行的续，不是新的一次运行。
    assert paused.trajectory.turns_used == 1
    assert resumed.trajectory.turns_used == 2, "恢复后轮次要接着数，不能重置"
