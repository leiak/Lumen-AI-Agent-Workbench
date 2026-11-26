"""轨迹的反序列化。

恢复后的轨迹必须是**完整的一次运行**，而不是两段拼接——
所以事件列表、停止原因、轮次、token 都要还原。
"""

import re

import pytest

from agent_workbench.trajectory import Trajectory, TrajectoryEvent


def test_trajectory_roundtrip():
    traj = Trajectory()
    traj.record(1, "thought", text="想")
    traj.record(1, "action", tool="calc", payload={"x": 1})
    traj.record(1, "observation", tool="calc", text="42", ok=True)
    traj.record(1, "stop", text="completed_no_tool_calls")
    traj.stop_reason = "completed_no_tool_calls"
    traj.turns_used = 1
    traj.total_tokens = 640
    traj.final_answer = "答案是 42"

    restored = Trajectory.from_dict(traj.to_dict())
    assert restored.stop_reason == "completed_no_tool_calls"
    assert restored.turns_used == 1
    assert restored.total_tokens == 640
    assert restored.final_answer == "答案是 42"
    assert len(restored.events) == 4
    assert restored.events[1].tool == "calc"
    assert restored.events[1].payload == {"x": 1}


def test_trajectory_event_roundtrip():
    event = TrajectoryEvent(turn=2, kind="observation", text="x", tool="t", ok=False, payload={"k": 1})
    restored = TrajectoryEvent.from_dict(event.to_dict())
    assert restored == event


def test_trajectory_event_to_dict_is_a_snapshot():
    """序列化结果是**快照**：改它不能回写原事件。"""
    event = TrajectoryEvent(turn=1, kind="action", payload={"x": 1})
    data = event.to_dict()
    data["payload"]["x"] = 999
    assert event.payload == {"x": 1}


def test_trajectory_event_rejects_non_boolean_ok():
    """字符串 "false" 不是 False。

    bool("false") 是 True——一条**失败**观测会在恢复后显示成成功，
    轨迹就开始撒谎了。坏数据要立刻炸，不要静默降级。
    """
    with pytest.raises(ValueError):
        TrajectoryEvent.from_dict({"turn": 1, "kind": "observation", "ok": "false"})


def test_warning_event_is_rendered_as_warn():
    """warning 事件走**专属**分支，不是落到兜底分支里。"""
    traj = Trajectory()
    traj.record(1, "warning", text="检查点写入失败：磁盘满")
    rendered = traj.render()
    assert "WARN" in rendered
    assert "检查点写入失败：磁盘满" in rendered
    assert re.search(r"\] WARN +检查点写入失败", rendered)
    assert "WARN  WARNING" not in rendered


def test_unknown_kind_falls_back_to_generic_warn():
    """未知事件类型走兜底分支——这正是 warning 必须有专属分支的理由。"""
    traj = Trajectory()
    traj.record(1, "mystery", text="??")
    rendered = traj.render()
    assert "WARN  MYSTERY  ??" in rendered
