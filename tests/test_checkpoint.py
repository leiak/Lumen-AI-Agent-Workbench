"""检查点的存取。

两条关键约定：
  * `load` 找不到 -> 返回 None（正常）；找到了但坏了 -> 抛异常（不静默）。
  * 序列化必须保真，尤其是 Anthropic 的 raw_blocks（thinking 块带签名）。
"""

import json
from pathlib import Path

import pytest

from agent_workbench.checkpoint import (
    SCHEMA_VERSION,
    Checkpoint,
    CheckpointError,
    CheckpointStore,
    FileCheckpointStore,
    MemoryCheckpointStore,
    new_checkpoint,
)
from agent_workbench.messages import MessageBuffer


def _cp(run_id="run-1"):
    buffer = MessageBuffer()
    buffer.add_user("任务")
    return Checkpoint(
        run_id=run_id,
        user_task="任务",
        messages=buffer.to_dict(),
        trajectory={"stop_reason": None, "events": [], "turns_used": 1, "total_tokens": 100},
        turns_used=1,
        total_tokens=100,
        pending_approval={"call_id": "c1", "tool_name": "delete_file", "args": {}, "turn": 1, "reason": ""},
        gate_attempts=2,
    )


def test_checkpoint_roundtrip():
    cp = _cp()
    restored = Checkpoint.from_dict(cp.to_dict())
    assert restored.run_id == "run-1"
    assert restored.user_task == "任务"
    assert restored.turns_used == 1
    assert restored.total_tokens == 100
    assert restored.gate_attempts == 2
    assert restored.pending_approval["tool_name"] == "delete_file"
    assert restored.messages[0]["role"] == "user"


def test_memory_store_save_and_load():
    store = MemoryCheckpointStore()
    store.save(_cp("run-a"))
    loaded = store.load("run-a")
    assert loaded is not None and loaded.run_id == "run-a"
    assert store.load("missing") is None


def test_file_store_persists_to_disk(tmp_path):
    store = FileCheckpointStore(tmp_path)
    store.save(_cp("run-b"))
    path = tmp_path / "run-b.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["run_id"] == "run-b"

    # 换一个 store 实例，模拟进程重启
    reloaded = FileCheckpointStore(tmp_path).load("run-b")
    assert reloaded is not None and reloaded.user_task == "任务"


def test_file_store_load_missing_returns_none(tmp_path):
    assert FileCheckpointStore(tmp_path).load("nope") is None


def test_file_store_load_corrupt_raises(tmp_path):
    """找到了但坏了 -> 抛异常。静默返回 None 会让两种失败长得一模一样。"""
    (tmp_path / "broken.json").write_text("{ 这不是 json", encoding="utf-8")
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("broken")


def test_checkpoint_keeps_raw_blocks(tmp_path):
    """thinking 块的签名必须原样存下来，否则恢复后回放会被拒绝。"""
    buffer = MessageBuffer()
    buffer.add_assistant(content="", thinking="想", raw_blocks=[{"type": "thinking", "signature": "sig"}])
    cp = Checkpoint(run_id="r", user_task="t", messages=buffer.to_dict())
    restored = Checkpoint.from_dict(cp.to_dict())
    assert restored.messages[0]["raw_blocks"] == [{"type": "thinking", "signature": "sig"}]


def test_file_store_load_corrupt_messages_raises(tmp_path):
    """消息结构坏了 -> **读盘时**就抛 CheckpointError。

    不做这层校验的话，它会潜伏到 resume() 里，
    变成一个裸 KeyError，报错指向 Message.from_dict，
    离真正的原因十万八千里。
    """
    (tmp_path / "bad.json").write_text(
        json.dumps({"run_id": "bad", "messages": [{"no_role": 1}]}),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("bad")


# ---------------------------------------------------------------------------
# 补充：spec 只覆盖了 KeyError 那一路坏数据。下面把另外几条路径也钉住。
# ---------------------------------------------------------------------------


def test_file_store_load_non_bool_is_error_raises(tmp_path):
    """非布尔的 is_error -> ValueError -> 读盘时就变成 CheckpointError。

    字符串 "false" 被 bool() 静默当成 True，一条失败观察会在恢复后显示成成功。
    """
    (tmp_path / "v.json").write_text(
        json.dumps(
            {
                "run_id": "v",
                "messages": [
                    {
                        "role": "tool",
                        "tool_results": [
                            {"tool_use_id": "t1", "name": "x", "content": "boom", "is_error": "false"}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("v")


def test_file_store_load_corrupt_trajectory_raises(tmp_path):
    """轨迹事件里的 turn 是 null -> TypeError -> 读盘时就变成 CheckpointError。"""
    (tmp_path / "t.json").write_text(
        json.dumps(
            {
                "run_id": "t",
                "messages": [],
                "trajectory": {"events": [{"turn": None, "kind": "thought"}]},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("t")


def test_file_store_load_non_dict_raises(tmp_path):
    """JSON 合法但不是对象 -> 格式不认识，也得抛异常，不能当成 None。"""
    (tmp_path / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("list")


def test_file_store_save_leaves_no_temp_file(tmp_path):
    """原子替换：临时文件用完即弃，不能留在目录里。"""
    store = FileCheckpointStore(tmp_path)
    store.save(_cp("run-t"))
    assert list(tmp_path.glob("*.tmp")) == []
    assert (tmp_path / "run-t.json").is_file()


def test_file_store_second_save_overwrites(tmp_path):
    """同一个 run_id 存两次 -> 覆盖，不是追加，也不留旧文件。"""
    store = FileCheckpointStore(tmp_path)
    store.save(_cp("run-c"))
    second = _cp("run-c")
    second.user_task = "第二版"
    store.save(second)
    loaded = store.load("run-c")
    assert loaded is not None and loaded.user_task == "第二版"
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_to_dict_is_a_snapshot(tmp_path):
    """检查点是某个时间点的快照：改序列化结果不该动到原检查点。"""
    cp = _cp()
    data = cp.to_dict()
    data["messages"][0]["content"] = "改过了"
    assert cp.messages[0]["content"] == "任务"


def test_new_checkpoint_has_timestamp():
    cp = new_checkpoint("run-n")
    assert cp.run_id == "run-n"
    assert cp.created_at
    assert cp.messages == [] and cp.turns_used == 0


# ---------------------------------------------------------------------------
# 补充二：坏文件、坏计数、坏版本、坏路径——都必须在**边界上**炸出来。
# ---------------------------------------------------------------------------


def test_file_store_load_non_utf8_raises_checkpoint_error(tmp_path):
    """文件不是 UTF-8 -> 也得是 CheckpointError。

    UnicodeDecodeError 继承自 UnicodeError（-> ValueError），
    **不是** json.JSONDecodeError，会逃出下面那个 except：
    「文件坏了」变成一个裸的 UnicodeDecodeError——
    既不是本模块承诺的形状，也和「没有检查点」长得不一样。
    """
    (tmp_path / "bin.json").write_bytes(b'{"run_id": "bin", "messages": [\xff\xfe]}')
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("bin")


@pytest.mark.parametrize(
    "field", ["schema_version", "turns_used", "total_tokens", "gate_attempts"]
)
@pytest.mark.parametrize("bad", [1.9, "5", None, True])
def test_checkpoint_rejects_non_integer_counters(field, bad):
    """计数器必须是**真正的整数**。

    int(1.9) 是 1、int("5") 是 5：坏掉的检查点会安静地报告一个不同的轮次，
    而轮次预算就是整次运行的熔断器。bool 是 int 的子类，
    而轮次没有「是/否」，所以 True/False 也一并拒绝
    （与 ApprovalRequest.turn 同一个立场）。
    """
    with pytest.raises(ValueError) as ei:
        Checkpoint.from_dict({field: bad})
    assert field in str(ei.value)


@pytest.mark.parametrize(
    "field", ["schema_version", "turns_used", "total_tokens", "gate_attempts"]
)
def test_checkpoint_rejects_negative_counters(field):
    """计数器不许是**负数**。

    轮次/token/尝试次数没有「倒着数」这回事。
    `loop.py` 的 `_counter_problem` 也拒负数——两层口径要一样，
    否则就会出现「读盘能过、恢复时才被判 invalid」这种别扭现象。
    """
    with pytest.raises(ValueError) as ei:
        Checkpoint.from_dict({field: -1})
    assert field in str(ei.value)
    assert "负数" in str(ei.value)


def test_file_store_load_bad_counter_raises_checkpoint_error(tmp_path):
    """坏计数在**读盘时**就变成 CheckpointError，不留到 resume() 里。"""
    (tmp_path / "c.json").write_text(
        json.dumps({"run_id": "c", "messages": [], "turns_used": 1.9}),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("c")


def test_checkpoint_rejects_unknown_schema_version():
    """版本对不上必须拒收：这一版读不懂别的版本写出来的消息结构。"""
    with pytest.raises(ValueError) as ei:
        Checkpoint.from_dict({"schema_version": SCHEMA_VERSION + 1})
    assert str(SCHEMA_VERSION + 1) in str(ei.value)


def test_checkpoint_accepts_missing_schema_version():
    """缺版本号 -> 当成当前版本。

    to_dict() 总是写这个字段，所以缺它只可能是「版本化之前写的旧文件」；
    这和 messages.py / trajectory.py 对可选字段的宽松处理是同一个立场。
    """
    cp = Checkpoint.from_dict({"run_id": "r"})
    assert cp.schema_version == SCHEMA_VERSION


def test_file_store_load_version_mismatch_raises(tmp_path):
    (tmp_path / "v.json").write_text(
        json.dumps({"run_id": "v", "messages": [], "schema_version": SCHEMA_VERSION + 1}),
        encoding="utf-8",
    )
    with pytest.raises(CheckpointError):
        FileCheckpointStore(tmp_path).load("v")


def test_to_dict_writes_current_schema_version():
    assert _cp().to_dict()["schema_version"] == SCHEMA_VERSION


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        ".",
        "..",
        "../../escaped",
        "a/b",
        "a\\b",
        "/abs/path",
        "C:\\windows",
        "C:win",
        "run\x00id",
        "run\nid",
    ],
)
def test_file_store_rejects_unsafe_run_id(tmp_path, bad):
    """run_id 就是**一个文件名**：带分隔符、`..`、绝对路径、控制字符都不行。

    它会被拼进 `<目录>/<run_id>.json`——放行了就等于让 harness 往目录外写文件
    （检查点文件里的 run_id 是**从文件里读出来的**，改一个文件就能改落盘位置）。
    """
    store = FileCheckpointStore(tmp_path / "store")
    with pytest.raises(ValueError):
        store.save(Checkpoint(run_id=bad))
    with pytest.raises(ValueError):
        store.load(bad)


def test_file_store_rejects_non_string_run_id(tmp_path):
    store = FileCheckpointStore(tmp_path)
    with pytest.raises(ValueError):
        store.save(Checkpoint(run_id=123))  # type: ignore[arg-type]


def test_file_store_path_traversal_writes_nothing_outside(tmp_path):
    """被拒的 run_id 不能在目录外留下任何文件。"""
    store = FileCheckpointStore(tmp_path / "store")
    with pytest.raises(ValueError):
        store.save(Checkpoint(run_id="../../escaped"))
    assert not (tmp_path / "escaped.json").exists()
    assert not (tmp_path.parent / "escaped.json").exists()


def test_file_store_save_invalid_run_id_is_survivable_by_the_loop(tmp_path):
    """run_id 不合法是**配置错**：save 抛 ValueError，循环记一条 warning 就继续。

    循环里的 checkpoint 写入是辅助设施，不该拖垮主链路——
    但错误必须看得见，不能静默。
    """
    store = FileCheckpointStore(tmp_path)
    warnings: list[str] = []
    try:
        store.save(Checkpoint(run_id="../nope"))
    except Exception as exc:  # noqa: BLE001 - 复刻循环里的处理方式
        warnings.append(f"检查点写入失败：{type(exc).__name__}: {exc}")
    assert warnings and "ValueError" in warnings[0]


def test_checkpoint_store_protocol_is_runtime_checkable(tmp_path):
    """和 ApprovalPolicy / Gate 一样，协议要能 isinstance 检查。"""
    assert isinstance(MemoryCheckpointStore(), CheckpointStore)
    assert isinstance(FileCheckpointStore(tmp_path), CheckpointStore)


def test_memory_store_does_not_alias_the_saved_checkpoint():
    """存进去的是**快照**：事后改原对象，改不到「存好的」那份。

    落盘存储本来就没有这个别名问题（它序列化），
    两份实现不该在同一条协议上表现不一样。
    """
    store = MemoryCheckpointStore()
    cp = _cp("r")
    store.save(cp)
    cp.user_task = "改过了"
    loaded = store.load("r")
    assert loaded is not None
    assert loaded.user_task == "任务"


def test_memory_store_load_returns_an_independent_copy():
    """load 出来的对象改了，也不能污染存的那一份。"""
    store = MemoryCheckpointStore()
    store.save(_cp("r"))
    loaded = store.load("r")
    assert loaded is not None
    loaded.user_task = "改过了"
    again = store.load("r")
    assert again is not None and again.user_task == "任务"


def test_to_dict_copies_pending_approval():
    """pending_approval 也拷贝一层：它同样是活对象的引用。"""
    cp = _cp()
    data = cp.to_dict()
    data["pending_approval"]["tool_name"] = "rm_rf"
    assert cp.pending_approval["tool_name"] == "delete_file"


def test_file_store_uses_a_unique_temp_name_per_write(tmp_path, monkeypatch):
    """临时文件名必须**每个写者一份**。

    固定名 `.json.tmp` 是所有写者共用的：两个进程同时存同一个 run_id
    会往同一个文件里写，交错的字节会被 replace 装成正式文件——
    存进去的是一份坏掉的检查点。
    """
    seen: list[str] = []
    real_write_text = Path.write_text

    def spy(self, *args, **kwargs):
        seen.append(self.name)
        return real_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", spy)
    store = FileCheckpointStore(tmp_path)
    store.save(_cp("run-u"))
    store.save(_cp("run-u"))
    assert len(seen) == 2
    assert seen[0] != seen[1]
    # 用完即弃：不能留下 .tmp
    assert list(tmp_path.glob("*.tmp")) == []
