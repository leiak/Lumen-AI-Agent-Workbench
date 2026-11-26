"""后台写检查点。

**要盯住的四件事**：

  1. **循环永不被卡住**：存储卡住时，`save` 立刻返回；
  2. **暂停/结束时真的落盘**：命令行会印「检查点已存到 …」，
     印了就要真的在；
  3. **失败看得见**：底层写失败会变成轨迹里的一条 warning，
     但**不冒泡**（辅助通道坏了不能拖垮主链路）；
  4. **线程数有上界**：一次运行最多一个后台线程。
"""

from __future__ import annotations

import threading
import time

from agent_workbench.checkpoint import Checkpoint, FileCheckpointStore
from agent_workbench.checkpoint_writer import BackgroundCheckpointWriter


# --- 替身 -------------------------------------------------------------------


class _RecordingStore:
    """记下每一次保存。"""

    def __init__(self) -> None:
        self.saved: list[Checkpoint] = []
        self.threads: list[str] = []

    def save(self, cp: Checkpoint) -> None:
        self.threads.append(threading.current_thread().name)
        self.saved.append(cp)

    def load(self, run_id: str) -> Checkpoint | None:
        for cp in reversed(self.saved):
            if cp.run_id == run_id:
                return cp
        return None


class _BlockingStore:
    """写盘会卡住——模拟「网络后端连不上又不返回」。"""

    def __init__(self) -> None:
        self.released = threading.Event()
        self.entered = threading.Event()
        self.calls = 0

    def save(self, cp: Checkpoint) -> None:
        self.calls += 1
        self.entered.set()
        self.released.wait(10.0)

    def load(self, run_id: str) -> Checkpoint | None:
        return None


class _FailingStore:
    def __init__(self) -> None:
        self.calls = 0

    def save(self, cp: Checkpoint) -> None:
        self.calls += 1
        raise OSError("磁盘满了")

    def load(self, run_id: str) -> Checkpoint | None:
        return None


def _cp(run_id: str = "run", turns: int = 0) -> Checkpoint:
    return Checkpoint(run_id=run_id, user_task="任务", turns_used=turns)


# --- 写入在后台 -------------------------------------------------------------


def test_the_write_happens_on_another_thread():
    """写入在后台线程——主线程只负责排队。"""
    store = _RecordingStore()
    writer = BackgroundCheckpointWriter(store)

    writer.save(_cp())
    assert writer.flush(2.0) is True

    assert len(store.saved) == 1
    assert store.threads[0] != threading.current_thread().name
    writer.close()


def test_a_blocked_store_does_not_block_the_caller():
    """**存储卡住时，`save` 立刻返回**——循环不能被辅助通道拖死。"""
    store = _BlockingStore()
    writer = BackgroundCheckpointWriter(store)

    started = time.monotonic()
    writer.save(_cp())
    elapsed = time.monotonic() - started

    assert elapsed < 1.0, f"save 阻塞了 {elapsed:.2f} 秒"
    assert store.entered.wait(2.0), "后台线程应该已经开始写了"
    store.released.set()
    writer.close()


def test_flush_returns_false_when_the_write_is_still_stuck():
    """等不到就**如实说等不到**——不能假装写好了。"""
    store = _BlockingStore()
    writer = BackgroundCheckpointWriter(store, flush_timeout=0.2)

    writer.save(_cp())
    assert store.entered.wait(2.0)

    assert writer.flush(0.2) is False, "写盘卡住时 flush 应该说没写出去"
    store.released.set()
    writer.close()


def test_the_newest_snapshot_wins():
    """**最新胜出**：慢写期间攒下的中间那份不写，只写最新的。

    快的运行不该攒出一串待写的检查点——中间那几份早就过时了。
    """
    store = _BlockingStore()
    writer = BackgroundCheckpointWriter(store)

    writer.save(_cp(turns=1))
    assert store.entered.wait(2.0), "第一份应该开始写了"
    # 写卡着的时候再交两份。
    writer.save(_cp(turns=2))
    writer.save(_cp(turns=3))
    store.released.set()
    assert writer.flush(2.0) is True

    assert store.calls == 2, f"应该只写两次（第一份 + 最新那份），实际 {store.calls}"
    writer.close()


def test_the_written_snapshot_is_a_copy():
    """存的是**快照**：调用方之后改原对象，改不到存好的那份。"""
    store = _RecordingStore()
    writer = BackgroundCheckpointWriter(store)

    cp = _cp()
    writer.save(cp)
    cp.turns_used = 99
    assert writer.flush(2.0) is True

    assert store.saved[0].turns_used == 0, "存好的那份不该被后来的修改带跑"
    writer.close()


def test_the_file_is_really_there_after_a_flush(tmp_path):
    """`flush` 之后文件真的在——「检查点已存到」这句话得是真的。"""
    writer = BackgroundCheckpointWriter(FileCheckpointStore(tmp_path))

    writer.save(_cp("job-1"))
    assert writer.flush(2.0) is True

    assert (tmp_path / "job-1.json").is_file()
    writer.close()


def test_loading_flushes_first():
    """读之前先等后台写完——否则读到的是上一份。"""
    store = _RecordingStore()
    writer = BackgroundCheckpointWriter(store)

    writer.save(_cp("job-1"))
    loaded = writer.load("job-1")

    assert loaded is not None
    assert loaded.run_id == "job-1"
    writer.close()


# --- 失败 -------------------------------------------------------------------


def test_a_failing_store_does_not_raise():
    """辅助通道坏了**不冒泡**——但错误被记下来了。"""
    store = _FailingStore()
    writer = BackgroundCheckpointWriter(store)

    writer.save(_cp())
    assert writer.flush(2.0) is True

    errors = writer.drain_errors()
    assert len(errors) == 1
    assert isinstance(errors[0], OSError)
    assert writer.drain_errors() == [], "取走之后就不该再有"
    writer.close()


def test_the_error_callback_is_called():
    seen: list[BaseException] = []
    store = _FailingStore()
    writer = BackgroundCheckpointWriter(store, on_error=seen.append)

    writer.save(_cp())
    assert writer.flush(2.0) is True

    assert len(seen) == 1
    writer.close()


# --- 线程 -------------------------------------------------------------------


def test_at_most_one_background_thread():
    """线程数上界 = 1：再多次保存也只有一个后台线程。"""
    writer = BackgroundCheckpointWriter(_RecordingStore())

    for i in range(5):
        writer.save(_cp(turns=i))
    assert writer.flush(2.0) is True

    names = [t.name for t in threading.enumerate() if t.name == "checkpoint-writer"]
    assert len(names) <= 1, names
    writer.close()


def test_close_stops_the_thread():
    writer = BackgroundCheckpointWriter(_RecordingStore())
    writer.save(_cp())
    assert writer.flush(2.0) is True

    writer.close()
    time.sleep(0.1)
    assert not any(t.name == "checkpoint-writer" for t in threading.enumerate())


def test_a_blocked_store_does_not_hang_the_process():
    """收尾时存储还卡着——线程是 daemon，进程不能被它拖住。"""
    store = _BlockingStore()
    writer = BackgroundCheckpointWriter(store)
    writer.save(_cp())
    assert store.entered.wait(2.0)

    # `close` 会等一下，但不会永远等。
    writer.close(timeout=0.2)
    store.released.set()
