"""检查点的后台写入。

**为什么要有这一层**：存储是**辅助通道**，主链路不该被它拖住。
`AgentConfig.checkpoint_store` 的注释自己写着：一个卡住的 store
（比如网络后端连不上又不返回）会**卡住整个循环**，
而且运维**看不到任何 warning**——`_persist` 只在抛异常时记，
卡住的时候它没抛，它只是没回来。

**这一层换掉的是哪笔账**：把「卡死整个循环」换成「崩溃可能丢最后一轮」。

  * **卡住**：整个运行停在那里，人看着一个不动的进程，什么都做不了；
  * **崩溃丢一轮**：进程被 kill -9 时，槽位里那份可能还没写出去。
    窗口只在「轮次之间」。更隐蔽的一条是：丢的那一轮**工具的副作用已经发生**，
    恢复时模型可能**再发起一次同样的破坏性调用**。

这笔账换得值不值：**值**——因为「卡住」是不可观测的（没有 warning、没有 traceback），
而「丢一轮」是可以在文档里写清楚、可以由部署方自己权衡的。
所以默认在**入口**（`run_workbench`）开，库用户直接构造循环时**保持同步**
（他们自己选 store，也就自己承担那个风险）。

**最新胜出**：槽位里只留**最新**一份快照，正在写的那份不被打断。
快跑不会攒出一串待写的检查点——攒着也没用，中间那几份早就过时了。

**失败不冒泡**：底层 `save` 抛异常 -> 记进 `errors`，由调用方取走去记一条 warning。
辅助通道坏了不能拖垮主链路，但**必须看得见**。
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from .checkpoint import Checkpoint

__all__ = [
    "BackgroundCheckpointWriter",
]


class BackgroundCheckpointWriter:
    """把检查点的写入放到后台线程。

    **它就是一个 `CheckpointStore`**：有 `save` / `load`，
    包在任何 store 外面都行（`MemoryCheckpointStore`、
    `FileCheckpointStore`、部署方自己的实现）。

    **线程数上界 = 1**：第一次 `save` 时懒启动一个 daemon 线程，
    之后一直用它。

    **快照在调用方线程里做**（`Checkpoint.from_dict(cp.to_dict())`）：
    循环里的 `_advance_checkpoint` 会**就地改**同一个检查点对象，
    后台线程序列化它的时候可能读到改到一半的状态。
    """

    def __init__(
        self,
        store: Any,
        *,
        flush_timeout: float = 5.0,
        on_error: Callable[[BaseException], None] | None = None,
    ) -> None:
        """`store` 是被包住的存储；`flush_timeout` 是 `flush()` 的默认上限（秒）。

        `on_error` 在**后台线程**里被调用（底层写入失败时）。
        想在**主线程**里记 warning 的话，用 `drain_errors()`——
        那是循环采用的写法。
        """
        self._store = store
        self._flush_timeout = flush_timeout
        self._on_error = on_error
        self._cv = threading.Condition()
        # 槽位：只留最新一份。
        self._pending: Checkpoint | None = None
        # 正在写（写盘不持锁——那正是「不阻塞调用方」的关键）。
        self._writing = False
        self._stop = False
        self._thread: threading.Thread | None = None
        self.errors: list[BaseException] = []

    # -- 作为存储的形状 -----------------------------------------------------

    def save(self, cp: Checkpoint) -> None:
        """把检查点排进后台写入。**立刻返回**。

        存的是**快照**：调用方之后改原对象，改不到这份。
        """
        if self._stop:
            return
        # 快照必须在**调用方线程**里做（见类说明）。
        snapshot = Checkpoint.from_dict(cp.to_dict())
        with self._cv:
            self._pending = snapshot
            self._cv.notify_all()
        self._ensure_thread()

    def load(self, run_id: str) -> Checkpoint | None:
        """读检查点。**先等后台写完**——否则读到的是上一份。

        读到的必须是「刚刚存的那份」，否则「存了再读」会读到旧状态，
        而那种错看起来完全正常。
        """
        self.flush()
        return self._store.load(run_id)

    # -- 收尾 ---------------------------------------------------------------

    def flush(self, timeout: float | None = None) -> bool:
        """等后台把槽位里的那份写完。

        返回 True（写完了）/ False（超时，还有东西没写出去）。

        **返回 True 不代表写成功了**：底层 `save` 抛异常时，
        错误被记进 `self.errors`（不冒泡）。要确认「真的落盘了」，
        看存储里有没有那份文件（命令行就是这么做的）。
        """
        limit = self._flush_timeout if timeout is None else timeout
        deadline = time.monotonic() + max(0.0, limit)
        with self._cv:
            while self._pending is not None or self._writing:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(min(remaining, 0.05))
            return True

    def drain_errors(self) -> list[BaseException]:
        """取走并清空已记下的错误。

        调用方（循环）用它把失败记成一条 **warning**——
        失败必须看得见，但不该从辅助通道冒泡到主链路。
        """
        with self._cv:
            errors = list(self.errors)
            self.errors.clear()
            return errors

    def close(self, timeout: float | None = None) -> None:
        """收工：把待写的写掉，然后停线程。

        线程是 daemon——进程退出时它不会拦着。
        """
        self.flush(timeout)
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout if timeout is not None else self._flush_timeout)

    # -- 内部 ---------------------------------------------------------------

    def _ensure_thread(self) -> None:
        """第一次保存时懒启动后台线程。"""
        with self._cv:
            if self._thread is None or not self._thread.is_alive():
                if self._stop:
                    return
                self._thread = threading.Thread(
                    target=self._run, name="checkpoint-writer", daemon=True
                )
                self._thread.start()

    def _run(self) -> None:
        """后台线程的主循环。"""
        while True:
            with self._cv:
                while self._pending is None and not self._stop:
                    self._cv.wait(0.1)
                if self._pending is None:
                    # 收到停工信号，且没有待写的了。
                    self._writing = False
                    self._cv.notify_all()
                    return
                cp = self._pending
                # **最新胜出**：把槽位清空，正在写的那份不被打断。
                self._pending = None
                self._writing = True
            try:
                self._store.save(cp)
            except Exception as exc:  # noqa: BLE001 - 辅助通道坏了不冒泡
                with self._cv:
                    self.errors.append(exc)
                if self._on_error is not None:
                    try:
                        self._on_error(exc)
                    except Exception:  # noqa: BLE001 - 回调自己坏了也不能带崩写入
                        pass
            finally:
                with self._cv:
                    self._writing = False
                    self._cv.notify_all()
