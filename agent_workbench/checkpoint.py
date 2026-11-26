"""检查点与恢复：一次运行可以中断、可以从中断处续跑。

**两种失败要分清**：
  * `load` 找不到（run_id 不存在）-> 返回 None。这是正常情况。
  * `load` 找到了但文件坏了 -> 抛 CheckpointError。
    静默返回 None 会让「恢复失败」和「没有检查点」长得一模一样，排查时极难发现。

**保真要求**：序列化必须原样保留 Anthropic 的 `raw_blocks`
（thinking 块带签名，改写会导致回放校验失败）。

**谁说了算**：`turns_used` / `total_tokens` 的**顶层字段是权威**——
恢复后循环的轮次与 token 预算按它算；`trajectory` 里那份是同一次运行的副本，
只用于展示。两份由同一个来源同时写出，正常不会分叉。

**坏数据要立刻炸**：计数器（轮次、token、闸门尝试次数）必须是**真正的整数**，
版本号必须对得上，`run_id` 必须是**一个文件名**——
静默降级会让「轮次预算就是熔断器」这句话失效。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from typing import Any, Protocol, runtime_checkable

from .messages import MessageBuffer
from .run_config import ConfigSnapshot
from .trajectory import Trajectory
from .usage import Usage

SCHEMA_VERSION = 1


class CheckpointError(RuntimeError):
    """检查点损坏或格式不认识。**不静默忽略**——配置错了要立刻看见。"""


def _int_field(data: dict[str, Any], key: str, default: int) -> int:
    """取一个整数计数器，坏值**立刻**炸。

    `int(1.9)` 是 1、`int("5")` 是 5——坏掉的检查点会**安静地报告一个不同的轮次**，
    而轮次预算就是整次运行的熔断器，报告错了就是熔断器失灵。
    `bool` 是 `int` 的子类，而轮次没有「是/否」，所以 True/False 一并拒绝
    （与 `ApprovalRequest.turn` 同一个立场）。
    """
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} 必须是整数，得到 {value!r}")
    # 负数也是坏数据：轮次/token/尝试次数没有「倒着数」这回事。
    # `loop.py` 的 `_counter_problem` 也拒负数——两层口径要一样，
    # 否则就会出现「读盘能过、恢复时才被判 invalid」这种别扭现象。
    if value < 0:
        raise ValueError(f"{key} 不能是负数，得到 {value!r}")
    return value


def _validate_run_id(run_id: str) -> str:
    """把 `run_id` 限制成**一个文件名**。

    它会被拼进 `<目录>/<run_id>.json`。放行了分隔符、`..` 或绝对路径，
    落盘位置就跑到目录外面去了——而 `run_id` 是**从检查点文件里读出来的**，
    一份坏掉或被改过的文件就能让 harness 把文件写到别处。
    文件系统是信任边界，校验就放在这条边界上（而不是放在数据类里：
    `Checkpoint` 不碰磁盘，`MemoryCheckpointStore` 也不碰）。

    注意这条校验防的是「**坏数据**」，不是「**蓄意攻击**」：
    检查点的信任级别见 ADR-0008——检查点是部署方自己的状态，
    能写它就等于能批准破坏性调用（那是部署方的责任，不是这一层的防线）。
    这一层只保证：不管文件里写了什么，harness 都不会写到目录外面去。
    """
    if not isinstance(run_id, str):
        raise ValueError(f"run_id 必须是字符串，得到 {run_id!r}")
    if not run_id:
        raise ValueError("run_id 不能为空——它要被当成文件名拼进 <目录>/<run_id>.json")
    if not run_id.strip():
        raise ValueError(f"run_id 不能是空白：{run_id!r}")
    if "/" in run_id or "\\" in run_id:
        raise ValueError(f"run_id 只能是一个文件名，不能带路径分隔符：{run_id!r}")
    # 名字里带 '..' 一律拒绝：合法的 run_id（job-42、run_7）不需要它，
    # 而它恰恰是路径穿越要用的那串字符。"." / ".." 更是目录项本身。
    if run_id in (".", "..") or ".." in run_id:
        raise ValueError(f"run_id 不能包含 '..'：{run_id!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in run_id):
        raise ValueError(f"run_id 不能包含控制字符（含 NUL）：{run_id!r}")
    # Windows 的盘符（"C:win" 是盘相对路径，"C:\\win" 是绝对路径）
    # 换个平台照样要挡：检查点可能在一个平台写下、到另一个平台上去读。
    win = PureWindowsPath(run_id)
    if win.root or win.drive:
        raise ValueError(f"run_id 不能是绝对路径或带盘符：{run_id!r}")
    return run_id


@dataclass
class Checkpoint:
    """一次运行的可恢复状态。"""

    schema_version: int = SCHEMA_VERSION
    run_id: str = ""
    user_task: str = ""
    messages: list[dict[str, Any]] = field(default_factory=list)
    trajectory: dict[str, Any] = field(default_factory=dict)
    turns_used: int = 0
    total_tokens: int = 0
    pending_approval: dict[str, Any] | None = None
    gate_attempts: int = 0
    created_at: str = ""
    # **运行配置的快照**（可选）：续跑时核对「当初那次」与「现在这次」。
    #
    # **可选 + 加法**：`SCHEMA_VERSION` 没有跟着升——旧文件缺这个键，
    # 语义是「没有快照」（没法核对），不是「坏文件」。升版本会让
    # `from_dict` 直接拒收，本机 `runs/` 里已有的旧检查点全部读不出来
    # （见 ADR-0012）。
    #
    # **为什么是 dict 而不是几个新字段**：新字段若也走 `_int_field` 校验，
    # 就得跟 `loop.py` 的 `_counter_problem` 保持同一套口径——
    # 嵌套一个 dict 就绕开了那套「计数器」语义（它本来就不是计数器）。
    config_snapshot: dict[str, Any] | None = None
    # **token 用量**（可选）：分账用的输入 / 输出 / 缓存命中数。
    #
    # **只存 token，不存金额**：价格会变，而 token 不会——
    # 金额在报出来的时候按**当前**价格表算（见 `usage.py`）。
    # 所以同一份检查点在不同日期算出的金额可能不同：
    # 那是「按今天的价格算这次运行的 token 花费」，**不是账单**。
    #
    # 同样是 **dict 形态 + 可选**：不跟 `turns_used` / `total_tokens`
    # 抢「计数器」那套校验口径（`checkpoint.py` 的 `_int_field` 与
    # `loop.py` 的 `_counter_problem`），也绕开了旧文件读不出来的坑。
    usage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "user_task": self.user_task,
            # 每条消息拷贝一层：检查点是**某个时间点的快照**，
            # 不能和运行中的缓冲区共享同一批 dict。
            "messages": [dict(m) for m in self.messages],
            "trajectory": dict(self.trajectory),
            "turns_used": self.turns_used,
            "total_tokens": self.total_tokens,
            # pending_approval 同样拷贝一层：它也是运行中状态的一份引用，
            # 快照不能带着活对象出去。
            "pending_approval": (
                dict(self.pending_approval) if self.pending_approval is not None else None
            ),
            "gate_attempts": self.gate_attempts,
            "created_at": self.created_at,
            "config_snapshot": (
                dict(self.config_snapshot) if self.config_snapshot is not None else None
            ),
            "usage": dict(self.usage) if self.usage is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Checkpoint":
        # 版本先看：这一版读不懂别的版本写出来的消息结构，
        # 带着旧消息去解析只会报出一个驴唇不对马嘴的错误。
        version = _int_field(data, "schema_version", SCHEMA_VERSION)
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"检查点版本对不上：文件是 {version}，这一版只认 {SCHEMA_VERSION}"
            )
        messages = list(data.get("messages") or [])
        trajectory = dict(data.get("trajectory") or {})
        # 配置快照：**有就必须是字典**。形状坏了在读盘时就炸——
        # 潜伏到 resume() 里再炸，报错会离真正的原因十万八千里。
        config_snapshot = data.get("config_snapshot")
        if config_snapshot is not None and not isinstance(config_snapshot, dict):
            raise ValueError(
                f"config_snapshot 必须是字典，得到 {type(config_snapshot).__name__}"
            )
        if config_snapshot is not None:
            # 快照**里面**的形状也在这里验：坏数据在读盘时就炸，
            # 而不是潜伏到 resume() 里才炸（那时报错会离原因十万八千里）。
            ConfigSnapshot.from_dict(config_snapshot)
        # 用量同理：有就必须是字典，形状坏了在读盘时就炸。
        usage = data.get("usage")
        if usage is not None:
            if not isinstance(usage, dict):
                raise ValueError(f"usage 必须是字典，得到 {type(usage).__name__}")
            Usage.from_dict(usage)
        # **立刻**解析一遍：结构坏了要在读盘时就炸出来，
        # 而不是潜伏到 resume() 里变成一个裸 KeyError——
        # 报错指向 Message.from_dict，离真正的原因十万八千里。
        MessageBuffer.from_dict(messages)
        Trajectory.from_dict(trajectory)
        return cls(
            schema_version=version,
            run_id=data.get("run_id", ""),
            user_task=data.get("user_task", ""),
            messages=messages,
            trajectory=trajectory,
            turns_used=_int_field(data, "turns_used", 0),
            total_tokens=_int_field(data, "total_tokens", 0),
            pending_approval=data.get("pending_approval"),
            gate_attempts=_int_field(data, "gate_attempts", 0),
            created_at=data.get("created_at", ""),
            config_snapshot=config_snapshot,
            usage=usage,
        )


@runtime_checkable
class CheckpointStore(Protocol):
    """检查点的存取。

    这是个 **Protocol**（结构化类型），实现者**不需要**继承它：
    只要有 `save` / `load` 就算数（`@runtime_checkable` 让 isinstance 检查也能用）。
    """

    def save(self, cp: Checkpoint) -> None: ...

    def load(self, run_id: str) -> Checkpoint | None: ...


class MemoryCheckpointStore:
    """进程内存储。测试与单进程演示用。

    **存的是快照**：`save` 会把检查点序列化再还原，调用方事后改原对象，
    改不到「存好的」那份；`load` 也还一份新的出去。
    这样它和 `FileCheckpointStore`（本来就要序列化）在同一条协议上表现一致——
    两份实现不该在「拿到的是不是同一个对象」上打架。
    """

    def __init__(self) -> None:
        self._data: dict[str, Checkpoint] = {}

    def save(self, cp: Checkpoint) -> None:
        self._data[cp.run_id] = Checkpoint.from_dict(cp.to_dict())

    def load(self, run_id: str) -> Checkpoint | None:
        cp = self._data.get(run_id)
        if cp is None:
            return None
        # 再拷一份出去：拿到手的对象改了，也污染不到存的那一份。
        return Checkpoint.from_dict(cp.to_dict())


class FileCheckpointStore:
    """落盘存储：`<目录>/<run_id>.json`。"""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def _path(self, run_id: str) -> Path:
        """把 `run_id` 变成**目录里的一个文件名**。

        校验放在这里而不是 `Checkpoint` 里：数据类只管数据，
        文件系统才是信任边界（`MemoryCheckpointStore` 根本不碰磁盘）。
        """
        _validate_run_id(run_id)
        return self.directory / f"{run_id}.json"

    def save(self, cp: Checkpoint) -> None:
        # 先校验再落盘：目录都还没建出来，坏 run_id 就已经挡住了。
        path = self._path(cp.run_id)
        self.directory.mkdir(parents=True, exist_ok=True)
        tmp = _tmp_path(path)
        tmp.write_text(
            json.dumps(cp.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # 原子替换：写到一半崩溃不会留下半个文件
        tmp.replace(path)

    def load(self, run_id: str) -> Checkpoint | None:
        path = self._path(run_id)
        if not path.is_file():
            return None
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            # UnicodeDecodeError 继承自 UnicodeError（-> ValueError），
            # **不是** json.JSONDecodeError，会逃出下面那个 except：
            # 「文件坏了」会变成一个裸的 UnicodeDecodeError。
            raise CheckpointError(
                f"检查点文件读不出来：{path}（{type(exc).__name__}: {exc}）"
            ) from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise CheckpointError(
                f"检查点文件损坏：{path}（{type(exc).__name__}: {exc}）"
            ) from exc
        if not isinstance(data, dict):
            raise CheckpointError(f"检查点文件格式不认识：{path}")
        try:
            return Checkpoint.from_dict(data)
        except Exception as exc:  # noqa: BLE001 - 坏数据一律转成 CheckpointError
            # 接**所有**异常：反序列化一份坏数据可能炸在任何地方
            # （AttributeError、IndexError……），而调用方要的是一个
            # `CheckpointError`（「这份检查点坏了」），不是一个裸异常。
            # 理由文字里带了 `type(exc).__name__`，信息不会丢。
            raise CheckpointError(f"检查点内容损坏：{path}（{type(exc).__name__}: {exc}）") from exc


_TMP_SEQ = 0


def _tmp_path(path: Path) -> Path:
    """临时文件名带上 PID 和序号——**每个写者一份**。

    固定名 `.json.tmp` 是所有写者共用的：两个进程同时存同一个 run_id
    会往同一个文件里写，交错的字节再被 `replace` 装成正式文件，
    存进去的就是一份坏掉的检查点。
    """
    global _TMP_SEQ
    _TMP_SEQ += 1
    return path.with_name(f"{path.name}.{os.getpid()}.{_TMP_SEQ}.tmp")


def new_checkpoint(run_id: str = "") -> Checkpoint:
    """造一个带时间戳的空检查点。"""
    return Checkpoint(
        run_id=run_id,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


__all__ = [
    "Checkpoint",
    "CheckpointError",
    "CheckpointStore",
    "FileCheckpointStore",
    "MemoryCheckpointStore",
    "SCHEMA_VERSION",
    "new_checkpoint",
]
