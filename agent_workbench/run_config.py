"""运行配置的快照与漂移检查。

**为什么要有这一层**：`Checkpoint` 只存轨迹和计数器，**不存「这次运行是怎么配的」**。
于是 `resume()` 用的是**调用方现在的**配置——续跑的可能已经不是原来那次运行
（换了模型、换了提示词、门不见了），而且**没有任何提示**。
看上去一切正常，结果却不是同一次运行的后半段。

**快照里放什么**：只放**能稳定比较**的东西。

  * 门是对象，**无法从 JSON 重建**（`loop.py` 在 `__init__` 里绑定一次），
    所以只能存它的**签名**，存不了它本身。
  * 系统提示词可能有几 KB，不适合整份进 JSON——存摘要（sha256 前 16 位）。

**快照里刻意没有**：轮次预算、token 预算、门重试次数。

> 那三个是**预算旋钮**，不是「世界观」。ADR-0006 明文把
> 「撞了轮次上限 -> 调大 `max_turns` 再 `resume()`」写成**被采纳的运维路径**，
> 而且有测试守着（`tests/test_loop_approval.py` 里那条
> `test_a_max_turns_checkpoint_continues_after_the_budget_is_raised`）。
> 把它们纳入漂移拦截 = 把一条被 ADR 背书的运维动作变成硬错误，
> 那个测试直接变红。
>
> **切分线**：**「这次运行的世界观」（模型、提示词、门、护栏）
> 漂移 = 报错；「这次运行的预算」（轮次、token、门重试次数）漂移 = 允许。**

**漂移的方向性**：只拦「变松」的。

  * 门少了一个 / 护栏没了 = 变松 = **报错**；
  * 门多了一个 / 护栏多了 = 变严 = **放行**（记一条 warning）。

理由与 fail-closed 同源：**只拦「防线被拆掉」，不拦「防线被加厚」**。
若一律「不一样就报错」，用户从「没开审批」那次运行续跑时会被自己的
续跑命令拦住（那条命令总是带 `--with-approval`）——那是纯粹的误伤。

**审批通道是唯一一条「看情况」的**：它既可能被拆掉，也可能被加厚，
判据是「这次运行还有没有挂起的审批事项」——
挂着的，这次调用一定停着等人（通道没了不改变它的命运）；
没挂着的，后续轮次的破坏性调用会**静悄悄地执行**（那才是真的降级）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, Sequence

__all__ = [
    "ConfigDiff",
    "ConfigDriftError",
    "ConfigSnapshot",
    "GateSnapshot",
    "callable_signature",
    "digest",
    "diff_snapshots",
    "gate_signature",
    "safe_name",
    "snapshot_config",
    "text_digest",
]


# ---------------------------------------------------------------------------
# 指纹：一个值的稳定身份
# ---------------------------------------------------------------------------


def digest(payload: Any) -> str:
    """一个值的稳定指纹（sha256 前 16 位）。

    **稳定** = 同一个值在任何进程、任何时候算出来的结果一样。
    所以只能用值本身算——**不能用 `id()` 或内存地址**：
    那玩意儿每次进程启动都变，存进检查点就等于存了一串噪声。
    """
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=repr)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def text_digest(text: str) -> str:
    """一段文本的摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def callable_signature(fn: Any) -> str:
    """一个函数的指纹。**跨进程稳定**。

    用的是 `模块 + 限定名 + 字节码 + 常量 + 引用到的名字`——
    全是**值**，不是地址。函数体改了指纹就变（改一个常量也算）。

    **诚实边界**：嵌套函数的**内部**函数体不在字节码里，
    所以「外层没动、内层改了」检测不出来。
    """
    if fn is None:
        return ""
    module = getattr(fn, "__module__", "") or ""
    qualname = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "") or ""
    code = getattr(fn, "__code__", None)
    body = ""
    if code is not None:
        body = digest(
            {
                "code": hashlib.sha256(code.co_code).hexdigest()[:16],
                # 引用到的名字（全局名、属性名）——改了就该算变了
                "names": "|".join(code.co_names),
                # 常量：字符串保留原值，其余只记类型（记 repr 会带上地址）
                "consts": "|".join(
                    c if isinstance(c, str) else type(c).__name__ for c in code.co_consts
                ),
            }
        )
    return digest({"module": module, "qualname": qualname, "body": body})


def _plain(value: Any) -> Any:
    """把一个属性值变成可 JSON 化的东西。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {
            str(k): _plain(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    # 别的类型一律按 repr 记（repr 里可能带地址，但那是最后的兜底）
    try:
        return repr(value)
    except Exception as exc:  # noqa: BLE001 - repr 坏了也不能拖垮快照
        return f"<repr 取不到：{type(exc).__name__}>"


def safe_name(gate: Any) -> str:
    """取门的名字，**取不到也不炸**。

    门可以自己实现 `name` 属性，而那个属性**可以抛异常**
    （`tests/test_loop_gates.py` 里就有一个名字会炸的门）。
    拍快照**绝不能**因此把整次运行带崩——门跑不动是门的事，
    拍快照只是记个指纹，指纹拿不到就记个占位。

    占位里带的是**异常类型名**：跨进程稳定（不是内存地址），
    同一份配置两次拍出来的快照仍然一样。
    """
    try:
        return str(getattr(gate, "name", ""))
    except Exception as exc:  # noqa: BLE001 - 名字坏了也不能拖垮快照
        return f"<名字取不到：{type(exc).__name__}>"


def gate_signature(gate: Any) -> str:
    """门的可比身份。

    门是对象，存不进 JSON——只能存「**它是什么**」：
    类型 + 名字 + 它的公有属性（`RegexGate` 的 pattern、
    `SubprocessGate` 的 command……）+ `CallableGate` 那个判定函数的指纹。

    **类型变了也算变了**：把 `RegexGate` 换成 `SubprocessGate` 是换了验收方式。

    **诚实边界**：私有属性看不到（除了 `CallableGate` 的 `_fn` 单独算）。
    自定义门改了私有状态，检测不到。
    """
    payload: dict[str, Any] = {
        "type": type(gate).__name__,
        "name": safe_name(gate),
    }
    # 公有属性：不下划线开头的。
    # `vars()` 对没有 `__dict__` 的对象（`__slots__`）会抛 TypeError——
    # 那种门拿不到公有属性，就当它没有（别为了拍个快照把运行带崩）。
    try:
        attrs = dict(vars(gate))
    except TypeError:
        attrs = {}
    for key, value in sorted(attrs.items()):
        if key.startswith("_"):
            continue
        payload[key] = _plain(value)
    # `CallableGate` 的判定函数是私有属性（`_fn`），单独算它的指纹。
    fn = getattr(gate, "_fn", None)
    if fn is not None:
        payload["fn"] = callable_signature(fn)
    return digest(payload)


# ---------------------------------------------------------------------------
# 快照
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateSnapshot:
    """一个门的快照。"""

    name: str
    signature: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "signature": self.signature}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GateSnapshot":
        if not isinstance(data, dict):
            raise ValueError(f"门快照必须是字典，得到 {type(data).__name__}")
        return cls(
            name=str(data.get("name", "")),
            signature=str(data.get("signature", "")),
        )


@dataclass(frozen=True)
class ConfigSnapshot:
    """一次运行的配置快照。

    **只存能稳定比较的东西**：门存签名、提示词存摘要。
    """

    model: str = ""
    system_prompt_sha256: str = ""
    gates: tuple[GateSnapshot, ...] = ()
    guardrail: str = ""            # 指纹；"" = 没配护栏
    approval_policy: bool = False  # 只记「有没有审批通道」

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "system_prompt_sha256": self.system_prompt_sha256,
            "gates": [g.to_dict() for g in self.gates],
            "guardrail": self.guardrail,
            "approval_policy": self.approval_policy,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfigSnapshot":
        """从检查点里还原快照。**形状不对就抛**——坏数据要立刻炸。"""
        if not isinstance(data, dict):
            raise ValueError(f"配置快照必须是字典，得到 {type(data).__name__}")
        raw_gates = data.get("gates") or []
        if not isinstance(raw_gates, (list, tuple)):
            raise ValueError(f"gates 必须是列表，得到 {type(raw_gates).__name__}")
        approval = data.get("approval_policy", False)
        if not isinstance(approval, bool):
            raise ValueError(f"approval_policy 必须是布尔，得到 {approval!r}")
        return cls(
            model=str(data.get("model", "")),
            system_prompt_sha256=str(data.get("system_prompt_sha256", "")),
            gates=tuple(GateSnapshot.from_dict(g) for g in raw_gates),
            guardrail=str(data.get("guardrail", "")),
            approval_policy=approval,
        )


def snapshot_config(
    *,
    model: str,
    system_prompt: str,
    gates: Sequence[Any] = (),
    guardrail: Callable[..., Any] | None = None,
    approval_policy: Any = None,
) -> ConfigSnapshot:
    """给一份运行配置拍一张快照。

    **参数是显式的**（不是收一个 `AgentConfig`）：这个模块不认识
    `loop.py`（那会形成循环 import），规则只住一份——
    「拍快照」这一层认的是「模型名、提示词、门、护栏、审批通道」这些**值**。
    """
    return ConfigSnapshot(
        model=model,
        system_prompt_sha256=text_digest(system_prompt),
        gates=tuple(
            GateSnapshot(name=safe_name(gate), signature=gate_signature(gate))
            for gate in gates
        ),
        guardrail=callable_signature(guardrail) if guardrail is not None else "",
        approval_policy=approval_policy is not None,
    )


# ---------------------------------------------------------------------------
# 比对
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigDiff:
    """两份快照的差异。

    `drifts` = **必须报错**的那些（防线被拆了 / 契约变了）。
    `notes` = **放行但值得说一声**的那些（防线被加厚了）。
    """

    drifts: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def drifted(self) -> bool:
        return bool(self.drifts)


def _gate_map(snapshot: ConfigSnapshot) -> dict[str, str]:
    return {g.name: g.signature for g in snapshot.gates}


def diff_snapshots(
    old: ConfigSnapshot,
    new: ConfigSnapshot,
    *,
    pending_approval: bool = False,
) -> ConfigDiff:
    """比两份快照，**只把「变松的」算成漂移**。

    方向性规则见模块说明。返回值同时给出「该报的」和「该说一声的」。

    `pending_approval` 是**这次运行还有没有挂起的审批事项**——
    它决定「审批通道没了」到底安不安全（见下面那条规则）。
    """
    drifts: list[str] = []
    notes: list[str] = []

    if old.model != new.model:
        drifts.append(f"模型：{old.model or '（空）'} → {new.model or '（空）'}")

    if old.system_prompt_sha256 != new.system_prompt_sha256:
        drifts.append(
            f"系统提示词：{old.system_prompt_sha256 or '（空）'} → "
            f"{new.system_prompt_sha256 or '（空）'}（内容变了）"
        )

    old_gates = _gate_map(old)
    new_gates = _gate_map(new)
    for name, signature in old_gates.items():
        if name not in new_gates:
            drifts.append(f"验证门少了：{name}")
        elif new_gates[name] != signature:
            drifts.append(f"验证门变了：{name}")
    for name in new_gates:
        if name not in old_gates:
            notes.append(f"验证门多了：{name}（更严，放行）")

    if old.guardrail and not new.guardrail:
        drifts.append("护栏没了（安全降级）")
    elif old.guardrail and new.guardrail and old.guardrail != new.guardrail:
        drifts.append(f"护栏换了：{old.guardrail} → {new.guardrail}")
    elif not old.guardrail and new.guardrail:
        notes.append("护栏多了（更严，放行）")

    if old.approval_policy and not new.approval_policy:
        # **方向要看有没有挂起的事项**：
        #
        #   * 挂着待批的调用 -> 这次调用**一定**停着等人
        #     （没人批准就不会执行，ADR-0003 的 fail-closed）——
        #     通道没了不改变这次调用的命运，只提醒。
        #   * 没挂起的事项 -> 后续轮次里的破坏性调用会**静悄悄地执行**
        #     （`_approval_active` 由「现在有没有策略」决定，
        #     而当初那次是有策略的）——那是**真的降级**，要拦。
        if pending_approval:
            notes.append(
                "审批通道没了：这次挂起的调用会停着等人（没人批准就不会执行）"
            )
        else:
            drifts.append(
                "审批通道没了：后续轮次的破坏性调用会静悄悄地执行（当初那次是要审批的）"
            )
    elif not old.approval_policy and new.approval_policy:
        notes.append("审批通道多了（更严，放行）")

    return ConfigDiff(drifts=tuple(drifts), notes=tuple(notes))


class ConfigDriftError(RuntimeError):
    """续跑的配置和当初那次不一致。

    **继承 `RuntimeError`**：命令行把它当成「配置错误」并退出码 2。
    """

    def __init__(self, run_id: str, drifts: Sequence[str]) -> None:
        self.run_id = run_id
        self.drifts = tuple(drifts)
        detail = "\n".join(f"  {d}" for d in self.drifts)
        super().__init__(
            f"续跑的配置和当初那次不一致（run_id={run_id}）：\n{detail}\n"
            "确认要这样续跑，就加 --allow-config-drift（或 allow_config_drift=True）。"
        )
