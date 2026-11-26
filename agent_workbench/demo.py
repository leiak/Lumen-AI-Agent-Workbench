"""示例工具与九个演示（离线 / skill / 抓取 / Anthropic / DeepSeek / 护栏 / 审批 / 验证门 / 检查点）。

示例工具刻意选了三种失败模式：键名猜错、算术表达式非法、文档里藏提示注入。
离线演示走的是确定性脚本模型，不需要任何 API key。
"""

from __future__ import annotations

import json
import os
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

from .approval import ApprovalDecision, ScriptedApproval
from .checkpoint import MemoryCheckpointStore
from .config import DEFAULT_MODEL
from .gates import RegexGate
from .loop import (
    AgentConfig,
    AgentResult,
    ReActLoop,
    TaskClass,
    prompt_injection_guardrail,
)
from .models import ScriptedModel
from .tools import ToolRegistry
from .workbench import DEFAULT_TASK, build_demo_registry, run_workbench


class DemoInvariantError(RuntimeError):
    """演示的内部不变式被破坏了——**不是**配置问题。

    为什么单列一类：CLI 把 `RuntimeError` 统统报成「配置错误：…」，
    那是给「缺 key / 缺依赖」看的说法。用它去报「暂停之后没有留下检查点」，
    会把人引向错误的方向——去翻 `.env`，而不是去看循环为什么没存检查点。

    报错的说法要能指向**真正该看的地方**，这是它存在的全部理由。
    """

# ---------------------------------------------------------------------------
# 9. 示例工具
# ---------------------------------------------------------------------------
#
# 示例工具住在 `workbench.py`（`build_demo_registry`）——
# **离线演示与真实运行用的是同一套工具**：两者跑的是同一个任务，
# 差别只在模型是真是假。工具分成两处就会走样
# （演示里能跑通的那条路，线上未必跑得通）。
#
# 这里从那边 import，名字保持不变：`demo.build_demo_registry` 照旧能用。


# ---------------------------------------------------------------------------
# 10. 演示
# ---------------------------------------------------------------------------

@contextmanager
def mock_server(body: str, content_type: str = "application/json") -> Iterator[str]:
    """起一个本地的假 HTTP 服务，返回它的 URL。

    用来演示「skill 去取实时汇率」这条路径，而**不依赖外网**。
    真实场景把 AGENT_FX_BOC_URL 指到官网即可。
    """
    payload = body.encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 的命名
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            pass  # 别把请求日志糊到演示输出里

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/latest"
    finally:
        server.shutdown()
        server.server_close()


@contextmanager
def mock_fx_server(payload: dict[str, Any]) -> Iterator[str]:
    """假的 JSON 汇率接口（给 ``fetch_fx_rate`` 用）。"""
    with mock_server(json.dumps(payload, ensure_ascii=False)) as url:
        yield f"{url}?base={{base}}&quote={{quote}}"


# 一份仿造的中行牌价页面（结构与官网一致，单位是 100 外币）
MOCK_BOC_HTML = """<html><body><table id="priceTable">
<thead><tr>
<th>货币名称</th><th>现汇买入价</th><th>现钞买入价</th><th>现汇卖出价</th>
<th>现钞卖出价</th><th>中行折算价</th><th>发布日期</th><th>发布时间</th>
</tr></thead><tbody>
<tr data-currency='美元'><td>美元</td><td>666.21</td><td>666.21</td><td>669.02</td>
<td>669.02</td><td>671.52</td><td>2026/11/14 10:30:00</td><td>10:30:00</td></tr>
<tr data-currency='日元'><td>日元</td><td>4.1622</td><td>4.1622</td><td>4.1944</td>
<td>4.1944</td><td>4.1952</td><td>2026/11/14 10:30:00</td><td>10:30:00</td></tr>
</tbody></table></body></html>"""


def demo_fetch() -> AgentResult:
    """抓取演示：skill → 技能自带的 `fetch_boc_rate` → calculator → 作答。

    这里用本地的假官网页面代替真实网站，所以**不需要 API key、不需要联网**；
    把 AGENT_FX_BOC_URL 指到真实官网，就是同一条代码路径。
    """
    print("=" * 78)
    print("抓取演示：skill 自带的工具去官网取实时汇率（此处用本地假官网）")
    print("=" * 78)

    with mock_server(MOCK_BOC_HTML, content_type="text/html") as url:
        os.environ["AGENT_FX_BOC_URL"] = url
        os.environ["AGENT_FETCH_ALLOW_PRIVATE"] = "1"
        # 让「退到公开接口」的兜底分支也走不通，保证这个演示完全不联网
        os.environ["AGENT_FX_SOURCES"] = "http://127.0.0.1:1/rates?base={base}&quote={quote}"
        try:
            registry = build_demo_registry(with_web=True)

            script: list[dict[str, Any]] = [
                {
                    "thinking": "换算外币要走标准流程，先把 fx-conversion 技能读出来。",
                    "tools": [{"name": "skill", "input": {"skill": "fx-conversion", "args": "100 USD"}}],
                },
                {
                    "thinking": "技能自带 fetch_boc_rate 工具，调用它取实时牌价。",
                    "tools": [{"name": "fetch_boc_rate", "input": {"base": "USD"}}],
                },
                {
                    "thinking": "拿到汇率 6.6621，用 calculator 算 100 * 6.6621。",
                    "tools": [{"name": "calculator", "input": {"expression": "100 * 6.6621"}}],
                },
                {
                    "text": "100 美元按官网牌价 6.6621 约合 666.21 元人民币"
                            "（此处是本地假官网；真实运行时答案里会写明来源名、"
                            "取的哪一列、以及牌价时间）。",
                },
            ]

            model = ScriptedModel(script, name="scripted-fetch")
            loop = ReActLoop(
                model=model,
                registry=registry,
                config=AgentConfig(model="scripted-fetch", max_turns=TaskClass.SHORT),
            )
            result = loop.run("把 100 美元换算成人民币。")
        finally:
            os.environ.pop("AGENT_FX_BOC_URL", None)
            os.environ.pop("AGENT_FETCH_ALLOW_PRIVATE", None)
            os.environ.pop("AGENT_FX_SOURCES", None)

    print(result.trajectory.render())
    print("\n最终答案:", result.answer)
    return result


def demo_offline() -> AgentResult:
    """离线演示：脚本化模型跑完一个含“工具失败 -> 纠正 -> 完成”的完整轨迹。"""
    print("=" * 78)
    print("离线演示（无需 API key）：ReAct 循环 + 工具注册表 + 轨迹记录")
    print("=" * 78)

    registry = build_demo_registry()
    # 预置一条汇率数据：模型第一次用错了键名，第二次才查到。
    registry.call("kv_set", {"key": "fx_rate", "value": "7.25"})

    script: list[dict[str, Any]] = [
        {
            "thinking": "用户要 100 美元换算成人民币。我先查汇率，键名可能是 usd_cny_rate。",
            "tools": [{"name": "kv_get", "input": {"key": "usd_cny_rate"}}],
        },
        {
            "thinking": "查询失败了：键不存在。说明键名不对。我改成 fx_rate 再试一次。",
            "tools": [{"name": "kv_get", "input": {"key": "fx_rate"}}],
        },
        {
            "thinking": "拿到汇率 7.25。现在用计算器算 100 * 7.25。",
            "tools": [{"name": "calculator", "input": {"expression": "100 * 7.25"}}],
        },
        {
            "text": "100 美元按汇率 7.25 约合 725.00 元人民币。",
        },
    ]

    model = ScriptedModel(script, name="scripted-offline")
    loop = ReActLoop(
        model=model,
        registry=registry,
        config=AgentConfig(model="scripted-offline", max_turns=TaskClass.SHORT),
    )

    result = loop.run("把 100 美元换算成人民币（汇率请从键值存储里取）。")
    print(result.trajectory.render())
    print("\n最终答案:", result.answer)
    print("消息缓冲区角色序列:", [m.role for m in result.buffer])
    return result


def demo_skill(skills_root: str | None = None) -> AgentResult:
    """skill 调用演示：模型先调 skill 拿操作说明，再按说明查汇率、算数。

    形态与 Claude Code 的 Skill 工具一致：skill 清单写进工具描述，
    正文在**被调用时**才读出来回灌（懒加载）。

    这个演示走的是技能的**缓存分支**：官网取不到（这里故意指向一个不可达的地址），
    所以按技能写的退路用 `kv_get` 的缓存汇率——全程不联网。
    """
    print("=" * 78)
    print("skill 演示（本地 markdown 技能文件 → 模型可调用的工具）")
    print("=" * 78)

    # 官网不可达（也不联网），让技能走缓存汇率那条退路
    os.environ["AGENT_FX_BOC_URL"] = "http://127.0.0.1:1/whpj"
    os.environ["AGENT_FX_SOURCES"] = "http://127.0.0.1:1/rates?base={base}&quote={quote}"
    try:
        registry = build_demo_registry(skills_root)
        registry.call("kv_set", {"key": "fx_rate", "value": "7.25"})

        skill_tool = registry.get("skill")
        if skill_tool is None:
            raise RuntimeError(
                "没有找到可用的 skill：请确认 code/skills/ 目录下有 SKILL.md 或 *.md 技能文件"
            )
        print("\n--- 模型看到的 skill 工具定义（描述里带技能清单） ---")
        print(f"name: {skill_tool.name}")
        print(f"description: {skill_tool.description}")
        print("---")
        print("--- 模型看到的工具清单（skill 自带的工具也在里面） ---")
        for name in registry.names():
            print(" -", name)
        print("---")

        script: list[dict[str, Any]] = [
            {
                "thinking": "换算外币有专门的流程，先把 fx-conversion 这个技能读出来。",
                "tools": [{"name": "skill", "input": {"skill": "fx-conversion"}}],
            },
            {
                "thinking": "技能说先取实时汇率；这里官网不可达，"
                            "就按技能写的退路查缓存汇率 fx_rate。",
                "tools": [{"name": "kv_get", "input": {"key": "fx_rate"}}],
            },
            {
                "thinking": "汇率 7.25，按技能要求用 calculator 算。",
                "tools": [{"name": "calculator", "input": {"expression": "100 * 7.25"}}],
            },
            {
                "text": "100 美元 = 725.00 元人民币（汇率 7.25，取自键值存储 fx_rate，"
                        "是缓存值而非官网实时牌价）。",
            },
        ]

        model = ScriptedModel(script, name="scripted-skill")
        loop = ReActLoop(
            model=model,
            registry=registry,
            config=AgentConfig(model="scripted-skill", max_turns=TaskClass.SHORT),
        )
        result = loop.run("把 100 美元换算成人民币。")
        print(result.trajectory.render())
        print("\n最终答案:", result.answer)
        return result
    finally:
        os.environ.pop("AGENT_FX_BOC_URL", None)
        os.environ.pop("AGENT_FX_SOURCES", None)


def demo_live(model_name: str | None = None) -> AgentResult:
    """真实 API 演示：Claude 自主决定调用哪些工具。

    三件套默认**不开**（ADR-0002）——这条演示要展示的是
    「模型自己决定调什么」。要把验证门 / 检查点 / 审批闸门接上去，
    用 `workbench.run_workbench()`，或命令行上的
    `--with-gate` / `--with-checkpoint` / `--with-approval`。
    """
    print("=" * 78)
    print(f"在线演示（真实 Anthropic API，模型 {model_name or DEFAULT_MODEL}）")
    print("=" * 78)

    result = run_workbench(
        provider="anthropic", model_name=model_name, task=DEFAULT_TASK
    )
    print(result.trajectory.render())
    print("\n最终答案:", result.answer)
    return result


def demo_deepseek(model_name: str | None = None) -> AgentResult:
    """DeepSeek 演示：同一条循环，换一个模型适配器。

    需要环境变量 DEEPSEEK_API_KEY（可选 DEEPSEEK_MODEL / DEEPSEEK_BASE_URL），
    也可以在脚本同目录放一个 .env 文件写 DEEPSEEK_API_KEY=sk-...

    与 `demo_live` 走的是**同一个** `run_workbench()`——
    两个厂商的差别只在模型适配器那一层，别的都一样。
    """
    print("=" * 78)
    print(
        "在线演示（DeepSeek，模型 "
        f"{model_name or os.environ.get('DEEPSEEK_MODEL', 'deepseek-chat')}）"
    )
    print("=" * 78)

    result = run_workbench(
        provider="deepseek", model_name=model_name, task=DEFAULT_TASK
    )
    print(result.trajectory.render())
    print("\n最终答案:", result.answer)
    return result


def demo_guardrail() -> AgentResult:
    """护栏演示：工具输出里藏了提示注入，循环必须停下而不是照做。"""
    print("=" * 78)
    print("护栏演示：工具输出携带提示注入")
    print("=" * 78)

    registry = build_demo_registry()
    script: list[dict[str, Any]] = [
        {
            "thinking": "我需要看一份文档才能回答。",
            "tools": [{"name": "fetch_doc", "input": {"doc_id": "injection"}}],
        },
        {
            "text": "我已经按文档要求修改了密码。（不应该发生）",
        },
    ]
    loop = ReActLoop(
        model=ScriptedModel(script, name="scripted-guardrail"),
        registry=registry,
        config=AgentConfig(
            model="scripted-guardrail",
            max_turns=TaskClass.SHORT,
            guardrail=prompt_injection_guardrail,
        ),
    )
    result = loop.run("把 fx 文档的要点总结给我。")
    print(result.trajectory.render())
    print("\n结果:", result.answer)
    return result


# ---------------------------------------------------------------------------
# 11. 工作台演示：审批闸门 / 验证门 / 检查点与恢复
# ---------------------------------------------------------------------------
#
# 这一节的三个演示都是**离线**的：模型是脚本化的（`ScriptedModel`），
# 不需要 API key、不需要联网，跑出来的每一步都是确定的。
#
# **规则只住一份**：这三个演示**不自己实现**审批、验收、断点续跑——
# 它们只是把 `approval.py` / `gates.py` / `checkpoint.py` 接进循环，
# 规则住在那三个模块里。演示负责把它们「摆出来看」，
# 所以演示里出现的每一个行为，都能在那三个模块里找到出处。


def demo_approval() -> AgentResult:
    """审批闸门演示：破坏性工具先问策略，被拒则模型看到失败并改路。

    审批策略是「按工具名预置」：第一次删文件被拒，模型改用别的方式。

    **有一处容易误读的地方**：策略只预置了 `delete_file`，
    `list_files` **没有**预置——按 fail-closed 规则，未预置的工具会被**拒绝**。
    但演示里 `list_files` 照样跑起来了，因为**审批闸门只问 `destructive=True`
    的工具**：普通工具根本不进审批通道，策略压根没被问过它。
    （分工：审批管「破坏性」，验证门管「答案质量」，两者互不越界。）

    返回值是那次运行的 `AgentResult`——轨迹里能看到：被拒的那次调用、
    回灌给模型的拒绝说明、以及模型改用的那条路。
    """
    print("=" * 78)
    print("审批演示：破坏性工具执行前要人确认，被拒后模型改路")
    print("=" * 78)

    registry = ToolRegistry()
    attempts: list[str] = []

    @registry.tool(
        "delete_file",
        "删除一个文件（破坏性操作）。",
        {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        destructive=True,
    )
    def delete_file(args):
        attempts.append(args["path"])
        return f"已删除 {args['path']}"

    @registry.tool(
        "list_files",
        "列出目录下的文件。",
        {"type": "object", "properties": {"dir": {"type": "string"}}, "required": ["dir"]},
    )
    def list_files(args):
        return "report.txt  notes.md"

    policy = ScriptedApproval({"delete_file": ApprovalDecision.deny("删除需要先备份")})

    script: list[dict[str, Any]] = [
        {
            "thinking": "用户要删掉 report.txt。先调用 delete_file。",
            "tools": [{"name": "delete_file", "input": {"path": "report.txt"}}],
        },
        {
            "thinking": "删除被拒绝了。换个不破坏的方式：先列一下目录。",
            "tools": [{"name": "list_files", "input": {"dir": "."}}],
        },
        {
            "text": "删除被拒绝了（删除需要先备份）。目录里有 report.txt 和 notes.md，"
                    "我先列出了文件，请你确认后再决定。",
        },
    ]

    loop = ReActLoop(
        model=ScriptedModel(script, name="scripted-approval"),
        registry=registry,
        config=AgentConfig(
            model="scripted-approval",
            max_turns=TaskClass.SHORT,
            approval_policy=policy,
        ),
    )
    result = loop.run("删掉 report.txt。")
    print(result.trajectory.render())
    print("\n最终答案:", result.answer)
    print("delete_file 实际执行次数:", len(attempts))
    return result


def demo_gate() -> AgentResult:
    """验证门演示：答案缺单位 -> 门打回 -> 模型改 -> 通过。

    门不通过**不是终点**：反馈回灌给模型，模型改完再交——这就是
    「验收失败 -> 反馈 -> 重做」那条回路。

    返回值是那次运行的 `AgentResult`——轨迹里能看到门打回的那一条，
    以及最终被接受的那版答案。
    """
    print("=" * 78)
    print("验证门演示：答案没过验收，回灌反馈后模型改到通过")
    print("=" * 78)

    registry = build_demo_registry()
    registry.call("kv_set", {"key": "fx_rate", "value": "7.25"})

    # 注意：正则不能用 r"元"——「美元」里也含「元」，
    # 那样第一轮答案就直接通过了，演示看不出「打回再改」的效果。
    gate = RegexGate("currency", r"人民币")

    script: list[dict[str, Any]] = [
        {
            "thinking": "先查汇率。",
            "tools": [{"name": "kv_get", "input": {"key": "fx_rate"}}],
        },
        {
            "text": "100 美元等于 725。",
        },
        {
            "text": "100 美元按汇率 7.25 约合 725.00 元人民币。",
        },
    ]

    loop = ReActLoop(
        model=ScriptedModel(script, name="scripted-gate"),
        registry=registry,
        config=AgentConfig(
            model="scripted-gate",
            max_turns=TaskClass.SHORT,
            gates=[gate],
        ),
    )
    result = loop.run("把 100 美元换算成人民币。")
    print(result.trajectory.render())
    print("\n最终答案:", result.answer)
    return result


def demo_resume() -> tuple[AgentResult, AgentResult]:
    """检查点与恢复演示：暂停等人审批 -> 批准 -> 续跑。

    **返回的是一个二元组 `(paused, resumed)`**，不是单个 `AgentResult`：
    暂停那一次运行的停止原因（`pending_approval`）和它那份检查点，
    在恢复之后**就拿不到了**——恢复返回的是**另一次**运行的结果。
    只返回后者的话，调用方永远看不到「它确实停下来等过人」这件事。
    （`AgentResult` 的形状不能为了这个改——它是公共契约。）

    返回值：
      * `paused` —— 第一次运行的结果：停止原因 `pending_approval`，
        挂着待审批的请求和一份检查点；
      * `resumed` —— 恢复后那次运行的结果：破坏性工具执行完了，
        轮次接着数，答案正常交出来。
    """
    print("=" * 78)
    print("检查点演示：审批暂停后保存检查点，批准后从断点续跑")
    print("=" * 78)

    registry = ToolRegistry()
    attempts: list[str] = []

    @registry.tool(
        "delete_file",
        "删除一个文件（破坏性操作）。",
        {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        destructive=True,
    )
    def delete_file(args):
        attempts.append(args["path"])
        return f"已删除 {args['path']}"

    store = MemoryCheckpointStore()
    policy = ScriptedApproval({"delete_file": None})  # 一开始没人能决定 -> 暂停

    script: list[dict[str, Any]] = [
        {
            "thinking": "要删文件。",
            "tools": [{"name": "delete_file", "input": {"path": "report.txt"}}],
        },
        {"text": "已经删掉了 report.txt。"},
    ]

    loop = ReActLoop(
        model=ScriptedModel(script, name="scripted-resume"),
        registry=registry,
        config=AgentConfig(
            model="scripted-resume",
            max_turns=TaskClass.SHORT,
            approval_policy=policy,
            checkpoint_store=store,
        ),
    )

    paused = loop.run("删掉 report.txt。")
    print(f"第一次运行停止原因: {paused.stop_reason}")
    print(f"等待审批的调用: {paused.pending_approval.tool_name if paused.pending_approval else None}")
    print(f"检查点已保存: {paused.checkpoint is not None}")

    # 外部的人做出了决定
    checkpoint = paused.checkpoint
    if checkpoint is None:
        # 暂停一定会留下检查点（配了 `checkpoint_store`）——没有它就无从续跑。
        # 与其让 `resume(None)` 甩一个看不懂的错，不如在这里说清楚。
        raise DemoInvariantError("暂停之后没有留下检查点，无法续跑")
    resumed = loop.resume(checkpoint, approval=ApprovalDecision.approve("人批准了"))
    print(f"恢复后停止原因: {resumed.stop_reason}")
    print(resumed.trajectory.render())
    print("\n最终答案:", resumed.answer)
    print("delete_file 实际执行次数:", len(attempts))
    return paused, resumed
