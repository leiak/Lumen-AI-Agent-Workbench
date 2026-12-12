# ADR 索引

本仓库的架构决策记录。ADR 一旦写下就**不修改**——要推翻就写新的，
并在旧 ADR 里标注「已被 ADR-XXXX 取代」。

格式参考 Michael Nygard 的 ADR，状态取值：`提议中` / `已采纳` / `已废弃` / `被取代`。

| 编号 | 标题 | 状态 | 日期 |
| --- | --- | --- | --- |
| [0001](0001-strategy-injection-over-event-bus.md) | 用策略注入而不是事件总线扩展循环 | 已采纳 | 2026-11-18 |
| [0002](0002-approval-off-by-default.md) | 审批闸门默认不拦截 destructive 工具 | 已采纳 | 2026-11-18 |
| [0003](0003-fail-closed-on-approval-and-gates.md) | 审批与验证门一律 fail-closed | 已采纳 | 2026-11-18 |
| [0004](0004-self-test-and-pytest-coexist.md) | 自检与 pytest 并存，不做迁移 | 已采纳 | 2026-11-18 |
| [0005](0005-checkpoint-resume-mid-turn.md) | 检查点在轮次中途恢复，不回滚重放 | 已采纳 | 2026-11-19 |
| [0006](0006-terminal-vs-retriable-stop-reasons.md) | 「终态」只认「答案已定」，预算类与故障类停止原因可以续跑 | 已采纳 | 2026-11-20 |
| [0007](0007-approval-is-run-state-not-recomputed.md) | 审批是**运行状态**，不是每次重算的判断 | 已采纳 | 2026-11-20 |
| [0008](0008-checkpoint-trust-level.md) | 检查点的信任级别：形状要验，身份不验 | 已采纳 | 2026-11-20 |
| [0009](0009-project-and-package-name.md) | 项目命名与打包 | 已采纳 | 2026-11-25 |
| [0010](0010-import-dist-and-cli-names.md) | import 名、发行名与命令名的分工 | 已采纳 | 2026-11-25 |
| [0011](0011-cli-modifiers-for-the-three-piece-set.md) | 三件套的命令行修饰符 | 已采纳 | 2026-11-25 |
| [0012](0012-checkpoint-stores-run-config.md) | 检查点存下运行配置，续跑时核对漂移 | 已采纳 | 2026-11-26 |
| [0013](0013-retry-model-calls.md) | 模型调用失败自动重试 | 已采纳 | 2026-11-26 |
| [0014](0014-background-checkpoint-writes.md) | 检查点写入不阻塞循环 | 已采纳 | 2026-11-26 |
| [0015](0015-token-and-cost-accounting.md) | token 与成本核算 | 已采纳 | 2026-11-26 |
| [0016](0016-readonly-fs-tools.md) | 只读文件工具：限根、只读、不可信 | 已采纳 | 2026-12-08 |
| [0017](0017-guardrail-two-tiers.md) | 护栏分两档：工作区文件命中注入只警告 | 已采纳 | 2026-12-08 |
| [0018](0018-task-as-positional-argument.md) | 任务文本也接受位置参数 | 已采纳 | 2026-12-08 |
| [0019](0019-detect-server-side-prompt-truncation.md) | 服务端截断了提示词，要看得见 | 已采纳 | 2026-12-08 |
| [0020](0020-task-reminder-at-the-tail.md) | 任务原文钉在请求的尾巴上 | 已采纳 | 2026-12-08 |
| [0021](0021-read-size-knobs.md) | 一次读多少，由环境变量说了算 | 已采纳 | 2026-12-08 |
| [0022](0022-trim-history-to-measured-capacity.md) | 按服务端实测的容量裁剪历史 | 已采纳 | 2026-12-08 |
| [0023](0023-repeat-pure-calls.md) | 同样的纯调用不重做 | 已采纳 | 2026-12-08 |
| [0024](0024-final-turn-wrap-up.md) | 最后一轮提醒收尾 | 已采纳 | 2026-12-08 |
| [0025](0025-self-calibrating-token-estimate.md) | token 估算自我校准 | 已采纳 | 2026-12-08 |
| [0026](0026-workspace-index.md) | 工作区索引钉在请求的尾巴上 | 已采纳 | 2026-12-08 |
| [0027](0027-small-window-budget.md) | 小窗口的三笔账：端点、固定开销、工具定义 | 已采纳 | 2026-12-08 |
| [0028](0028-big-file-paging.md) | 大文件要能分段读到末尾 | 已采纳 | 2026-12-08 |
| [0029](0029-project-overview-and-grounded-evidence.md) | 项目体检钉在尾巴上，结论要落在读过的代码上 | 已采纳 | 2026-12-08 |
| [0030](0030-module-roster-and-actionable-repeat.md) | 模块清单钉在尾巴上，重复的回执要能照做 | 已采纳 | 2026-12-08 |
| [0031](0031-overview-lists-non-source-files.md) | 概览要认得「除源码外还有什么」 | 已采纳 | 2026-12-08 |
| [0032](0032-refuse-to-read-credential-files.md) | 凭证文件不给内容 | 已采纳 | 2026-12-08 |
| [0033](0033-continue-reading-where-it-left-off.md) | 想要「更多行」就接着给，别把开头再给一遍 | 已采纳 | 2026-12-08 |
| [0034](0034-server-side-window-is-not-client-tunable.md) | 窗口由服务端定死，客户端的旋钮都是摆设 | 已采纳 | 2026-12-09 |
| [0035](0035-located-improvement-candidates.md) | 建议要带位置——候选由 harness 查出来 | 已采纳 | 2026-12-09 |
| [0036](0036-audit-model-suggestions-before-adopting.md) | 模型给的建议清单要逐条核实——照单全收会造出假改进 | 已采纳 | 2026-12-09 |
| [0037](0037-empty-answer-is-not-a-delivery.md) | 正文为空不算交付 | 已采纳 | 2026-12-09 |
| [0038](0038-check-every-request-not-just-the-first.md) | 每一次实际发出的请求都要过 SSRF 校验 | 已采纳 | 2026-12-09 |
| [0039](0039-window-is-declared-not-guessed.md) | 窗口要么声明，要么不猜 | 已采纳 | 2026-12-10 |
| [0040](0040-offline-script-model-is-not-a-server.md) | 离线脚本模型不是服务端，不参与窗口推断 | 已采纳 | 2026-12-12 |

设计文档：[`../design/2026-11-18-workbench-upgrade-design.md`](../design/2026-11-18-workbench-upgrade-design.md)
