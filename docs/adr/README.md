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

设计文档：[`../design/2026-11-18-workbench-upgrade-design.md`](../design/2026-11-18-workbench-upgrade-design.md)
