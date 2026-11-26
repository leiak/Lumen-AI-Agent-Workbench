# ADR-0002：审批闸门默认不拦截 destructive 工具

- 状态：已采纳
- 日期：2026-11-18
- 补充（2026-11-20）：本文「只有当 `AgentConfig.approval_policy` 被配置时才生效」
  一句，由 [ADR-0007](0007-approval-is-run-state-not-recomputed.md) 补充——
  **已经进入审批的运行**，中途策略掉了，不会变成「不审批」。
  本文其余部分（默认不拦截、安全责任在部署方）**不受影响**。

## 背景

[`agent_workbench/tools.py`](../../agent_workbench/tools.py) 里的 `Tool.destructive` 标记位一直存在但没有任何代码消费它。
[`README.md`](../../README.md) 自己写着「本实现给 `Tool` 留了 `destructive` 标记位，
但确认流程本身不在实现范围内」。

实现审批闸门时，必须先决定**默认行为**：`destructive=True` 的工具，
在没配置任何审批策略时应该怎么办？

两个选项：

- **A. 默认拦截（fail-safe）**：默认用 `DenyAll`，必须显式配置才放行。
- **B. 默认不拦截（opt-in）**：默认 `approval_policy is None`，destructive 工具照常执行。

## 决策

采用 **B：默认不拦截**。审批闸门是**显式开启的安全加固**，
只有当 `AgentConfig.approval_policy` 被配置时才生效。

## 理由

**当前行为零变化。** 现有代码库里**没有任何工具**标 `destructive`，
所以无论默认拦截与否，行为都相同。但 API 语义不同：
选 B 时，`approval_policy=None` 明确表示「本部署不做人在环」；
选 A 时，`None` 会让所有 destructive 工具直接失败——对已有用户是破坏性变更。

**与「首次运行即正确」一致。** 这份代码的定位是「读者 clone 下来就能跑」，
README 的承诺是零依赖、零配置、离线可跑。默认拦截会让「跑一下看看」
变成「先配一个审批策略」，与这个定位相悖。

**安全责任应该落在部署方。** 破坏性工具的注册本来就是开发者的决定。
谁在什么场景下运行这个 harness，部署方最清楚；让部署方显式说一句
「我这里要人在环」，比让框架替他猜要准确。
（这与 `web.py` 里 `allow_private` 的处理是同一个哲学：
**放开与否由部署方决定，不由被不可信内容影响的模型决定**。）

**反面意见，以及为什么没有被采纳**：选 A 更安全——
「默认不安全」的框架容易出事。这个顾虑是对的，所以代价要写清楚：
选 B 意味着**忘记配置策略就等于没有人在环**。
缓解手段是文档与默认值提示——`AgentConfig` 的字段注释、`README` 的安全章节，
以及演示 `demo_approval()` 都会明确展示这一点。

## 代价

- 默认配置下 destructive 工具无保护。**缓解**：把 `demo_approval()` 放进
  `--self-test` 与 README 的示例里，让这个能力不可能被完全忽略。
- 读者可能误以为「标了 `destructive` 就自动有人确认」。**缓解**：
  `Tool.destructive` 的注释与 README 都要写明「需要配 `approval_policy` 才生效」。

## 备选方案

- **A. 默认 `DenyAll`**：更安全，但破坏「零配置即可运行」的定位，
  且属于对现有 API 语义的静默变更。
- **C. 全局环境变量开关**（如 `AGENT_REQUIRE_APPROVAL=1`）：
  与 `web.py` 的 `AGENT_FETCH_ALLOW_PRIVATE` 风格一致，可作为**将来**的补充，
  但不适合做主开关——环境变量不可见、不可测试、不随配置对象传递。
  本轮不做。
