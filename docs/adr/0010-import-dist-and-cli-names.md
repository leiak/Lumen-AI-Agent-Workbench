# ADR-0010：import 名、发行名与命令名的分工

- 状态：已采纳
- 日期：2026-11-25
- 取代：[ADR-0009](0009-project-and-package-name.md) 中「Python 包名」一条

## 背景

一个 Python 项目有**三个**可以被命名、且经常被混为一谈的位置：

| 位置 | 谁在用 | 例子 |
| --- | --- | --- |
| **发行名** | `pip install` | `agent-workbench` |
| **import 名** | `import xxx` | `agent_workbench` |
| **命令名** | 终端里敲 | `agentworkbench` |

PEP 8 要求发行名与 import 名**不能有差异**——但那说的是「一个项目只有一套名字」的
老规矩。今天三者可以分开（本项目就分开了），代价是读者容易混。

真正的问题不是「混」，而是**顶层包目录名必须是唯一的**。

PyPI 上有一个**与本项目无关**的发行版 `agentworkbench`（0.3.10，
定位是「本地优先的 agent 评测/对比 harness」）。它的顶层包也叫 `agentworkbench`。
如果本项目的 import 名也用 `agentworkbench`，两个包同时装进 `site-packages` 时，
`agentworkbench/` 目录会被两边的文件**拼在一起**——一半是本项目的 `loop.py`，
一半是对方的 `cli.py`。此时 `import agentworkbench` 得到的东西既不是本项目，
也不是对方，是个谁都没发布过的混合物。

这不是理论问题：对方的 CLI 叫 `awb`，跟本项目**不冲突**，
所以两个包完全可能因为「看着像同一个领域的东西」被装到同一个环境里。

## 决策

**三个名字各司其职：**

| 位置 | 取值 |
| --- | --- |
| 发行名（PyPI / `pip install`） | `agent-workbench` |
| import 名（`import agent_workbench`） | `agent_workbench` |
| 命令名（终端） | `agentworkbench` |

包目录因此是 [`agent_workbench/`](../../agent_workbench)。

## 理由

**发行名带连字符、import 名带下划线，指向的却是同一个包。**
PyPI 的名字归一化规则把 `-`、`_`、`.` 视为等价：`agent-workbench`、
`agent_workbench`、`agent.workbench` 归一化后都是 `agent-workbench`。
所以 `pip install agent-workbench` 和 `pip install agent_workbench`
**都装到本项目**。这不是将错就错，而是把归一化规则用满——顺带让
import 名成为发行名的规范形式，读者不用记「哪个是哪个」。

**顶层目录名必须留出余地。**
`agent_workbench` 与对方的 `agentworkbench` 是两个不同的目录，可以共存。
这是本 ADR 的核心：它把「两个包同时安装」从「静默损坏」降级为「正常共存」。

**下划线在包名里是被允许的。**
PEP 8 明确说包名应当短、全小写，并且「下划线并不被劝退」。
所以 `agent_workbench` 完全合规。

**命令名不带分隔符。**
终端命令是给人敲的，`agentworkbench` 比 `agent_workbench` 好敲。
它同时满足另一条硬约束：对方的命令叫 `awb`，与本项目不冲突。

## 代价

- **发行名与 import 名不完全一致**（连字符 vs 下划线）。
  缓解：这是 PyPI 归一化规则的结果，两个名字互相可解析，不是笔误。
- **import 名比发行名长 1 个字符**。可忽略。
- **改名是破坏性变更**：任何 `from agentworkbench import ...` 都要改成
  `from agent_workbench import ...`。缓解：本项目从未发布到任何公共索引，
  破坏面为零。
- **文档里三个名字混排**，读者需要一张对照表。
  缓解：README 与本 ADR 都直接给出上表。

## 备选方案

- **import 名沿用 `agentworkbench`**（即 ADR-0009 的原结论）。
  不选的理由：顶层目录与另一个已发布的包重名，共存时会拼坏目录。
  这不是「概率低但后果重」——两个同领域的 harness 出现在同一环境里并不罕见。
- **改用短名 `agentwb`**。
  不选的理由：`awb` 已被对方占用，而短名会让读者对项目失去印象；
  项目的名字本就该读得出是什么。
- **干脆不发 PyPI，只发 GitHub**。
  不选的理由：那只是把问题推迟，不是解决——**import 名是永久的公开 API**，
  越晚改，读者手里的旧代码越多。

## 关联

- ADR-0009：项目名「智能体工作台 / Agent Workbench」本身不变，
  被本 ADR 取代的只是其中「Python 包名」一条。
- ADR-0001：策略注入——本 ADR 不改运行期的任何行为，只改名字。
