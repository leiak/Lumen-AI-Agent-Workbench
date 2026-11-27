# 智能体工作台 · Agent Workbench

[![CI](https://github.com/leiak/Lumen-AI-Agent-Workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/leiak/Lumen-AI-Agent-Workbench/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> 可中断、可验证、人在环的最小智能体工作台。

## 用 DeepSeek 跑（完整用法）

需要 `DEEPSEEK_API_KEY`（放 `.env` 或环境变量里）。下面这些命令都对着**真实
DeepSeek API** 跑过（2026-11-27 实测，退出码如注释所述）。

```bash
# 跑一次看看：默认任务是「把 100 美元换算成人民币」
python main.py --deepseek

# 换一条任务
python main.py --deepseek --prompt "用一句话说明什么是复利，不要用任何工具。"

# 换个模型
python main.py --deepseek --model deepseek-reasoner

# 答案必须含「人民币」才算交付（过不了就把反馈回灌给模型，让它改到过）
python main.py --deepseek --with-gate

# 答案必须含某个词才算交付（自己给正则）
python main.py --deepseek --prompt "用一句话说明什么是复利，不要用任何工具。" --with-gate 复利

# 每轮存一份检查点（文件名 = run_id）
python main.py --deepseek --with-checkpoint --run-id v-default

# 换个检查点目录
python main.py --deepseek --with-checkpoint runs/verify/sub --run-id v-dir

# 破坏性工具执行前在终端里问人（管道里问不到人，只会暂停）
python main.py --deepseek --prompt "清理任务（已获授权，直接执行，不要再向我确认）：把键值存储里的 fx_rate 这个键删掉。" --with-approval --with-checkpoint runs/verify --run-id v-approval

# 暂停之后从断点续跑（批的是原来那次调用，不是让模型重新生成一次）
python main.py --deepseek --with-approval --with-checkpoint runs/verify --resume-run v-approval

# 续跑时换了模型 → 报错退出（退出码 2），并列出差异
python main.py --deepseek --with-checkpoint runs/verify --resume-run v-approval --model deepseek-reasoner

# 确认要这样续跑就加 --allow-config-drift（痕迹会留在轨迹里）
python main.py --deepseek --with-checkpoint runs/verify --resume-run v-approval --model deepseek-reasoner --allow-config-drift

# 模型调用失败最多试几次（默认 3；1 = 不重试）
python main.py --deepseek --retry-attempts 5

# 三件套一起开：验证门 + 检查点 + 审批闸门
python main.py --deepseek --prompt "清理任务（已获授权，直接执行，不要再向我确认）：把键值存储里的 fx_rate 这个键删掉。" --with-gate --with-checkpoint runs/ --run-id job-all --with-approval

# 换成 Anthropic：把 --deepseek 换成 --live，修饰符一个字不用改
python main.py --live --with-gate --with-checkpoint runs/ --run-id job-42
```

| 修饰符 | 作用 |
| --- | --- |
| `--prompt TEXT` | 任务文本（默认是那条汇率换算任务） |
| `--with-gate [PATTERN]` | 打开验证门：答案必须匹配 PATTERN（默认「人民币」） |
| `--with-checkpoint [DIR]` | 打开检查点：每轮落盘到 DIR（默认 `runs/`） |
| `--with-approval` | 打开审批闸门：破坏性工具在终端里问人 |
| `--run-id ID` | 运行标识 = 检查点的文件名（默认 `run`） |
| `--resume-run ID` | 从检查点续跑某次运行 |
| `--allow-config-drift` | 续跑时跳过配置漂移核对（确认要换模型/换门时才加，必须配 `--resume-run`） |
| `--sync-checkpoint` | 检查点同步写盘（默认后台写：卡住的存储不会卡住循环） |
| `--retry-attempts N` | 模型调用失败最多试几次（默认 3；`1` = 不重试） |

| 退出码 | 含义 |
| --- | --- |
| 0 | 交付了答案 |
| 1 | 内部不变式被破坏 |
| 2 | 配置问题（缺 key / 参数用错 / 续跑时配置漂移） |
| 3 | 暂停等人审批（检查点已存，用 `--resume-run` 续跑） |
| 4 | 跑完了但没交付答案（门没过 / 轮次耗尽 / API 报错） |

**输出**是一条轨迹：`[turn N] THOUGHT / ACTION / OBSERVE`，看得见模型每一步干了什么。
最后一行是这个运行的账：

```
停止原因: completed_no_tool_calls | 轮次: 4 | 累计 token: 640（输入 480 / 输出 160）| 成本: $0.0002（价格快照 2026-11-26）
[成本] $0.0002（价格快照 2026-11-26）
```

**模型调用失败会自动重试**（默认最多 3 次，只重试限流 / 5xx / 超时 / 连不上；
key 写错了、请求写错了这类**不重试**）。每次失败都在轨迹里留一条 warning。

**续跑时会核对配置**：换了模型、少了验证门、护栏没了——报错退出并列出差异，
确认要这样续跑就加 `--allow-config-drift`。（调大 `max_turns` 这类**预算**不算漂移。）

**检查点**（`runs/<run_id>.json`）里存着这次运行的完整轨迹、
`gate_attempts`（门打回了多少次）、**运行配置快照**和 **token 用量**，可以直接打开复盘。

**在 Python 里用**：`from agent_workbench import run_workbench`，
参数和命令行一样（见 `agent_workbench/workbench.py`）。

> `.env` 里还可以写 `DEEPSEEK_MODEL`（默认模型）、`DEEPSEEK_BASE_URL`（接口地址），
> 完整列表见 [`.env.example`](.env.example)。
>
> **价格表**内置了一份带日期的快照（2026-11-26）。
> 厂商调了价，或者你用的模型不在表里，用 `AGENT_WORKBENCH_PRICES` 覆盖
> （JSON，如 `{"deepseek-chat": {"input": 2.0, "output": 8.0}}`，美元 / 100 万 token）。
> **算不出价格时输出的是「未知」而不是 `$0`**——报 0 会被读成「这次免费」。
>
> 修饰符只对 `--live` / `--deepseek` 有意义，单独给会报错退出（退出码 2）——
> 静默忽略修饰符 = 「用户以为开上了验证门，其实没开」。
>
> `runs/` 在 `.gitignore` 里——检查点是本地产物，不进版本库，随时可以删。

---

## 安装与运行

```bash
git clone https://github.com/leiak/Lumen-AI-Agent-Workbench.git
cd Lumen-AI-Agent-Workbench

python main.py              # 离线演示：确定性脚本模型，无需 API key、不联网
python main.py --self-test  # 零依赖自检：77 项，验停止条件、错误回灌、厂商形状
python -m pytest            # 完整测试套件：485 条
```

演示开关（一次只给一个，给两个会直接报错退出）：

```bash
python main.py --approval   # 破坏性工具先问人，被拒后模型改路
python main.py --gate       # 答案没过验收，回灌反馈后模型改到通过
python main.py --resume     # 暂停等人审批 → 批准 → 从断点续跑
python main.py --skill      # 本地 markdown 技能文件 → 模型可调用的工具
python main.py --fetch      # 抓取演示：skill 去官网取实时汇率
python main.py --live       # 真 Anthropic API（要 ANTHROPIC_API_KEY）
python main.py --deepseek   # 真 DeepSeek API（要 DEEPSEEK_API_KEY）
```

### 真实模型上跑三件套

上面的演示开关都是**离线**的（脚本模型，每一步都是确定的）。
要拿真实模型跑「验证门 + 检查点 + 审批闸门」，看上面的
「用 DeepSeek 跑（完整用法）」——那里有全部命令、修饰符和退出码。

也可以装成命令行工具：

```bash
pip install "git+https://github.com/leiak/Lumen-AI-Agent-Workbench.git"
agentworkbench --help
```

> **Windows 中文乱码**：`main.py` 已自动把标准输出切到 UTF-8。
> 若用的是老 `cmd.exe`（GBK 代码页），先执行一次 `chcp 65001` 即可。
