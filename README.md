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

# 任务文本也可以写成位置参数（更短，两个入口等价，不能同时给）
python main.py --deepseek "用一句话说明什么是复利，不要用任何工具。"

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
| `--prompt TEXT` | 任务文本（默认是那条汇率换算任务；也可以直接写位置参数 `main.py --live "任务"`） |
| `--with-gate [PATTERN]` | 打开验证门：答案必须匹配 PATTERN（默认「人民币」） |
| `--with-checkpoint [DIR]` | 打开检查点：每轮落盘到 DIR（默认 `runs/`） |
| `--with-approval` | 打开审批闸门：破坏性工具在终端里问人 |
| `--run-id ID` | 运行标识 = 检查点的文件名（默认 `run`） |
| `--resume-run ID` | 从检查点续跑某次运行 |
| `--allow-config-drift` | 续跑时跳过配置漂移核对（确认要换模型/换门时才加，必须配 `--resume-run`） |
| `--sync-checkpoint` | 检查点同步写盘（默认后台写：卡住的存储不会卡住循环） |
| `--retry-attempts N` | 模型调用失败最多试几次（默认 3；`1` = 不重试） |
| `--tools {auto,all,fs}` | 带哪些工具（默认 `auto`：公网端点带全套，本机/内网端点只带三个文件工具） |

| 退出码 | 含义 |
| --- | --- |
| 0 | 交付了答案 |
| 1 | 内部不变式被破坏 |
| 2 | 配置问题（缺 key / 参数用错 / 续跑时配置漂移） |
| 3 | 暂停等人审批（检查点已存，用 `--resume-run` 续跑） |
| 4 | 跑完了但没交付答案（门没过 / 轮次耗尽 / API 报错 / 模型只交出了思维链、正文是空的） |

### agent 能看见工作区里的文件

在线运行（`--live` / `--deepseek`）默认带上三个**只读**文件工具：

| 工具 | 作用 |
| --- | --- |
| `read_file` | 读文本文件，返回带行号的正文（`start_line` / `end_line` 分段读；表头里的「共 N 行」是**整个文件**的行数） |
| `list_dir` | 列目录条目 |
| `grep` | 按正则搜内容，返回 `路径:行号: 内容` |

所以「看看这个项目」这类任务是能真做的——不是让模型凭空说：

```bash
python main.py --live --prompt "用 read_file 和 grep 看看 agent_workbench/loop.py 里轮次预算是怎么算的，然后讲清楚"
```

可读范围**限死在一个根目录内**（默认当前工作目录，`AGENT_FS_ROOT` 可改）：
`..` 越界、绝对路径指到别处、软链接指向别处，一律拒绝。
文件内容按**不可信数据**处理——它可能夹带「忽略之前的指令」。
只有读，没有写、没有删、没有执行（见 [ADR-0016](docs/adr/0016-readonly-fs-tools.md)）。

**凭证文件不给内容**：`.env`、`.env.*`、私钥（`.pem` / `.key` / `.p12`…）、
`id_rsa`、`credentials` 这些**读不到内容**——`read_file` 直接报错，
`grep` 跳过并计入「跳过了 N 个」。
`.env` 里常有真实的 API key，而模型读一次，它就进了观测、进了轨迹、
进了 `runs/*.json` 检查点（见 [ADR-0032](docs/adr/0032-refuse-to-read-credential-files.md)）。
`.env.example` 照常可读——它是**进版本库的模板**，只有变量名没有值。

**命中注入护栏时，文件工具只警告、不停机**（抓来的网页等第三方内容仍然停机）。
原因很实在：仓库自己的文档与源码里合法地引用着注入样例——
「怎么防注入」这件事本身长得就像注入，硬停会让「分析这个项目」根本跑不完。
警告照常进观测、进轨迹（模型看得见），内容照旧标成不可信。
想收紧：`AGENT_FS_GUARDRAIL=stop`（见 [ADR-0017](docs/adr/0017-guardrail-two-tiers.md)）。

**输出**是一条轨迹：`[turn N] THOUGHT / ACTION / OBSERVE`，看得见模型每一步干了什么。
最后一行是这个运行的账：

```text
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

### 用本地模型跑

`--live` 走的是 Anthropic Messages API。任何**兼容这个形状**的服务都能顶上——
本机自建（Ollama、vLLM、llama.cpp…）只要暴露 `/v1/messages` 就行：

```bash
# .env 里（端点不校验凭证，key 随便填）
ANTHROPIC_AUTH_TOKEN=ollama
ANTHROPIC_API_KEY=
ANTHROPIC_BASE_URL=http://127.0.0.1:11434

# 模型名用 --model 传
python main.py --live --model qwen3-coder:30b "分析一下这个项目，都有哪些可以提升的地方"
```

用 Ollama 跑一个具体模型（端点怎么配、这个模型实测下来什么脾气、怎么排错）
的完整笔记见 [`docs/local-models.md`](docs/local-models.md)。

#### 启动时会印出这几件事

跑之前，先看清楚这次**到底在跟谁说话**、**要带多少东西**：

```text
端点: 127.0.0.1
固定开销：系统提示 + 3 个工具的定义 ≈ 1215 token（每次请求都带，不产出内容）
提示词预算：未声明（harness 不猜：窗口不够时不裁历史、不瘦身工具定义；要让它裁，设 AGENT_WINDOW_TOKENS）
工具：fs（本机/内网的端点，窗口通常只有 4096，只带文件工具；--tools all / fs 可以改）
```

- **端点**：`ANTHROPIC_BASE_URL` 决定它，而**环境变量优先于 `.env`**
  ——shell 里留着的地址会悄悄盖掉 `.env` 里写的那个。
  模型名带 `:标签`（本地模型那写法）而端点却是公网地址时，
  harness 会在启动前说破：「本地模型打不上去」。
  报「这个端点上没有这个模型」时，它也会把实际打到的地址写出来。
- **固定开销**：每次请求都要带、却不产出内容的那部分。
  12 个工具的完整定义 ≈ 2650 token——在 4096 的窗口里就是一半。
- **提示词预算**：服务端一次能装下多少**提示词** token。
  这个数**只有服务端知道**，而它不会主动说——harness 也不猜
  （猜错时会反过来害它，见 [ADR-0039](docs/adr/0039-window-is-declared-not-guessed.md)）。
  设了 `AGENT_WINDOW_TOKENS` 就照它办；没设就**什么都不裁**。
- **工具**：`--tools auto`（默认）按端点选：公网端点带全套，
  本机/内网端点只带三个文件工具（≈ 1215 token，省 ≈ 1900）。
  `--tools all` / `--tools fs` 随时推翻它。

#### 窗口小的时候，任务会被「吃掉」——这是最常踩的坑

本地模型的窗口常常只有 4096 token。而提示词超了窗口之后，
Ollama 这类服务会**先整条丢掉最老的那几轮对话**（保尾）——
被丢掉的正是**你的任务文本**（它是第一条消息）。
于是模型看不见任务，只会反问「你需要我做什么」；
**从外面看一切都正常**：工具调了、答案出了、退出码是 0。

（工具定义与系统提示**不在被丢的范围里**——它们不是消息。
但有一种情况更隐蔽：**最后一条消息自己就装不下**时，
服务端会切整条渲染结果的尾巴，**工具定义被一起切掉**——
于是模型从「调工具」退化成「直接说话」，
给出一个像模像样、其实没读代码的答案。
见 [ADR-0034](docs/adr/0034-server-side-window-is-not-client-tunable.md)。）

harness 现在做十八件事（细节见 ADR-0019 ~ 0040）：

| 做什么 | 为什么 |
| --- | --- |
| **说破**：轨迹里一条 `WARN`「服务端把提示词截断了……」 | 这类失败没有错误码，只能由 harness 点破。**只认硬证据**：服务端报回来的 token 数停住不涨（而我们发过去的更大了），或者差到估算值的四分之一以下 |
| **把任务原文钉在请求的尾巴上**（外加「已经做过什么」） | 砍的是开头，尾巴上的活得下来 |
| **把「工作区索引」也钉在尾巴上** | 「这里有哪些文件」也是被砍的第一批——没有它，模型会凭空说「项目里没有测试文件」 |
| **把「项目体检」也钉在尾巴上** | harness 自己扫一遍工作区：多少源码、最大的几个文件、每个文件里最大的顶层定义。第一轮就有地图，模型不用花三四轮 `list_dir` 去摸 |
| **体检里带「模块清单」和「其它」** | 概览只数 `.py` 的话，`config.py`、`pyproject.toml`、`.github/workflows/ci.yml` 对模型是**不存在**的——于是它说「未见 CI/CD 流程」「未见配置管理」 |
| **体检里带「可改进点候选」，每条都带位置** | 没有证据时模型只能给「建议优化性能」「建议遵循 PEP8」这种没落点的话。候选把「哪里、哪一行」摆出来，它才能写「`loop.py:999` 的 `ReActLoop` 类有 2636 行，建议拆分」 |
| **体检里带「测试里提到过的模块」** | 候选是**负面**证据（「哪里可能有问题」），模型照样能凭它推断别的模块「大概也没测」——实测它说过「未看到对 `ReActLoop` 的单元测试」，而 20 个测试文件都提到了它。得把**有测试的模块列出来**，正面证据才掐得住这种断言（措辞是「提到过」不是「覆盖」——测试里引用过，不等于每个函数都有测试）。尾巴上还会**点名**这份清单，免得模型看着证据还写成「未在测试中体现」 |
| **grep 的摘要留定义名**（`a.py`→`ApprovalRequest`） | 留文件名留不住结论。实测踩过：模型自己 grep 出 `class ModelError`，下结论时那段观测已经被砍了，于是断言「errors.py 里没有异常类型」 |
| **说清「你读过哪些文件」** | 模型幻觉最常见的形态不是编事实，而是**对没打开过的文件下断言** |
| **重复时点名下一个该读哪个** | 「换个材料看」没有可执行性——直接给文件名，把一次推理降成一次照做 |
| **重复读文件时，回执第一句就给出下一行号** | 埋在一行两百字说明里的「用 `start_line=41` 接着读」，模型看不见——它于是用同样的参数再读一遍，每次都只拿到开头 |
| **想要「更多行」就自动接着给** | 模型写 `read_file(loop.py, start_line=1, end_line=100)` 是「我还要这个文件」的意思——harness 记得它读到哪一行，就从那儿接着给，不把开头再塞一遍 |
| **按提示词预算裁剪历史** | 装得下，模型才看得见自己做过什么。预算**要么声明（`AGENT_WINDOW_TOKENS`）、要么不裁**——harness 不猜（见最后一行的说明） |
| **同样的纯调用不重做** | 重复的内容会把窗口占满，模型原地打转 |
| **窗口紧的时候把工具定义瘦身** | 工具定义是纯开销：它不产出内容，却先占掉一半窗口。**工具不删、参数不删**，只把说明砍到第一句 |
| **窗口要么声明，要么不猜** | 服务端能装下多少提示词，**只有服务端知道**，而它不会主动说。harness 以前靠猜（拿「装下过多大」当窗口、拿估算值跟服务端报回来的数比），两种猜法都会**反过来害它**：在一台窗口充裕的机器上裁历史、瘦身工具，还叫用户去调大一个本来就够大的窗口。现在不填 `AGENT_WINDOW_TOKENS` 就**什么都不裁**（宁可多花 token，也不把模型能看见的东西砍掉）；截断只认硬证据（服务端报回来的数停住不涨，而我们发过去的更大了；或者差到估算值的四分之一以下），**宁可漏报，不可误报**（见 [ADR-0039](docs/adr/0039-window-is-declared-not-guessed.md)） |
| **正文为空不算交付** | 主停止条件是「这一轮没有工具调用」，它默认「没有工具调用 = 有答案」。会推理的模型最后一轮可能只交出思维链、正文是空的——从外面看是「跑完了、答案出了」，其实**答案是空的**。现在先问它一次「把答案写成正文」，问过还不交就**如实说没交出来**（停止原因 `empty_answer`，终端报「未交付」，退出码 4） |
| **每一次实际发出的请求都过 SSRF 校验** | 抓取工具原来只校验**入口地址**，而 urllib 默认会跟随 30x——模型给一个公网地址、让它 302 到云元数据接口，防护就被一个跳转绕过去了。现在**重定向的目标也要重新校验** |

但**根子在服务端的窗口**——harness 改不了它：

```bash
# 在跑 Ollama 的那台机器上，设完重启服务
OLLAMA_CONTEXT_LENGTH=32768 ollama serve
```

实测（Ollama 0.40.21）：兼容端点（`/v1/messages`、`/v1/chat/completions`）
**忽略**请求里的任何上下文设置（`options.num_ctx`、顶层 `num_ctx` 都无效），
只有服务端的 `OLLAMA_CONTEXT_LENGTH` 管用；原生端点 `/api/chat` 才认
`options.num_ctx`。服务端现在用的是多大，查得到：

```bash
curl http://<host>:11434/api/ps    # 里面的 context_length 就是
```

**注意这个数不是「能装下多少提示词」**：兼容端点把 `num_ctx` 一分为二，
**可用的提示词预算约等于 `num_ctx / 2`**（实测 4096 → 约 2050，
32768 → 约 16384，65536 → 约 32770）。
把 `context_length` 原样填给 harness，harness 会以为自己有双倍余量。

#### 窗口小的时候怎么配

```bash
# .env 里（一次调好，之后不用管）
AGENT_MAX_TOKENS=1024        # 预留的输出空间也占窗口（默认 16000）
AGENT_FS_MAX_LINES=40        # 一次读多少行（默认 800）
AGENT_WINDOW_TOKENS=2048     # 服务端一次能装下多少**提示词** token（见下）

# 命令行：只带文件工具（省窗口）+ 给足轮次
python main.py --live --model qwen3-coder:30b --tools fs --max-turns 14 \
  "分析一下这个项目，都有哪些可以提升的地方"
```

- `--tools fs`：只注册 `read_file` / `list_dir` / `grep`。
  工具定义也占窗口，把用不上的撤掉既省窗口也少岔路。
  （默认的 `--tools auto` 在本机/内网端点上已经等价于 `fs`。）
- `--max-turns`：轮次上限（默认 10）。**分析类任务 10 轮会在半路上停住**——
  停下来的样子是「答案还是空的」（见 ADR-0024：最后一轮会提醒模型收尾）。
- `AGENT_FS_MAX_LINES`：一次读多少行。窗口小的时候要调小——
  一次读满 800 行就是 5000 token，一回就把窗口顶满了。
- `AGENT_WINDOW_TOKENS`：**服务端一次能装下多少提示词 token**——
  不是 `num_ctx`（见上面那个「一半」）。填了它，harness 才知道
  什么时候该裁历史、什么时候该瘦身工具定义；
  **不填它就不裁**（宁可多花 token，也不把模型能看见的东西砍掉）。
  怎么量：发一个远超窗口的提示词，看服务端处理了多少（见
  [ADR-0039](docs/adr/0039-window-is-declared-not-guessed.md)）。

**大文件能分段读到末尾**：`read_file` 的字节预算限制的是
**这一次返回多少**，不是「文件前多少字节」。
表头里的「共 N 行」是**整个文件**的行数，
读完一段会告诉你下一段从第几行开始——
所以一个几百 KB 的源码文件也能一行一行看完
（见 [ADR-0028](docs/adr/0028-big-file-paging.md)）。

#### 模型只交出了思维链、正文是空的

会推理的模型（把内容放进 `thinking` 的那种）最后一轮可能**只交出思维链**，
正文是空的。从外面看是「跑完了、答案出了、退出码 0」，其实**答案是空的**——
这种失败最难查。

harness 现在会**先问它一次**「把答案**写成正文**交出来」，还有轮次就再跑一轮；
问过还不交，就**如实说没交出来**：停止原因 `empty_answer`，终端报「未交付」，
退出码 4（见 [ADR-0037](docs/adr/0037-empty-answer-is-not-a-delivery.md)）。

#### 让答案落在真实代码上

窗口小，模型的工作记忆只剩**两三条观测**——
早先读到的代码，到它下结论时已经被服务端砍掉了。
于是它会说出「建议拆分子模块、增加日志记录」这种**对这个仓库是错的**话
（它已经有 `telemetry`、有分层的 `errors.py`、有 ADR 索引）。

harness 的做法是：**把证据算出来钉在尾巴上，而不是指望模型记住。**

| 钉在尾巴上的 | 内容 |
| --- | --- |
| 项目体检 | 源码与测试各多少文件多少行、最大的几个**源码**文件、每个文件里**最大的顶层定义**有多大（判断「该不该拆」靠的是后者，不是文件总行数） |
| 模块清单 | 一串模块名（`approval`、`config`、`trajectory`…）。少了它，模型会说出「未见集中化的配置管理机制」——而 `config.py` 明明在 |
| 其它 | 非源码但重要的东西：`README.md`、`pyproject.toml`、`.github/workflows/ci.yml`、`docs（42 个文件）`。少了它，模型会说「未见 CI/CD 流程」 |
| 工作区索引 | 读过哪些文件、搜过哪些模式；grep 的摘要带**定义名**（`approval.py`→`ApprovalRequest`） |
| 你实际读过的文件 | 提醒模型：没读过的文件不要断言它里面有什么或没有什么 |
| 可改进点候选 | 每条都带位置：`loop.py:999 ReActLoop 类 2633 行`、`skills.py（390 行）测试里没有提到过`、`x.py:42 裸 except`。**只是事实**，怎么办交给模型 |
| 测试里提到过的模块 | 一串**有正面证据**的模块名（`loop`、`fs_tools`、`cli`、`web`…）。少了它，模型会对着**没问题的模块**下断言（「未看到 `ReActLoop` 的单元测试」——实际 20 个测试文件都提到它） |

读文件时还有一句**文件体检**：
「这个文件整体：21 个顶层符号；最大的顶层类 ReActLoop 有 2633 行；except 19 处。」
——模型只看得见几十行正文，**整个文件**什么样由 harness 替它数
（见 [ADR-0029](docs/adr/0029-project-overview-and-grounded-evidence.md)、
[ADR-0030](docs/adr/0030-module-roster-and-actionable-repeat.md)、
[ADR-0031](docs/adr/0031-overview-lists-non-source-files.md)、
[ADR-0033](docs/adr/0033-continue-reading-where-it-left-off.md)、
[ADR-0035](docs/adr/0035-located-improvement-candidates.md)、
[ADR-0036](docs/adr/0036-audit-model-suggestions-before-adopting.md)）。

- **工具调用格式**：模型得真的会吐 `tool_use` 块。
  只会吐裸 JSON 的模型驱动不了这个 harness（也驱动不了 Claude Code）。
  选模型时先拿一条简单任务试一把。

**本地模型记 0 成本**：价格表里没有它，成本行会显示「未知」；
用 `AGENT_WORKBENCH_PRICES` 覆盖（JSON，键是模型名）。

---

## 安装与运行

```bash
git clone https://github.com/leiak/Lumen-AI-Agent-Workbench.git
cd Lumen-AI-Agent-Workbench

python main.py              # 离线演示：确定性脚本模型，无需 API key、不联网
python main.py --self-test  # 零依赖自检：121 项，验停止条件、错误回灌、厂商形状
python -m pytest            # 完整测试套件：711 条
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
