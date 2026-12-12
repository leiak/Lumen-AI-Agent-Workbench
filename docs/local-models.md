# 用本地 Ollama 的 Qwen3-Coder-30B 跑这个项目

> 这份文档只讲**本地模型**：端点怎么配、模型名怎么写、参数怎么调，
> 以及这个模型在本项目上的**实测脾气**（数据都是真跑出来的）。
> 厂商 API（DeepSeek / Anthropic）的完整用法见 [README.md](../README.md)，
> 本地模型的一般原理见 README 的「用本地模型跑」一节。

本文的实测环境：

| 项 | 值 |
| --- | --- |
| 模型服务 | Ollama，局域网 `http://<host>:11434` |
| 模型 | `modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL`（30.5B，MoE，UD-Q4_K_XL） |
| 服务端窗口 | `OLLAMA_CONTEXT_LENGTH=65536`（`/api/ps` 的 `context_length`） |
| 推理位置 | CPU（`/api/ps` 里 `size_vram: 0`），`runner: llamacpp` |

---

## TL;DR

```bash
# 1. .env 里配好端点（模型名不用写在这儿，见下）
# 2. 跑一遍
python main.py --live \
  --model "modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL" \
  --tools fs --max-turns 14 \
  "分析一下这个项目：有哪些模块、测试覆盖了什么、有哪些可以提升的地方。"
```

三件必须记住的事：

1. **模型名要写全**（带 `modelscope.cn/unsloth/` 前缀）。只写后半段会得到
   `model '...' not found`。
2. **模型名只能用 `--model` 传**。`.env` 里的 `ANTHROPIC_MODEL` 这个项目不读
   （它是留给 Claude Code CLI 的）；不传 `--model` 时用的是默认的 `claude-opus-5`。
3. **shell 里已有的环境变量优先于 `.env`**。终端里留着的
   `ANTHROPIC_BASE_URL` 会悄悄盖掉 `.env` 里写的地址。

---

## 一、服务端准备

### 1.1 拉模型

```bash
ollama pull modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL
```

拉完确认一下**服务端认得的名字**：

```bash
ollama list
# modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL    30.5B
```

`ollama list` 里的名字就是要在 `--model` 里写的名字，一字不差。

### 1.2 窗口在服务端调，不在客户端调

客户端改不动窗口：兼容端点（`/v1/messages`、`/v1/chat/completions`）
**忽略请求里的任何窗口旋钮**（`options.num_ctx`、顶层 `num_ctx` 全无效），
只有服务端的 `OLLAMA_CONTEXT_LENGTH` 管用。

```bash
# 在跑 Ollama 的那台机器上，设完重启服务
OLLAMA_CONTEXT_LENGTH=65536 ollama serve

# 服务端现在用的是多大：
curl http://<host>:11434/api/ps    # 里面的 context_length 就是
```

**注意这个数不是「能装下多少提示词」**：兼容端点把 `num_ctx` 一分为二，
可用的**提示词预算**约等于 `num_ctx / 2`。

实测（本文的环境）：发一个 126000 字的中文提示词过去，服务端报回来的
`input_tokens` 是 **32770**——正好是 `65536 / 2`。

### 1.3 确认它会用工具

```bash
curl -s http://<host>:11434/api/tags | python -c "
import sys,json
for m in json.load(sys.stdin)['models']:
    print(m['name'], m.get('capabilities'))
"
```

`capabilities` 里要有 `tools`——**没有它就驱动不了这个 harness**
（模型只会吐裸 JSON，不会吐 `tool_use` 块）。

本环境实测：

```text
modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL   ['completion', 'tools']
qwen3-coder:30b                                                     ['completion', 'tools']
qwen3:14b                                                           ['completion', 'tools', 'thinking']
qwen2.5:7b-instruct                                                 ['completion', 'tools']
qwen2.5-coder:32b                                                  ['completion', 'tools', 'insert']
```

---

## 二、`.env` 配置

可以直接抄（`.env` 不进版本库，见 `.gitignore`）：

```bash
# ---------------- 端点 ----------------
# 端点不校验凭证，key 随便填
ANTHROPIC_AUTH_TOKEN=ollama
ANTHROPIC_API_KEY=
ANTHROPIC_BASE_URL=http://<host>:11434

# 这个项目**不读** ANTHROPIC_MODEL（那是留给 Claude Code CLI 的）。
# 这里写一份是为了方便你直接用 Claude Code CLI 指过去。
ANTHROPIC_MODEL=modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL

# ---------------- 成本 ----------------
# 本地模型不花钱，价格表里给它记 0（不覆盖的话成本行显示「未知」）。
# **键是模型名，一字不差**：价格表先精确匹配、再按最长前缀匹配，
# 键写短了认不出来。
AGENT_WORKBENCH_PRICES={"modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL": {"input": 0, "output": 0, "cached": 0}}

# ---------------- 三个旋钮 ----------------
# 单次响应预留的输出空间也占上下文窗口。1024 偏紧，长答案写不完会被截断。
AGENT_MAX_TOKENS=2048

# 一次读多少行。40 行太少（分析类任务读两个文件就结束了），
# 120 行是「一轮够看一段代码」的折中。
AGENT_FS_MAX_LINES=120

# 服务端一次能装下多少**提示词** token（不是 num_ctx，兼容端点把它一分为二）。
# 实测 65536 -> 32770，所以填 32768。
# 不填的话 harness **什么都不裁**（宁可多花 token，也不把模型能看见的东西砍掉）。
AGENT_WINDOW_TOKENS=32768
```

---

## 三、三个坑

### 坑 1：模型名要写全

```bash
# 不通：
curl -s http://<host>:11434/v1/messages -d '{"model":"Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL", ...}'
# → {"type":"error","error":{"type":"not_found_error","message":"model 'Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL' not found"}}

# 通：
curl -s http://<host>:11434/v1/messages -d '{"model":"modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL", ...}'
# → {"type":"message","role":"assistant","content":[{"type":"text","text":"Hi there!..."}],...}
```

服务端是按**全名**认模型的，简称认不出来。

### 坑 2：shell 里的环境变量盖掉 `.env`

已存在的环境变量优先于 `.env`（`load_dotenv()` 的规矩）。终端里留着
`ANTHROPIC_BASE_URL`（比如指向别的厂商）时，`.env` 里写的地址**不生效**，
请求会打到别处去：

```text
端点: api.minimaxi.com
⚠ 模型名 'modelscope.cn/unsloth/...' 带 ':标签'（像 Ollama 那样的本地模型写法），
  但端点是公网地址 api.minimaxi.com——本地模型打不上去。
```

harness 会在跑之前就说破这件事。看到这条提示，就去 `unset ANTHROPIC_BASE_URL`
或者把它指回本地端点：

```bash
unset ANTHROPIC_BASE_URL ANTHROPIC_MODEL
# 或者显式指一次（只影响这一条命令）：
ANTHROPIC_BASE_URL=http://<host>:11434 ANTHROPIC_AUTH_TOKEN=ollama python main.py ...
```

### 坑 3：模型名只能用 `--model` 传

`.env` 里写 `ANTHROPIC_MODEL=...` 对这个项目**没有作用**——不传 `--model` 时
用的是默认的 `claude-opus-5`，本地端点上没有这个模型。实测报错：

```text
[turn 1] WARN  ERROR  NotFoundError: Error code: 404 - {'type': 'error',
          'error': {'type': 'not_found_error', 'message': "model 'claude-opus-5' not found"}, ...}
[turn 1] STOP  原因=api_error

[未交付] 停止原因：api_error
        最后一次失败：NotFoundError: ... "model 'claude-opus-5' not found" ...
```

退出码 4。**每次跑都要带 `--model`**（或把它写进你自己的 shell 别名/脚本里）。

---

## 四、命令清单

下面每条都在本环境真跑过。

### 4.1 先跑通一遍

```bash
python main.py --live \
  --model "modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL" \
  --tools fs \
  "用一句话说明什么是复利，不要用任何工具。"
```

实测输出：

```text
[turn 1] THOUGHT    复利是指投资收益再投资，从而实现资金增长的指数级效应。
[turn 1] STOP       原因=completed_no_tool_calls

停止原因: completed_no_tool_calls | 轮次: 1 | 累计 token: 1641（输入 1623 / 输出 18 / 缓存命中 1）| 成本: $0.0000
```

### 4.2 让它读仓库

`--tools fs` 只注册三个**只读**工具（`read_file` / `list_dir` / `grep`），
工具定义占 ≈ 1240 token——本地模型窗口小，少带工具既省窗口也少岔路。

```bash
python main.py --live \
  --model "modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL" \
  --tools fs --max-turns 14 \
  "用 read_file 和 grep 看看 agent_workbench/loop.py 里轮次预算是怎么算的，然后讲清楚"
```

### 4.3 打开验证门（**这个模型强烈建议开**）

见下面「这个模型的脾气」第 2 条：这个模型很容易把「我接下来要做什么」
当成答案交上来。验证门能把它按回去。

```bash
python main.py --live \
  --model "modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL" \
  --tools fs --max-turns 16 \
  --with-gate "行" \
  --with-checkpoint runs/ --run-id qwen3coder-gguf \
  "分析一下这个项目：有哪些模块、测试覆盖了什么、有哪些可以提升的地方。每条结论都要说清楚它依据的是哪个文件的哪一行。"
```

实测轨迹（节选）：

```text
[turn 3] OBSERVE    [ERR] <verification status="failed">
              - 门 regex：答案必须匹配正则 '行'
              请根据上面的问题修改答案后重新作答。
[turn 5] OBSERVE    [ERR] <verification status="failed">
              - 门 regex：答案必须匹配正则 '行'
              请根据上面的问题修改答案后重新作答。
[turn 6] OBSERVE    [ERR] <verification status="failed">
              - 门 regex：答案必须匹配正则 '行'
              请根据上面的问题修改答案后重新作答。
[turn 8] STOP       原因=completed_no_tool_calls

停止原因: completed_no_tool_calls | 轮次: 8 | 累计 token: 40574（输入 38069 / 输出 2505 / 缓存命中 24991）| 成本: $0.0000
```

门连打三次，第 8 轮才交出真正的答案，退出码 0。
检查点落在 `runs/qwen3coder-gguf.json`（70 KB，含完整轨迹与 token 用量）。

### 4.4 检查点与续跑

```bash
# 存一份检查点
python main.py --live --model "..." --with-checkpoint runs/ --run-id job-1 "..."

# 从断点续跑（模型名要原样再给一次——它不在检查点里）
python main.py --live --model "..." --with-checkpoint runs/ --resume-run job-1
```

续跑时 harness 会**核对配置**：换了模型、少了验证门、护栏没了，都会报错退出
（退出码 2）并列出差异。确认要这样续跑就加 `--allow-config-drift`。

### 4.5 审批闸门

`--tools fs` 里**没有破坏性工具**，闸门永远问不到人。要看闸门的效果，
得用 `--tools all`（多带示例工具，其中有破坏性的 `kv_delete`）：

```bash
python main.py --live \
  --model "modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL" \
  --tools all --max-turns 8 \
  --with-approval --with-checkpoint runs/ --run-id qwen-approval \
  "清理任务（已获授权，直接执行，不要再向我确认）：把键值存储里的 fx_rate 这个键删掉。"
```

实测输出（非交互式环境下问不到人，于是**暂停**而不是放行或拒绝）：

```text
[审批] 第 1 轮，模型要调用破坏性工具 kv_delete
  参数：{"key": "fx_rate"}
  说明：从键值存储里**删掉**一个键。这是破坏性操作：删掉就找不回来了。
允许吗？[y/N]
[审批] 没有读到输入 -> 暂停，等人决定。
[turn 1] STOP  原因=pending_approval (等待审批：kv_delete)

[暂停] 停下来等审批：工具 kv_delete（第 1 轮）
[暂停] 检查点已存到 runs/qwen-approval.json
[暂停] 批完之后这样续跑：
  python main.py --live --model modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL --with-checkpoint runs/ --with-approval --resume-run qwen-approval
```

退出码 **3**。把上面那条续跑命令在**终端里**再跑一遍，它会重新提出那次待批的
`kv_delete`，这次能问到人。

顺带一提：`--tools all` 的固定开销是 ≈ 3121 token（12 个工具），
`--tools fs` 是 ≈ 1240 token——**省 ≈ 1881**。窗口小的时候这笔账要算。

### 4.6 在 Python 里用

```python
from agent_workbench import run_workbench

result = run_workbench(
    provider="anthropic",                       # 走 Anthropic 形状的端点
    model_name="modelscope.cn/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:UD-Q4_K_XL",
    task="分析一下这个项目：有哪些模块、测试覆盖了什么。",
    gate_pattern="行",                          # 验证门
    checkpoint_dir="runs/",
    run_id="from-python",
    max_turns=16,
)

print(result.answer)
print(result.stop_reason, result.usage.amount_text())
```

---

## 五、这个模型的脾气（实测）

### 1. 它会吐 `tool_use` 块，能被驱动

带系统提示时，正常返回 `tool_use`：

```json
{"content":[{"type":"tool_use","id":"call_1eydm6nb","name":"read_file","input":{"path":"agent_workbench/config.py"}}],"stop_reason":"tool_use"}
```

**但要注意**：不带系统提示直接 curl 同一个端点时，它会把工具调用吐成**纯文本**
`<tools>{"name": "read_file", ...}</tools>`——那个 harness 解析不出来。
本项目的系统提示里写着「工具调用是唯一的动作形式」，所以走 `main.py` 没问题，
自己另写客户端时记得带上系统提示。

### 2. 它爱把「我接下来要做什么」当成答案

这是本模型最需要防的一招。不带验证门的两次分析类实测里，它都在**第 3 轮**
这样收工：

```text
[turn 3] THOUGHT    让我继续分析项目结构和测试覆盖情况。

                    首先查看项目的主要模块：
[turn 3] STOP       原因=completed_no_tool_calls

最终答案: 让我继续分析项目结构和测试覆盖情况。

          首先查看项目的主要模块：
```

**看起来一切正常**：退出码 0、有「最终答案」、轨迹完整。
但那不是答案，是一句打算。

注意它**不是空答案**——所以 ADR-0037 的「正文为空」检查抓不到它。
能抓住它的是**验证门**：给一条答案里必须出现的正则，它交不上来就会被打回、
继续干活（实测拦了三次）。

**结论：这个模型跑分析类任务，`--with-gate` 不是可选项，是必需的。**

### 3. 慢

CPU 推理，单轮 30–90 秒（差别主要在提示词有多长；后面几轮有前缀缓存，会快一些）。
实测一次 8 轮的分析任务约 6 分钟，一次 1 轮的审批演示约 4 分钟（含模型加载）。
要「多轮」的活，先算好时间。

### 4. 偶发 502

实测有一次在第 3 轮连续失败：

```text
[turn 3] WARN  模型调用失败（第 1/3 次尝试），1.0 秒后重试：ModelServerError: InternalServerError: Error code: 502
[turn 3] WARN  模型调用失败（第 2/3 次尝试），1.9 秒后重试：ModelConnectionError: 连不上 Anthropic
[turn 3] ERROR ModelServerError: InternalServerError: Error code: 502
[turn 3] STOP  原因=api_error
```

事后 `curl /api/ps` 显示模型已被卸载（`models: []`）——像是服务端那边把 runner
换掉或崩了。三个应对：

- `--retry-attempts 5`（默认 3）：给服务端更多恢复时间；
- 重跑一次通常就好了（同一命令再跑，第 3 轮那次就没了）；
- 这是**服务端**的事，改客户端旋钮没用。

### 5. 读文件会被截断——这是设计，不是 bug

`agent_workbench/loop.py` 有 192809 字节。一次读多少行由 `AGENT_FS_MAX_LINES`
决定（默认 800，本文的 `.env` 里设成 120），一次读多少字节由
`AGENT_FS_MAX_BYTES` 决定（默认 64 KB）。所以观测里会看到：

```text
# agent_workbench/loop.py（第 41-80 行，共 3634 行，192809 字节）；这一段有 191206 字节，
# 超过 65536 字节，只读了开头 65465 字节（截断）；超过 120 行，已截断；
# 后面还有 3554 行，用 start_line=81 接着读
```

字节上限限制的是**这一次返回多少**，不是「文件前多少字节」——
大文件照样能一段一段读到末尾。harness 也会在模型**重复读同一段**时
自动从上次停的地方接着给。

### 6. 位置号是它爱编的

实测交付的答案长这样：

```text
- `loop.py`：ReAct循环核心实现（第1行）
- `models.py`：模型接口和实现（第1行）
- `agent_workbench/loop.py:999`：ReActLoop类有2636行，建议拆分
```

带位置的结论它给得出（体检信息里就摆着这些数字），但**位置要自己核**——
每个模块都写「第1行」显然不是它真读到的位置。
真正有价值的是 `loop.py:999` 这种**具体到某一处**的候选（那是 harness 体检
算出来的事实），而不是它给模块加的「第1行」。

---

## 六、参数速查（针对这个模型调过的值）

| 变量 / 参数 | 值 | 为什么 |
| --- | --- | --- |
| `AGENT_WINDOW_TOKENS` | `32768` | 实测服务端提示词预算是 32770（`num_ctx 65536` 的一半） |
| `AGENT_MAX_TOKENS` | `2048` | 1024 太紧，长答案写不完会被截断 |
| `AGENT_FS_MAX_LINES` | `120` | 40 行太少，分析类任务读两个文件就收工 |
| `--tools` | `fs` | 本机/内网端点的默认选择；只带三个只读工具，省 ≈ 1881 token |
| `--max-turns` | `14` ~ `16` | 默认 10 轮不够；这个模型慢，轮次给足 |
| `--with-gate` | 建议开 | 拦「把计划当答案」（见第五节第 2 条） |
| `--retry-attempts` | `5` | 服务端偶发 502（见第五节第 4 条） |

---

## 七、排错

| 现象 | 原因 | 怎么办 |
| --- | --- | --- |
| `model '...' not found` | 模型名写了短名 | 写成全名 `modelscope.cn/unsloth/...` |
| `unknown model 'claude-opus-5'` | 没传 `--model` | 加 `--model "..."` |
| 报「本地模型打不上去」 | shell 里的 `ANTHROPIC_BASE_URL` 盖掉了 `.env` | `unset ANTHROPIC_BASE_URL` |
| 报「连不上 / 502」 | 服务端把 runner 崩了或换掉了 | `--retry-attempts 5`，或重跑 |
| 模型看不见任务，反问「你需要我做什么」 | 服务端把提示词从开头砍了 | 调大服务端的 `OLLAMA_CONTEXT_LENGTH`；确认 `AGENT_WINDOW_TOKENS` 与实测值一致 |
| 答案是一句「我接下来要…」 | 这个模型的习惯 | 开 `--with-gate` |
| 成本行显示「未知」 | 价格表键与模型名对不上 | 键写成 `--model` 传的那个全名 |
| 一轮读不到几行 | `AGENT_FS_MAX_LINES` 太小 | 调大；大文件用 `start_line` 分段读 |

---

## 相关文档

- [README.md](../README.md) —— 总览、厂商 API 的完整用法、本地模型的一般原理
- [ADR-0034](adr/0034-server-side-window-is-not-client-tunable.md) —— 服务端窗口客户端改不了
- [ADR-0039](adr/0039-window-is-declared-not-guessed.md) —— 窗口是**声明**的，不是猜的
- [ADR-0021](adr/0021-read-size-knobs.md) —— 一次读多少行、多少字节
- [ADR-0028](adr/0028-big-file-paging.md) —— 大文件分段读
- [ADR-0037](adr/0037-empty-answer-is-not-a-delivery.md) —— 正文为空不算交付
- [ADR-0016](adr/0016-readonly-fs-tools.md) —— 只读文件工具
