"""ReAct 智能体循环 —— 命令行入口。

实现全部在 `agent_workbench/` 包里，本文件只负责转发命令行参数：

    python main.py              # 离线演示（确定性，无需 API key）
    python main.py --live       # 调用真实 Anthropic API（claude-opus-5）
    python main.py --deepseek   # 调用真实 DeepSeek API（OpenAI 兼容，需 DEEPSEEK_API_KEY）
    python main.py --self-test  # 自检：逐条验证停止条件与错误回灌路径

真实模型上跑三件套（验证门 / 检查点 / 审批闸门）：

    python main.py --deepseek --with-gate --with-checkpoint runs/ --run-id job-42
    python main.py --deepseek --with-approval --with-checkpoint runs/ --run-id job-42
    python main.py --deepseek --with-approval --with-checkpoint runs/ --resume-run job-42

用 DeepSeek 跑（三种任选其一）：

    # 1) 环境变量（PowerShell）
    $env:DEEPSEEK_API_KEY = "sk-..."; python main.py --deepseek
    # 2) .env 文件（脚本同目录，不用每次设环境变量）
    #    DEEPSEEK_API_KEY=sk-...
    python main.py --deepseek
    # 3) 换模型
    python main.py --deepseek --model deepseek-reasoner

也可以 `python -m agent_workbench`（等价）。
"""

from __future__ import annotations

import sys

from agent_workbench.cli import main

# Windows 控制台默认是 GBK 代码页，中文输出会乱码或直接抛 UnicodeEncodeError。
# 把标准输出/错误切到 UTF-8——这一步解决的是 Python 侧的编码，
# 不改变控制台代码页本身：老 cmd.exe 仍需先 `chcp 65001`。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    except (AttributeError, OSError, ValueError):
        # 被重定向成文件、或者对象不支持 reconfigure——都不是致命问题。
        pass


if __name__ == "__main__":
    sys.exit(main())
