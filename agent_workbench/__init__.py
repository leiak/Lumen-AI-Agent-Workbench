"""ReAct 智能体循环 —— 可复用的 Python 实现。

一个 ReAct 智能体循环的可复用实现，拆成几个各管一件事的模块：

    config.py      全局常量、系统提示、`.env` 读取
    messages.py    消息缓冲区 + 厂商 schema 转换层
    tools.py       工具注册表（错误永不抛到循环里）
    trajectory.py  轨迹记录 + OpenTelemetry span
    models.py      模型适配器（Anthropic / DeepSeek / 离线脚本）
    errors.py      模型调用失败的错误分类（可重试 / 不可重试）
    retry.py       模型调用的重试策略（退避 + 抖动）
    loop.py        ReAct 循环、停止条件、轮次预算
    approval.py    人在环审批闸门（破坏性工具先问人）
    gates.py       验证门（交付前的验收）
    checkpoint.py  检查点与恢复（中断可续跑）
    checkpoint_writer.py  检查点后台写入（卡住的存储不阻塞循环）
    run_config.py  运行配置快照与漂移核对（续跑前对一次配置）
    usage.py       token 分账与成本核算（内置价格表）
    skills.py      本地 markdown 技能库 -> 模型可调用的 skill 工具
    fs_tools.py    只读文件工具（read_file / list_dir / grep，限根内）
    web.py         HTTP 抓取 / 汇率获取（harness 层工具，不是 bash）
    workbench.py   示例工具 + 真实模型上的三件套装配
    demo.py        离线演示
    self_test.py   自检

典型用法：

    from agent_workbench import AgentConfig, ReActLoop, ToolRegistry, AnthropicModel

    registry = ToolRegistry()
    registry.tool("echo", "回显输入。", {...})(lambda a: a["text"])

    loop = ReActLoop(model=AnthropicModel(), registry=registry)
    result = loop.run("你好")
"""

from __future__ import annotations

from .approval import (
    ApprovalDecision,
    ApprovalPolicy,
    ApprovalRequest,
    AutoApprove,
    CallbackApproval,
    DenyAll,
    ScriptedApproval,
)
from .checkpoint import (
    Checkpoint,
    CheckpointError,
    CheckpointStore,
    FileCheckpointStore,
    MemoryCheckpointStore,
)
from .checkpoint_writer import BackgroundCheckpointWriter
from .config import DEFAULT_MODEL, SYSTEM_PROMPT, load_dotenv
from .errors import (
    ModelAuthError,
    ModelBadRequestError,
    ModelConnectionError,
    ModelError,
    ModelRateLimitError,
    ModelServerError,
)
from .gates import (
    AlwaysPass,
    CallableGate,
    Gate,
    GateVerdict,
    RegexGate,
    SubprocessGate,
)
from .fs_tools import (
    FsError,
    default_root,
    register_fs_tools,
    resolve_in_root,
)
from .loop import (
    STOP_API_ERROR,
    STOP_CHECKPOINT_INVALID,
    STOP_COMPLETED,
    STOP_FINISH,
    STOP_GATE_FAILED,
    STOP_GUARDRAIL,
    STOP_INVALID_TOOL_USE,
    STOP_MAX_TOKENS,
    STOP_MAX_TURNS,
    STOP_PENDING_APPROVAL,
    STOP_REFUSAL,
    AgentConfig,
    AgentResult,
    ReActLoop,
    TaskClass,
    format_observation,
    prompt_injection_guardrail,
)
from .messages import (
    ROLES,
    ROLE_ASSISTANT,
    ROLE_FINAL,
    ROLE_TOOL,
    ROLE_USER,
    Message,
    MessageBuffer,
    ToolCall,
    ToolResult,
)
from .models import (
    AnthropicModel,
    DeepSeekModel,
    Model,
    ModelRequest,
    ModelResponse,
    ScriptedModel,
)
from .retry import RetryPolicy
from .run_config import ConfigDriftError, ConfigSnapshot
from .skills import (
    Skill,
    SkillLoadError,
    SkillRegistry,
    default_skills_root,
    parse_skill_file,
    register_skill_tool,
)
from .tools import Tool, ToolRegistry, ToolValidationError, validate_schema
from .trajectory import Telemetry, Trajectory, TrajectoryEvent
from .usage import (
    PRICE_AS_OF,
    PRICE_TABLE,
    ModelTokens,
    Price,
    Usage,
    estimate_cost,
    price_for,
)
from .workbench import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_GATE_PATTERN,
    DEFAULT_TASK,
    InteractiveApproval,
    build_demo_registry,
    run_workbench,
)
from .web import (
    FetchError,
    FxSource,
    extract_rate,
    fetch_fx_rate,
    http_get,
    register_web_tools,
)

__all__ = [
    "AgentConfig",
    "AgentResult",
    "AlwaysPass",
    "AnthropicModel",
    "ApprovalDecision",
    "ApprovalPolicy",
    "ApprovalRequest",
    "AutoApprove",
    "BackgroundCheckpointWriter",
    "CallableGate",
    "CallbackApproval",
    "Checkpoint",
    "CheckpointError",
    "CheckpointStore",
    "ConfigDriftError",
    "ConfigSnapshot",
    "DEFAULT_CHECKPOINT_DIR",
    "DEFAULT_GATE_PATTERN",
    "DEFAULT_MODEL",
    "DEFAULT_TASK",
    "DeepSeekModel",
    "DenyAll",
    "FetchError",
    "FileCheckpointStore",
    "FsError",
    "FxSource",
    "Gate",
    "GateVerdict",
    "InteractiveApproval",
    "MemoryCheckpointStore",
    "Message",
    "MessageBuffer",
    "Model",
    "ModelAuthError",
    "ModelBadRequestError",
    "ModelConnectionError",
    "ModelError",
    "ModelRateLimitError",
    "ModelRequest",
    "ModelResponse",
    "ModelServerError",
    "ModelTokens",
    "PRICE_AS_OF",
    "PRICE_TABLE",
    "Price",
    "ROLES",
    "ROLE_ASSISTANT",
    "ROLE_FINAL",
    "ROLE_TOOL",
    "ROLE_USER",
    "ReActLoop",
    "RegexGate",
    "RetryPolicy",
    "STOP_API_ERROR",
    "STOP_CHECKPOINT_INVALID",
    "STOP_COMPLETED",
    "STOP_FINISH",
    "STOP_GATE_FAILED",
    "STOP_GUARDRAIL",
    "STOP_INVALID_TOOL_USE",
    "STOP_MAX_TOKENS",
    "STOP_MAX_TURNS",
    "STOP_PENDING_APPROVAL",
    "STOP_REFUSAL",
    "SYSTEM_PROMPT",
    "ScriptedApproval",
    "ScriptedModel",
    "Skill",
    "SkillLoadError",
    "SkillRegistry",
    "SubprocessGate",
    "TaskClass",
    "Telemetry",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "ToolResult",
    "ToolValidationError",
    "Trajectory",
    "TrajectoryEvent",
    "Usage",
    "build_demo_registry",
    "default_root",
    "default_skills_root",
    "estimate_cost",
    "extract_rate",
    "fetch_fx_rate",
    "format_observation",
    "http_get",
    "load_dotenv",
    "parse_skill_file",
    "price_for",
    "prompt_injection_guardrail",
    "register_fs_tools",
    "register_skill_tool",
    "register_web_tools",
    "resolve_in_root",
    "run_workbench",
    "validate_schema",
]
