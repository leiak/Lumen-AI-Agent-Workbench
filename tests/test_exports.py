"""包级导出：新能力要能从 `agent_workbench` 直接 import。"""

import agent_workbench


def test_new_symbols_are_exported():
    """**全部**新导出都要在（不是抽几个看看）。

    这份名单是**对着 `approval.py` / `gates.py` / `checkpoint.py` 的
    `__all__` 核出来的**，不是凭记忆写的——所以新增任何一个类
    （比如以后给 gates 加个 `JsonGate`），漏导出就会在这条测试上红。
    """
    for name in (
        "AlwaysPass",
        "ApprovalDecision",
        "ApprovalPolicy",
        "ApprovalRequest",
        "AutoApprove",
        "CallableGate",
        "CallbackApproval",
        "Checkpoint",
        "CheckpointError",
        "CheckpointStore",
        "ConfigDriftError",
        "ConfigSnapshot",
        "DenyAll",
        "FileCheckpointStore",
        "Gate",
        "GateVerdict",
        "MemoryCheckpointStore",
        "ModelAuthError",
        "ModelBadRequestError",
        "ModelConnectionError",
        "ModelError",
        "ModelRateLimitError",
        "ModelServerError",
        "RegexGate",
        "RetryPolicy",
        "STOP_CHECKPOINT_INVALID",
        "STOP_GATE_FAILED",
        "STOP_INVALID_TOOL_USE",
        "STOP_PENDING_APPROVAL",
        "ScriptedApproval",
        "SubprocessGate",
    ):
        assert hasattr(agent_workbench, name), f"缺少导出：{name}"
        assert name in agent_workbench.__all__, f"__all__ 里缺少：{name}"


def test_old_exports_still_present():
    """**全部**旧导出都还在——不是抽五个看看。

    为什么不是抽五个：`__all__` 是**公开 API 的清单**，它掉一个名字，
    `from agent_workbench import *` 就少一个（虽然 `from agent_workbench import X`
    仍能工作——因为名字还在模块命名空间里——但那正是「悄悄缩小了公开面」）。
    抽五个来验 = 剩下 45 个掉没掉**没人知道**。

    这条测试历史上已经抓到一个真问题：计划里给的 `__all__` 完整列表
    **漏掉了 `FetchError` 和 `FxSource`**（照那份列表照抄，
    公开面会从 50 个缩到 48 个）。所以这张名单必须**对着当前 `__all__` 核**，
    不是对着记忆核。
    """
    for name in (
        "AgentConfig",
        "AgentResult",
        "AnthropicModel",
        "DEFAULT_MODEL",
        "DeepSeekModel",
        "DenyAll",
        "FetchError",
        "FileCheckpointStore",
        "FxSource",
        "Gate",
        "GateVerdict",
        "Message",
        "MessageBuffer",
        "Model",
        "ModelRequest",
        "ModelResponse",
        "ROLES",
        "ROLE_ASSISTANT",
        "ROLE_FINAL",
        "ROLE_TOOL",
        "ROLE_USER",
        "ReActLoop",
        "STOP_API_ERROR",
        "STOP_COMPLETED",
        "STOP_FINISH",
        "STOP_GUARDRAIL",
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
        "default_skills_root",
        "extract_rate",
        "fetch_fx_rate",
        "format_observation",
        "http_get",
        "load_dotenv",
        "parse_skill_file",
        "prompt_injection_guardrail",
        "register_skill_tool",
        "register_web_tools",
        "validate_schema",
    ):
        assert name in agent_workbench.__all__, f"旧导出丢了：{name}"


def test_all_is_sorted():
    """`__all__` 必须保持字母序——不然每加一个名字都要手工排，迟早排错。"""
    assert agent_workbench.__all__ == sorted(agent_workbench.__all__)


def test_every_exported_name_actually_exists():
    """`__all__` 里写的名字**必须真的能 import**。

    `__all__` 是给 `import *` 用的——里面写一个不存在的名字，
    `from agent_workbench import *` 直接 `AttributeError`。
    """
    for name in agent_workbench.__all__:
        assert hasattr(agent_workbench, name), f"__all__ 里有不存在的名字：{name}"
