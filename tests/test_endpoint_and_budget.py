"""小窗口的账：端点看得见、固定开销看得见、工具定义会自动瘦身。

**为什么这些都要测**：它们治的是同一类病——
「跑了一下就停了，什么也没解决」，而**看不出原因**。

- 端点印不出来：请求打到了别的服务（云端厂商），本地模型压根没上场，
  用户只看到一句 ``unknown model``，以为是模型不行（见 ADR-0027）。
- 固定开销不印出来：窗口小这件事没有形状，用户不知道该往哪儿使劲。
- 工具定义不瘦身：12 个工具的定义就能把 4096 的窗口占掉一半。
"""

from __future__ import annotations

import json

from agent_workbench import cli, config
from agent_workbench.fs_tools import _dir_entry_names
from agent_workbench.tools import ToolRegistry, compact_tool_specs
from agent_workbench.workbench import build_demo_registry, build_fs_registry


# ---------------------------------------------------------------------------
# 端点：这次到底在跟谁说话
# ---------------------------------------------------------------------------

def test_the_endpoint_comes_from_the_environment(monkeypatch):
    """端点是 SDK 自己读的环境变量——harness 得按同一套规则解析。"""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://192.168.1.10:11434")
    assert config.resolve_endpoint("anthropic") == "http://192.168.1.10:11434"


def test_the_endpoint_falls_back_to_the_vendor(monkeypatch):
    """没配就是厂商的官方地址。"""
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    assert config.resolve_endpoint("anthropic") == "https://api.anthropic.com"


def test_the_host_is_printed_without_the_port_and_path():
    """印地址是为了让人认出来，不是为了贴一整串 URL。"""
    assert config.endpoint_host("http://192.168.1.10:11434") == "192.168.1.10"
    assert config.endpoint_host("https://api.minimaxi.com/anthropic") == "api.minimaxi.com"


def test_a_private_host_is_recognized():
    """本机与内网都算「不是公网厂商」。"""
    assert config.is_private_host("127.0.0.1")
    assert config.is_private_host("localhost")
    assert config.is_private_host("192.168.1.10")
    assert config.is_private_host("10.1.2.3")
    assert not config.is_private_host("api.minimaxi.com")
    assert not config.is_private_host("api.anthropic.com")


def test_a_local_model_name_on_a_public_endpoint_is_flagged():
    """模型名带 ':标签' 而端点是公网地址——这几乎一定是走错了服务。"""
    notes = cli._endpoint_notes("anthropic", "qwen3-coder:30b", "api.minimaxi.com")
    assert notes, "该说破"
    text = "\n".join(notes)
    assert "ANTHROPIC_BASE_URL" in text, text


def test_a_local_model_name_on_a_local_endpoint_is_not_flagged():
    """端点本来就是本机那台 Ollama——没什么好提醒的。"""
    assert cli._endpoint_notes("anthropic", "qwen3-coder:30b", "192.168.1.10") == []


def test_a_cloud_model_name_is_not_flagged():
    """云端模型名里没有 ':标签'，不该被提醒。"""
    assert cli._endpoint_notes("anthropic", "claude-opus-5", "api.anthropic.com") == []


def test_an_unknown_model_error_points_at_the_endpoint(monkeypatch):
    """「这个端点上没有这个模型」= 大概率走错了服务，要说清楚。"""
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.minimaxi.com/anthropic")
    hints = cli._api_error_hints("invalid params, unknown model 'qwen3-coder:30b'")
    assert hints, "该给提示"
    text = "\n".join(hints)
    assert "api.minimaxi.com" in text, text
    assert "ANTHROPIC_BASE_URL" in text, text


def test_an_unrelated_error_gets_no_endpoint_hint():
    """别的错误别乱提示——提示多了就等于没提示。"""
    assert cli._api_error_hints("429 被限流了") == []
    assert cli._api_error_hints("") == []


# ---------------------------------------------------------------------------
# 工具集：本地端点默认只带文件工具
# ---------------------------------------------------------------------------

def test_a_local_endpoint_only_gets_the_file_tools():
    """本地端点窗口小：默认只带三个文件工具。"""
    choice, reason = cli._auto_tools("分析一下这个项目", "192.168.1.10")
    assert choice == "fs", choice
    assert reason


def test_a_public_endpoint_keeps_every_tool():
    """公网厂商窗口大，不动它。"""
    choice, _ = cli._auto_tools("分析一下这个项目", "api.anthropic.com")
    assert choice == "all", choice


def test_a_rate_task_on_a_local_endpoint_keeps_the_demo_tools():
    """默认那条汇率任务需要抓取工具——不能一刀切掉。"""
    choice, _ = cli._auto_tools("把 100 美元换算成人民币", "192.168.1.10")
    assert choice == "all", choice


def test_the_auto_choice_always_explains_itself():
    """选了哪个、为什么选——两种端点都得说，不能只在本机端点上说。"""
    for host in ("api.anthropic.com", "192.168.1.10"):
        choice, reason = cli._auto_tools("分析一下这个项目", host)
        assert reason, host


# ---------------------------------------------------------------------------
# 固定开销：看得见
# ---------------------------------------------------------------------------

def test_the_fixed_overhead_is_reported():
    """每次请求都要带的那部分要印出来。"""
    notes = cli._overhead_notes("fs", "192.168.1.10")
    text = "\n".join(notes)
    assert "固定开销" in text, text
    assert "token" in text, text


def test_the_file_tools_are_much_cheaper_than_all_of_them():
    """只带文件工具，固定开销要小得多——这是给本地模型省窗口的。"""
    fs = cli._overhead_notes("fs", "192.168.1.10")
    every = cli._overhead_notes("all", "192.168.1.10")
    fs_tokens = int(fs[0].split("≈")[1].split("token")[0].strip())
    all_tokens = int(every[0].split("≈")[1].split("token")[0].strip())
    assert fs_tokens < all_tokens, (fs_tokens, all_tokens)


# ---------------------------------------------------------------------------
# 工具定义瘦身
# ---------------------------------------------------------------------------

def test_the_compacted_specs_are_shorter():
    """瘦身的意义就是省字符。"""
    specs = build_demo_registry(with_web=True, with_fs=True).anthropic_specs()
    full = len(json.dumps(specs, ensure_ascii=False))
    small = len(json.dumps(compact_tool_specs(specs), ensure_ascii=False))
    assert small < full, (full, small)


def test_the_compacted_specs_keep_every_tool_and_parameter():
    """**能力不能少**：工具名、参数名、参数类型都留着。"""
    specs = build_demo_registry(with_web=True, with_fs=True).anthropic_specs()
    compacted = compact_tool_specs(specs)
    assert len(compacted) == len(specs)
    for before, after in zip(specs, compacted):
        assert before["name"] == after["name"]
        assert set(before["input_schema"].get("properties", {})) == set(
            after["input_schema"].get("properties", {})
        )
        assert before["input_schema"].get("required") == after["input_schema"].get(
            "required"
        )


def test_the_compacted_specs_keep_the_openai_shape():
    """OpenAI 形状的键是 function/parameters——不能按 Anthropic 那套改。"""
    registry = ToolRegistry()

    @registry.tool(
        "peek",
        "看一眼。说明很长但第一句就够用了，后面那些是废话。",
        {"type": "object", "properties": {"path": {"type": "string", "description": "路径"}}},
    )
    def peek(args):
        return "ok"

    specs = registry.openai_specs()
    compacted = compact_tool_specs(specs)
    assert compacted[0]["type"] == "function"
    fn = compacted[0]["function"]
    assert fn["name"] == "peek"
    assert fn["description"].endswith("。"), fn["description"]
    assert "description" not in fn["parameters"]["properties"]["path"]


# ---------------------------------------------------------------------------
# 索引：留底要留全的
# ---------------------------------------------------------------------------

def test_the_index_lists_entries_the_clipped_listing_hides(tmp_path):
    """观测里的目录列表是截断过的——索引得把**全的**留底。

    实测踩过：根目录 25 项，一次只列 24 项，
    第 25 项恰好是 ``tests/``——模型于是断言「项目里没有测试」。
    """
    for index in range(30):
        (tmp_path / f"file{index:02d}.txt").write_text("x", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    names = _dir_entry_names(tmp_path, ".")
    assert "tests/" in names, names
    assert len(names) == 31, names


def test_the_index_puts_directories_first(tmp_path):
    """目录是「结构」，文件是「内容」——结构在前。"""
    (tmp_path / "z.txt").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    names = _dir_entry_names(tmp_path, ".")
    assert names[0] == "sub/", names


def test_the_registry_of_the_file_tools_is_small():
    """只带文件工具时，固定开销要小——本地模型装得下。"""
    fs = build_fs_registry()
    every = build_demo_registry(with_web=True, with_fs=True)
    assert len(fs.names()) < len(every.names())
