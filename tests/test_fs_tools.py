"""只读文件工具：读得到、读不进不该读的地方、坏输入不炸。

**规则只住一份**：这里断言的是**公开可观察的行为**
（工具返回值、错误文本、注册表里的工具名），不复制 `fs_tools.py` 内部的判定逻辑。
"""

from __future__ import annotations

import os

import pytest

from agent_workbench import fs_tools
from agent_workbench.tools import ToolRegistry
from agent_workbench.workbench import build_demo_registry


@pytest.fixture()
def workspace(tmp_path):
    """一个有两层目录的工作区：根下有 code/ 与 notes.md，根外还有一个文件。"""
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "app.py").write_text(
        "def main():\n    return 1\n\n\ndef helper():\n    return 2\n",
        encoding="utf-8",
    )
    (tmp_path / "notes.md").write_text("# 笔记\n第一行\n第二行\n第三行\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("不该被读到\n", encoding="utf-8")
    return tmp_path


def _registry(root) -> ToolRegistry:
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=root)
    return registry


# ---------------------------------------------------------------------------
# 读
# ---------------------------------------------------------------------------

def test_read_file_returns_numbered_lines(workspace):
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "notes.md"})
    assert result.is_error is False
    assert "第一行" in result.content
    # 行号从 1 开始，正文前面带行号
    assert "     2 | 第一行" in result.content


def test_read_file_honours_line_range(workspace):
    registry = _registry(workspace)
    result = registry.call(
        "read_file", {"path": "notes.md", "start_line": 3, "end_line": 4}
    )
    assert result.is_error is False
    assert "第一行" not in result.content
    assert "第二行" in result.content
    assert "第三行" in result.content


def test_read_file_missing_file_is_error_not_crash(workspace):
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "nope.md"})
    assert result.is_error is True
    assert "不存在" in result.content


def test_read_file_on_directory_says_so(workspace):
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "code"})
    assert result.is_error is True
    assert "目录" in result.content


def test_read_file_rejects_binary(workspace):
    (workspace / "blob.bin").write_bytes(b"\x00\x01\x02binary")
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "blob.bin"})
    assert result.is_error is True
    assert "二进制" in result.content


def test_read_file_output_is_marked_untrusted(workspace):
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "notes.md"})
    assert "不可信数据" in result.content


# ---------------------------------------------------------------------------
# 限根：越界一律拒绝
# ---------------------------------------------------------------------------

def test_parent_traversal_is_rejected(workspace):
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "../outside_secret.txt"})
    assert result.is_error is True
    assert "越界" in result.content


def test_absolute_path_outside_root_is_rejected(workspace):
    outside = workspace.parent / "outside_secret.txt"
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": str(outside)})
    assert result.is_error is True
    assert "越界" in result.content


def test_nested_traversal_is_rejected(workspace):
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "code/../../outside_secret.txt"})
    assert result.is_error is True
    assert "越界" in result.content


def test_symlink_out_of_root_is_rejected(workspace):
    outside = workspace.parent / "outside_secret.txt"
    link = workspace / "link.txt"
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):  # pragma: no cover - Windows 需要权限
        pytest.skip("本机不能建符号链接")
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "link.txt"})
    assert result.is_error is True
    assert "越界" in result.content


def test_resolve_in_root_accepts_inner_path(workspace):
    resolved = fs_tools.resolve_in_root(workspace, "code/app.py")
    assert resolved == (workspace / "code" / "app.py").resolve()


# ---------------------------------------------------------------------------
# 列目录
# ---------------------------------------------------------------------------

def test_list_dir_lists_entries(workspace):
    registry = _registry(workspace)
    result = registry.call("list_dir", {})
    assert result.is_error is False
    assert "notes.md" in result.content
    assert "code/" in result.content


def test_list_dir_skips_noise_dirs(workspace):
    registry = _registry(workspace)
    result = registry.call("list_dir", {})
    assert ".git" not in result.content


def test_list_dir_missing_dir_is_error(workspace):
    registry = _registry(workspace)
    result = registry.call("list_dir", {"path": "nope"})
    assert result.is_error is True
    assert "不存在" in result.content


# ---------------------------------------------------------------------------
# 搜索
# ---------------------------------------------------------------------------

def test_grep_finds_matches_with_path_and_line(workspace):
    registry = _registry(workspace)
    result = registry.call("grep", {"pattern": "def "})
    assert result.is_error is False
    assert "code/app.py:" in result.content
    assert "def main" in result.content


def test_grep_glob_filter_narrows_files(workspace):
    registry = _registry(workspace)
    result = registry.call("grep", {"pattern": "第一行", "glob": "*.md"})
    assert result.is_error is False
    assert "notes.md" in result.content

    only_py = registry.call("grep", {"pattern": "第一行", "glob": "*.py"})
    assert "notes.md" not in only_py.content


def test_grep_invalid_regex_is_error(workspace):
    registry = _registry(workspace)
    result = registry.call("grep", {"pattern": "(unclosed"})
    assert result.is_error is True
    assert "正则" in result.content


def test_grep_without_match_says_so(workspace):
    registry = _registry(workspace)
    result = registry.call("grep", {"pattern": "这个字符串不存在"})
    assert result.is_error is False
    assert "没有匹配" in result.content


# ---------------------------------------------------------------------------
# 上限：不让模型一次把仓库塞进上下文
# ---------------------------------------------------------------------------

def test_read_file_truncates_at_max_bytes(workspace):
    (workspace / "big.txt").write_text("x" * 5000, encoding="utf-8")
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=workspace, max_bytes=100)
    result = registry.call("read_file", {"path": "big.txt"})
    assert result.is_error is False
    assert "截断" in result.content or "只读了开头一段" in result.content
    assert len(result.content) < 2000


def test_grep_caps_matches(workspace):
    (workspace / "many.txt").write_text("hit\n" * 100, encoding="utf-8")
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=workspace, max_matches=5)
    result = registry.call("grep", {"pattern": "hit"})
    assert result.is_error is False
    assert result.content.count("many.txt:") == 5
    assert "上限" in result.content


def test_grep_spreads_its_budget_across_files(workspace):
    """命中要**轮转**着给：一个文件吃满额度，别的文件就看不见了。

    实测踩过：搜 ``^def |^class `` 摸项目结构，
    50 条上限全花在字母序最靠前的几个文件上——
    模型看到了 ``approval.py``，却没看到 ``loop.py``。
    """
    (workspace / "a.py").write_text("def one():\n" * 10, encoding="utf-8")
    (workspace / "b.py").write_text("def two():\n", encoding="utf-8")
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=workspace, max_matches=4)

    result = registry.call("grep", {"pattern": "^def "})
    assert result.is_error is False
    assert "a.py:" in result.content, result.content
    assert "b.py:" in result.content, "轮转：b.py 也得露头"


# ---------------------------------------------------------------------------
# 注册表层面的约定
# ---------------------------------------------------------------------------

def test_register_fs_tools_adds_three_readonly_tools(workspace):
    registry = _registry(workspace)
    for name in ("read_file", "list_dir", "grep"):
        tool = registry.get(name)
        assert tool is not None
        assert tool.destructive is False
        # 文件内容是外部内容：不可信
        assert tool.trusted is False


def test_unknown_arg_is_rejected_by_schema(workspace):
    registry = _registry(workspace)
    result = registry.call("read_file", {"path": "notes.md", "depth": 3})
    assert result.is_error is True
    assert "参数校验失败" in result.content


def test_demo_registry_has_fs_tools_only_when_asked():
    assert "read_file" not in build_demo_registry().names()
    assert "read_file" in build_demo_registry(with_fs=True).names()


# ---------------------------------------------------------------------------
# 摘要（digest）：给工作区索引用的那一行
# ---------------------------------------------------------------------------

def test_the_digest_of_read_file_says_path_and_size(workspace):
    """读文件的摘要：路径 + 行数——「这里有什么」的那张地图。"""
    (workspace / "notes.md").write_text("a\nb\nc\n", encoding="utf-8")
    registry = _registry(workspace)
    tool = registry.get("read_file")
    assert tool is not None and tool.digest is not None

    raw = registry.call("read_file", {"path": "notes.md"}).content
    line = tool.digest({"path": "notes.md"}, raw)
    assert "notes.md" in line, line
    assert "3" in line, line


def test_the_digest_of_list_dir_lists_entry_names(workspace):
    """列目录的摘要：条目名——模型最容易凭空断言「没有 X」的那种信息。"""
    (workspace / "tests").mkdir()
    (workspace / "pyproject.toml").write_text("x\n", encoding="utf-8")
    registry = _registry(workspace)
    tool = registry.get("list_dir")
    assert tool is not None and tool.digest is not None

    raw = registry.call("list_dir", {"path": "."}).content
    line = tool.digest({"path": "."}, raw)
    assert "tests/" in line, line
    assert "pyproject.toml" in line, line


def test_the_digest_of_grep_says_which_files_matched(workspace):
    """搜索的摘要：命中在哪些文件里。"""
    (workspace / "a.py").write_text("def run():\n    pass\n", encoding="utf-8")
    registry = _registry(workspace)
    tool = registry.get("grep")
    assert tool is not None and tool.digest is not None

    raw = registry.call("grep", {"pattern": "def run"}).content
    line = tool.digest({"pattern": "def run"}, raw)
    assert "a.py" in line, line


def test_every_fs_tool_has_a_digest(workspace):
    """三个文件工具都要能出摘要——索引全靠它。"""
    registry = _registry(workspace)
    for name in ("read_file", "list_dir", "grep"):
        tool = registry.get(name)
        assert tool is not None
        assert tool.digest is not None, name


# ---------------------------------------------------------------------------
# 凭证文件：内容不进上下文（ADR-0032）
# ---------------------------------------------------------------------------

def test_read_file_refuses_to_read_a_credential_file(workspace):
    """``.env`` 里常有真实的 key——读一次就进了轨迹与检查点。"""
    (workspace / ".env").write_text("ANTHROPIC_API_KEY=sk-ant-真密钥\n", encoding="utf-8")
    registry = _registry(workspace)

    result = registry.call("read_file", {"path": ".env"})

    assert result.is_error
    assert "凭证" in result.content, result.content
    assert "sk-ant" not in result.content, result.content


def test_read_file_still_allows_the_env_template(workspace):
    """``.env.example`` 是**进版本库的模板**，只有变量名没有值。"""
    (workspace / ".env.example").write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    registry = _registry(workspace)

    result = registry.call("read_file", {"path": ".env.example"})

    assert not result.is_error
    assert "ANTHROPIC_API_KEY" in result.content, result.content


def test_read_file_refuses_private_keys(workspace):
    """私钥也是凭证。"""
    (workspace / "server.pem").write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")
    registry = _registry(workspace)

    result = registry.call("read_file", {"path": "server.pem"})

    assert result.is_error
    assert "-----BEGIN" not in result.content, result.content


def test_grep_skips_credential_files(workspace):
    """grep 要能搜整个项目——不能因为一个凭证文件就整个失败。"""
    (workspace / ".env").write_text("TOKEN=sk-secret-value\n", encoding="utf-8")
    (workspace / "app.py").write_text("TOKEN = 'visible'\n", encoding="utf-8")
    registry = _registry(workspace)

    result = registry.call("grep", {"pattern": "TOKEN"})

    assert not result.is_error
    assert "sk-secret-value" not in result.content, result.content
    assert "app.py" in result.content, result.content
    assert "跳过" in result.content, result.content


def test_list_dir_still_lists_the_credential_file_by_name(workspace):
    """名字不是秘密——模型有权知道仓库里有个 ``.env``。

    挡名字会让模型误以为「这个项目没有环境变量配置」——
    又是一次「把存在的说成没有」（ADR-0030）。
    """
    (workspace / ".env").write_text("TOKEN=sk-secret-value\n", encoding="utf-8")
    registry = _registry(workspace)

    result = registry.call("list_dir", {"path": "."})

    assert not result.is_error
    assert ".env" in result.content, result.content
    assert "sk-secret-value" not in result.content, result.content
