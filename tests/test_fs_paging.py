"""大文件要能**分段读到末尾**，表头里的行数要是真的。

**为什么这件事重要**：模型判断「这个文件还有多少没读」，
唯一的依据就是表头里那个「共 N 行」。

实测踩过两个坑（见 ADR-0028）：

- 旧实现把字节预算花在文件**开头**——
  ``start_line`` 指到预算之外就直接报错，
  一个 174KB 的源码文件，后半段**根本读不到**。
- 表头的「共 N 行」只数了预算之内的那部分——
  174KB 的文件被报成「共 1239 行」，而它其实有 3236 行。
  模型据此以为文件就这么长，结论直接建立在错数上。
"""

from __future__ import annotations

from agent_workbench import fs_tools
from agent_workbench.tools import ToolRegistry


def _registry(root, **kwargs) -> ToolRegistry:
    registry = ToolRegistry()
    fs_tools.register_fs_tools(registry, root=root, **kwargs)
    return registry


def _big_file(root, lines: int = 500):
    """写一个大文件：每行都带自己的行号，方便验证读到的是哪一段。"""
    path = root / "big.py"
    path.write_text(
        "".join(f"line_{index:04d}\n" for index in range(1, lines + 1)), encoding="utf-8"
    )
    return path


def test_the_reported_total_is_the_whole_file(tmp_path):
    """表头里的「共 N 行」是**整个文件**的行数，不是这次读到的那一段。"""
    _big_file(tmp_path, lines=500)
    registry = _registry(tmp_path, max_bytes=200, max_lines=1000)

    result = registry.call("read_file", {"path": "big.py"})
    assert result.is_error is False
    assert "共 500 行" in result.content, result.content


def test_a_range_past_the_byte_budget_is_still_readable(tmp_path):
    """预算之外的行也要读得到——不然大文件的后半段是死的。"""
    _big_file(tmp_path, lines=500)
    registry = _registry(tmp_path, max_bytes=200, max_lines=1000)

    result = registry.call("read_file", {"path": "big.py", "start_line": 400})
    assert result.is_error is False, result.content
    assert "line_0400" in result.content, result.content


def test_a_small_range_is_not_truncated_by_the_budget(tmp_path):
    """预算限制的是**这一次返回多少**，不是「文件前多少字节」。"""
    _big_file(tmp_path, lines=500)
    registry = _registry(tmp_path, max_bytes=100_000, max_lines=1000)

    result = registry.call("read_file", {"path": "big.py", "start_line": 10, "end_line": 12})
    assert result.is_error is False
    assert "line_0010" in result.content
    assert "line_0012" in result.content
    assert "截断" not in result.content, result.content


def test_the_header_points_at_the_next_line_to_read(tmp_path):
    """读了一半要告诉模型下一段从哪儿开始——不然它会以为读完了。"""
    _big_file(tmp_path, lines=500)
    registry = _registry(tmp_path, max_bytes=200, max_lines=1000)

    result = registry.call("read_file", {"path": "big.py"})
    assert "start_line=" in result.content, result.content


def test_the_last_line_without_a_newline_is_counted(tmp_path):
    """最后一行没有换行符，它**也是一行**。"""
    (tmp_path / "tail.txt").write_text("一\n二\n三", encoding="utf-8")
    registry = _registry(tmp_path)

    result = registry.call("read_file", {"path": "tail.txt"})
    assert "共 3 行" in result.content, result.content
    assert "三" in result.content


def test_an_empty_file_says_so(tmp_path):
    """空文件不是错误——它就是一个没有内容的文件。"""
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    registry = _registry(tmp_path)

    result = registry.call("read_file", {"path": "empty.txt"})
    assert result.is_error is False, result.content
    assert "空文件" in result.content, result.content


def test_reading_past_the_end_is_an_error(tmp_path):
    """行号超出范围要说清楚，不能默默给一段空白。"""
    _big_file(tmp_path, lines=10)
    registry = _registry(tmp_path)

    result = registry.call("read_file", {"path": "big.py", "start_line": 99})
    assert result.is_error is True
    assert "超出范围" in result.content, result.content


def test_a_file_that_is_not_utf8_is_reported(tmp_path):
    """二进制已经挡在外面；但「有 NUL 之外的坏字节」也要说清楚。"""
    (tmp_path / "weird.txt").write_bytes(b"good\n\xff\xfe bad\n")
    registry = _registry(tmp_path)

    result = registry.call("read_file", {"path": "weird.txt"})
    assert result.is_error is True, result.content
    assert "UTF-8" in result.content, result.content


def test_a_multibyte_character_split_by_the_budget_is_not_an_error(tmp_path):
    """切口切在多字节字符中间——那不是「文件坏了」。"""
    (tmp_path / "zh.txt").write_text("中" * 200 + "\n", encoding="utf-8")
    registry = _registry(tmp_path, max_bytes=101, max_lines=1000)

    result = registry.call("read_file", {"path": "zh.txt"})
    assert result.is_error is False, result.content
