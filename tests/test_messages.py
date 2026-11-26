"""消息缓冲区的序列化往返。

检查点要能把整个缓冲区存成 JSON 再读回来，
所以序列化必须**保真**——尤其是 Anthropic 的 raw_blocks
（thinking 块带签名，改写会导致回放校验失败）。

另外两条契约也在这里锁住：
  * `to_dict()` 返回的是**快照**，不是原对象的活视图；
  * 反序列化遇到坏数据要**立刻炸**，不能静默降级。
"""

import pytest

from agent_workbench.messages import (
    ROLE_ASSISTANT,
    ROLE_TOOL,
    ROLE_USER,
    Message,
    MessageBuffer,
    ToolCall,
    ToolResult,
)


def test_tool_call_roundtrip():
    call = ToolCall(id="c1", name="calc", input={"a": 1}, raw_arguments='{"a":1}')
    assert ToolCall.from_dict(call.to_dict()) == call


def test_tool_call_keeps_parse_error():
    call = ToolCall(id="c1", name="calc", input={}, raw_arguments="", parse_error="参数为空")
    assert ToolCall.from_dict(call.to_dict()).parse_error == "参数为空"


def test_tool_result_roundtrip():
    result = ToolResult(tool_use_id="c1", name="calc", content="666.21", data={"rate": 6.6621})
    restored = ToolResult.from_dict(result.to_dict())
    assert restored == result
    assert restored.data == {"rate": 6.6621}


def test_tool_result_rejects_non_boolean_is_error():
    """字符串 "false" 不是 False。

    bool("false") 是 True——一条**失败**观察会在恢复后显示成成功，
    轨迹就开始撒谎了。坏数据要立刻炸，不要静默降级。
    """
    with pytest.raises(ValueError):
        ToolResult.from_dict({
            "tool_use_id": "c1",
            "name": "calc",
            "content": "x",
            "is_error": "false",
        })


def test_message_roundtrip_keeps_raw_blocks():
    raw = [{"type": "thinking", "thinking": "...", "signature": "abc123"}]
    message = Message(role=ROLE_ASSISTANT, content="好的", thinking="想", raw_blocks=raw)
    restored = Message.from_dict(message.to_dict())
    assert restored.raw_blocks == raw
    assert restored.thinking == "想"


def test_message_roundtrip_normalizes_empty_raw_blocks():
    """空列表的 raw_blocks 要归一化成 None。

    `to_anthropic_messages()` 判的是 `is not None`，
    空列表会走 raw_blocks 分支，产出 `{"content": []}`——
    Anthropic Messages API 直接拒绝空 content 数组。
    """
    restored = Message.from_dict({"role": ROLE_ASSISTANT, "raw_blocks": []})
    assert restored.raw_blocks is None


def test_to_dict_returns_a_snapshot_not_a_live_view():
    """序列化结果是**快照**：改它不能回写原对象。

    否则检查点里的 raw_blocks 会和运行中的消息共享同一个 list，
    检查点就不再是"某个时间点的快照"了。
    """
    raw = [{"type": "thinking", "thinking": "...", "signature": "abc"}]
    message = Message(role=ROLE_ASSISTANT, raw_blocks=raw)
    result = ToolResult(tool_use_id="c1", name="calc", content="x", data={"rate": 1})

    d = message.to_dict()
    d["raw_blocks"][0]["signature"] = "TAMPERED"
    assert raw[0]["signature"] == "abc"

    dr = result.to_dict()
    dr["data"]["rate"] = 999
    assert result.data == {"rate": 1}


def test_buffer_roundtrip_preserves_roles_and_order():
    buffer = MessageBuffer()
    buffer.add_user("任务")
    buffer.add_assistant(content="想", tool_calls=[ToolCall(id="c1", name="calc", input={})])
    buffer.add_tool_results([ToolResult(tool_use_id="c1", name="calc", content="42")])

    restored = MessageBuffer.from_dict(buffer.to_dict())
    assert [m.role for m in restored] == [ROLE_USER, ROLE_ASSISTANT, ROLE_TOOL]
    assert restored[1].tool_calls[0].name == "calc"
    assert restored[2].tool_results[0].content == "42"


def test_buffer_roundtrip_survives_both_vendor_shapes():
    """序列化不能影响厂商转换——两份缓冲区必须渲染出一样的 wire 形状。"""
    buffer = MessageBuffer()
    buffer.add_user("任务")
    buffer.add_assistant(
        content="",
        tool_calls=[ToolCall(id="c1", name="calc", input={"x": 1})],
        raw_blocks=[{"type": "thinking", "thinking": "...", "signature": "sig"}],
    )
    buffer.add_tool_results([ToolResult(tool_use_id="c1", name="calc", content="2")])

    restored = MessageBuffer.from_dict(buffer.to_dict())
    assert restored.to_anthropic_messages() == buffer.to_anthropic_messages()
    assert restored.to_openai_messages() == buffer.to_openai_messages()
    # 签名必须逐字节存活——这是 Anthropic 回放校验的硬要求
    assert restored.to_anthropic_messages()[1]["content"][0]["signature"] == "sig"


def test_buffer_roundtrip_handles_default_empty_fields():
    """默认字段也要能往返：raw_blocks=None / data=None / thinking=None / 空列表。"""
    buffer = MessageBuffer()
    buffer.add_user("任务")
    buffer.add_assistant(content="好")
    buffer.add_tool_results([ToolResult(tool_use_id="c1", name="calc", content="2")])

    restored = MessageBuffer.from_dict(buffer.to_dict())
    assert restored[0].raw_blocks is None
    assert restored[1].thinking is None
    assert restored[1].tool_calls == []
    assert restored[2].tool_results[0].data is None
