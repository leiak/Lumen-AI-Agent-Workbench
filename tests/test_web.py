"""``web.py`` 的测试——它是这个仓库里**唯一没有测试的源码模块**。

**为什么现在有这些测试**：2026-12-09 本地模型跑「这个项目有哪些可以提升的地方」，
它给出的 8 条建议里，**唯一一条关于代码事实的是对的**：

> 「在项目结构中存在 ``web.py`` 文件，但测试中未见相关调用。」

其余几条要么是没读过的文件上的断言（「未看到对 ``ReActLoop`` 的单元测试」——
实际有 20 个测试文件提到它），要么是这个仓库早就做了的事
（重试、轨迹追踪、配置驱动的工具开关）。
**这条是真的**，而且 ``web.py`` 是产品代码：它有 SSRF 防护、有两个解析器、
有正文大小上限。**没有测试的恰恰是最该有测试的那部分。**

（候选是怎么把它找出来的，见 ADR-0035；审计过程见 ADR-0036。）

**这些测试都不联网**：地址一律用公网 IP 字面量（不触发 DNS），
正文和 ``opener`` 都是假的——只有防护与解析的逻辑是真的。
"""

from __future__ import annotations

import urllib.error
import urllib.request

import pytest

from agent_workbench.tools import ToolRegistry
from agent_workbench.web import (
    DEFAULT_BOC_COLUMN,
    FetchError,
    FxSource,
    _CheckedRedirectHandler,
    _build_opener,
    check_url,
    currency_name,
    extract_boc_rate,
    extract_rate,
    fetch_fx_rate,
    fx_sources,
    http_get,
    parse_boc_table,
    register_web_tools,
)

#: 一个公网 IP 字面量。用字面量是为了**不查 DNS**——测试不该依赖网络。
PUBLIC = "https://93.184.216.34"

# ---------------------------------------------------------------------------
# 假 opener：正文是假的，链路是真的
# ---------------------------------------------------------------------------


class _FakeHeaders:
    def __init__(self, content_type: str = "text/html; charset=utf-8") -> None:
        self._content_type = content_type

    def get_content_type(self) -> str:
        return self._content_type.split(";")[0].strip()

    def get(self, key: str, default: str = "") -> str:
        if key.lower() == "content-type":
            return self._content_type
        return default


class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200, content_type: str = "text/html; charset=utf-8") -> None:
        self._body = body
        self.status = status
        self.headers = _FakeHeaders(content_type)

    def read(self, amount: int) -> bytes:
        return self._body[:amount]

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


class _FakeOpener:
    """按 URL 决定返回什么正文的假 opener。"""

    def __init__(self, bodies: dict[str, bytes] | None = None, status: int = 200) -> None:
        self.bodies = bodies or {}
        self.status = status
        self.seen: list[str] = []

    def open(self, request: urllib.request.Request, timeout: float = 0) -> _FakeResponse:
        url = request.full_url
        self.seen.append(url)
        if url not in self.bodies:
            raise urllib.error.HTTPError(url, 404, "没有", {}, None)
        return _FakeResponse(self.bodies[url], status=self.status)


# ---------------------------------------------------------------------------
# SSRF 防护
# ---------------------------------------------------------------------------


def test_check_url_rejects_non_http_schemes():
    """只放 http/https——``file://`` 能读本地文件。"""
    with pytest.raises(FetchError):
        check_url("file:///etc/passwd")


def test_check_url_rejects_the_loopback_address():
    """回环地址：模型可以让本机去请求它自己的服务。"""
    with pytest.raises(FetchError):
        check_url("http://127.0.0.1:8080/admin")


def test_check_url_rejects_the_cloud_metadata_address():
    """``169.254.169.254`` 是云元数据接口——最经典的一个 SSRF 目标。"""
    with pytest.raises(FetchError):
        check_url("http://169.254.169.254/latest/meta-data/")


def test_check_url_rejects_private_ranges():
    """内网地址一律拒绝。"""
    for url in ("http://10.0.0.1/", "http://192.168.1.1/", "http://172.16.0.1/"):
        with pytest.raises(FetchError):
            check_url(url)


def test_check_url_allows_a_public_address():
    """公网地址放行（用 IP 字面量，免得测试去解析 DNS）。"""
    assert check_url(f"{PUBLIC}/x") == f"{PUBLIC}/x"


def test_allow_private_opens_the_gate_for_the_deployer_only():
    """放开内网是**部署方**的决定，不是模型能传的参数。

    模型可以影响内容，但**不该**能决定「要不要允许访问内网」。
    """
    assert check_url("http://127.0.0.1:8080/", allow_private=True)


def test_the_allow_private_switch_is_read_from_the_environment(monkeypatch):
    """环境变量是另一条开关——同样不由模型控制。"""
    monkeypatch.setenv("AGENT_FETCH_ALLOW_PRIVATE", "1")
    assert check_url("http://127.0.0.1:8080/")


# ---------------------------------------------------------------------------
# 正文大小上限
# ---------------------------------------------------------------------------


def test_http_get_truncates_an_oversized_body():
    """一张大页面塞爆上下文——正文要有上限。"""
    opener = _FakeOpener({f"{PUBLIC}/big": b"x" * 5000})
    result = http_get(f"{PUBLIC}/big", max_bytes=100, opener=opener)
    assert result.truncated is True
    assert len(result.body) == 100


def test_http_get_keeps_a_small_body_intact():
    """没超限就不算截断——不然模型会以为内容被切了。"""
    opener = _FakeOpener({f"{PUBLIC}/small": b"hello"})
    result = http_get(f"{PUBLIC}/small", max_bytes=100, opener=opener)
    assert result.truncated is False
    assert result.body == "hello"


def test_http_get_reports_the_status_and_the_content_type():
    """状态码与类型要给模型看——它据此决定是重试还是换来源。"""
    opener = _FakeOpener({f"{PUBLIC}/x": b"{}"}, status=200)
    result = http_get(f"{PUBLIC}/x", opener=opener)
    assert result.status == 200
    assert result.content_type == "text/html"
    assert "已截断" not in result.summary()


def test_http_get_turns_an_http_error_into_a_fetch_error():
    """失败抛 ``FetchError``——不抛到循环里，是工具层的事。"""
    opener = _FakeOpener({})
    with pytest.raises(FetchError):
        http_get(f"{PUBLIC}/missing", opener=opener)


# ---------------------------------------------------------------------------
# 汇率解析：JSON
# ---------------------------------------------------------------------------


def test_extract_rate_reads_the_rates_shape():
    """open.er-api / frankfurter 的形状。"""
    found = extract_rate('{"rates": {"CNY": 7.12}}', "USD", "CNY")
    assert found is not None
    assert found[0] == pytest.approx(7.12)


def test_extract_rate_reads_the_conversion_rates_shape():
    """exchangerate-api 的形状。"""
    found = extract_rate('{"conversion_rates": {"CNY": 7.2}}', "USD", "CNY")
    assert found is not None
    assert found[0] == pytest.approx(7.2)


def test_extract_rate_reads_the_result_shape():
    """部分聚合接口把汇率直接放在 ``result`` 里。"""
    found = extract_rate('{"result": 7.05}', "USD", "CNY")
    assert found is not None
    assert found[0] == pytest.approx(7.05)


def test_extract_rate_reads_the_flat_shape():
    """``{"CNY": 7.12}`` 这种扁平形状。"""
    found = extract_rate('{"CNY": 7.12}', "USD", "CNY")
    assert found is not None
    assert found[0] == pytest.approx(7.12)


def test_extract_rate_reads_plain_text():
    """有些来源只给一行文本。"""
    found = extract_rate("1 USD = 7.12 CNY", "USD", "CNY")
    assert found is not None
    assert found[0] == pytest.approx(7.12)


def test_extract_rate_returns_none_when_there_is_no_rate():
    """取不到就返回 ``None``——**不编数字**。"""
    assert extract_rate('{"rates": {"EUR": 0.9}}', "USD", "CNY") is None


def test_currency_name_maps_codes_to_the_chinese_names():
    """牌价页面用的是中文名。"""
    assert currency_name("USD") == "美元"
    assert currency_name("cny") == "人民币"
    assert currency_name("XXX") == "XXX"


# ---------------------------------------------------------------------------
# 汇率解析：中行牌价表格
# ---------------------------------------------------------------------------

BOC_HTML = """
<table>
  <tr><th>货币名称</th><th>现汇买入价</th><th>现钞买入价</th><th>发布日期</th></tr>
  <tr><td>美元</td><td>712.34</td><td>700.00</td><td>2026-12-08</td></tr>
  <tr><td>欧元</td><td>780.00</td><td>775.00</td><td>2026-12-08</td></tr>
</table>
"""


def test_parse_boc_table_finds_the_header_and_the_rows():
    """表格解析：表头 + 按货币名索引的行。"""
    headers, rows = parse_boc_table(BOC_HTML)
    assert "货币名称" in headers
    assert "美元" in rows


def test_extract_boc_rate_divides_by_a_hundred():
    """**牌价的单位是「100 外币」**——忘了除以 100，汇率就大了 100 倍。

    这是这块最容易错的地方，也是最该被测试钉住的地方。
    """
    found = extract_boc_rate(BOC_HTML, "美元")
    assert found is not None
    rate, values, column = found
    assert rate == pytest.approx(7.1234)
    assert column == DEFAULT_BOC_COLUMN
    assert values["现汇买入价"] == pytest.approx(712.34)


def test_extract_boc_rate_can_pick_another_column():
    """现汇买入价与现钞买入价不是一回事——列要能选。"""
    found = extract_boc_rate(BOC_HTML, "美元", column="现钞买入价")
    assert found is not None
    assert found[0] == pytest.approx(7.0)


def test_extract_boc_rate_returns_none_for_an_unknown_currency():
    """表里没有的币种，取不到就是取不到。"""
    assert extract_boc_rate(BOC_HTML, "英镑") is None


def test_extract_boc_rate_returns_none_when_there_is_no_table():
    """页面结构变了（或者根本不是牌价页）——返回 ``None``，不瞎猜。"""
    assert extract_boc_rate("<html>打不开</html>", "美元") is None


# ---------------------------------------------------------------------------
# 来源：环境变量可覆盖
# ---------------------------------------------------------------------------


def test_fx_sources_defaults_to_the_built_in_list(monkeypatch):
    """默认来源是三个：官网牌价 + 两个公开 JSON 接口。"""
    monkeypatch.delenv("AGENT_FX_SOURCES", raising=False)
    names = [source.name for source in fx_sources()]
    assert any("中国银行" in name for name in names)
    assert len(names) == 3


def test_fx_sources_can_be_overridden(monkeypatch):
    """想抓自己公司的官网接口，改环境变量就行。"""
    monkeypatch.setenv("AGENT_FX_SOURCES", f"{PUBLIC}/{{base}}")
    sources = fx_sources()
    assert len(sources) == 1
    assert sources[0].url_template == f"{PUBLIC}/{{base}}"


# ---------------------------------------------------------------------------
# 端到端（不联网）
# ---------------------------------------------------------------------------


def test_fetch_fx_rate_parses_a_json_source():
    """整条链路：取正文 -> 解析 -> 折算。"""
    url = f"{PUBLIC}/latest?from=USD&to=CNY"
    opener = _FakeOpener({url: b'{"rates": {"CNY": 7.12}}'})
    result = fetch_fx_rate(
        "USD",
        "CNY",
        sources=[FxSource("测试源", f"{PUBLIC}/latest?from={{base}}&to={{quote}}")],
        opener=opener,
    )
    assert result.rate == pytest.approx(7.12)
    assert result.source == "测试源"
    assert result.url == url


def test_fetch_fx_rate_tries_the_next_source_when_one_fails():
    """第一个源挂了要**继续试下一个**，而不是直接报错。"""
    opener = _FakeOpener({f"{PUBLIC}/good/USD": b'{"rates": {"CNY": 7.0}}'})
    result = fetch_fx_rate(
        "USD",
        "CNY",
        sources=[
            FxSource("坏的", f"{PUBLIC}/bad/{{base}}"),
            FxSource("好的", f"{PUBLIC}/good/{{base}}"),
        ],
        opener=opener,
    )
    assert result.rate == pytest.approx(7.0)
    assert result.source == "好的"
    assert result.attempts, "失败的来源要记下来，模型才知道发生了什么"


def test_fetch_fx_rate_says_why_every_source_failed():
    """全挂了要**说清楚每个源为什么失败**——模型据此决定改源还是改口径。"""
    opener = _FakeOpener({})
    with pytest.raises(FetchError) as excinfo:
        fetch_fx_rate(
            "USD",
            "CNY",
            sources=[FxSource("坏的", f"{PUBLIC}/bad/{{base}}")],
            opener=opener,
        )
    assert "坏的" in str(excinfo.value)


def test_fetch_fx_rate_rejects_an_empty_source_list():
    """一个来源都没配——要明确说，别让模型以为是网络问题。"""
    with pytest.raises(FetchError) as excinfo:
        fetch_fx_rate("USD", "CNY", sources=[], opener=_FakeOpener())
    assert "来源" in str(excinfo.value)


def test_a_boc_source_only_serves_cny():
    """牌价是人民币口径——问别的币种要说清楚，而不是给个错的数。"""
    with pytest.raises(FetchError) as excinfo:
        fetch_fx_rate(
            "USD",
            "EUR",
            sources=[FxSource("中行", f"{PUBLIC}/boc/", parser="boc", scale=100.0)],
            opener=_FakeOpener(),
        )
    assert "人民币" in str(excinfo.value)


def test_fetch_fx_rate_folds_a_boc_page_into_the_rate():
    """牌价这条路走通：÷100 之后是「1 美元 = 7.1234 人民币」。"""
    opener = _FakeOpener({f"{PUBLIC}/boc/": BOC_HTML.encode("utf-8")})
    result = fetch_fx_rate(
        "USD",
        "CNY",
        sources=[FxSource("中行", f"{PUBLIC}/boc/", parser="boc", scale=100.0)],
        opener=opener,
    )
    assert result.rate == pytest.approx(7.1234)
    assert result.as_of == "2026-12-08"
    assert result.extra["column"] == DEFAULT_BOC_COLUMN


# ---------------------------------------------------------------------------
# 工具层：失败要变成**非空**观察，不能抛到循环
# ---------------------------------------------------------------------------


def test_a_failed_fetch_becomes_a_non_empty_error_observation():
    """抓取失败**不抛到循环**——模型得看见「为什么失败」才能决定下一步。

    这条是 ``web.py`` 文档里写明的约定，得被测试钉住。
    """
    registry = ToolRegistry()
    register_web_tools(registry)
    result = registry.call("fetch_url", {"url": "http://127.0.0.1:1/x"})
    assert result.is_error
    assert result.content.strip(), "错误观察不能是空的——空的等于没告诉模型"
    assert "工具错误" in result.content


def test_the_fetch_tools_are_registered():
    """两个工具都得在。"""
    registry = ToolRegistry()
    tools = register_web_tools(registry)
    assert {tool.name for tool in tools} == {"fetch_url", "get_fx_rate"}


# ---------------------------------------------------------------------------
# 重定向：SSRF 防护要覆盖**跳转之后**的地址
# ---------------------------------------------------------------------------


def _redirect(newurl: str, *, allow_private: bool = False):
    """让重定向处理器处理一次跳转。"""
    handler = _CheckedRedirectHandler(allow_private=allow_private)
    request = urllib.request.Request(f"{PUBLIC}/start")
    return handler.redirect_request(request, None, 302, "Found", {}, newurl)


def test_a_redirect_to_a_metadata_address_is_refused():
    """跳转到云元数据地址要被拒。

    **为什么**：只校验入口地址的话，模型给一个公网地址、
    让它 302 到 ``169.254.169.254``，防护就被一个跳转绕过去了。
    """
    with pytest.raises(FetchError) as excinfo:
        _redirect("http://169.254.169.254/latest/meta-data/")
    assert "169.254.169.254" in str(excinfo.value)
    assert "重定向" in str(excinfo.value)


def test_a_redirect_to_a_loopback_address_is_refused():
    """跳转到回环地址也要被拒。"""
    with pytest.raises(FetchError):
        _redirect("http://127.0.0.1:8080/admin")


def test_a_redirect_to_a_public_address_is_allowed():
    """公网跳转照常跟随——防护不能把正常抓取也堵死。"""
    new = _redirect("https://93.184.216.35/next")
    assert new is not None
    assert new.full_url == "https://93.184.216.35/next"


def test_the_escape_hatch_also_applies_to_redirects():
    """``allow_private=True`` 放开的是**全部**请求，不只是入口那个。"""
    new = _redirect("http://127.0.0.1:8080/admin", allow_private=True)
    assert new is not None
    assert new.full_url == "http://127.0.0.1:8080/admin"


def test_the_default_opener_carries_the_checked_redirect_handler():
    """默认造出来的 opener 得**真的**用上那个处理器。

    光有类还不够——``build_opener`` 默认会塞一个普通的
    ``HTTPRedirectHandler`` 进去，把我们那个替掉。
    """
    opener = _build_opener(trust_env=False)
    handlers = [h for h in opener.handlers if isinstance(h, _CheckedRedirectHandler)]
    assert handlers, [type(h).__name__ for h in opener.handlers]
    assert not any(
        type(h) is urllib.request.HTTPRedirectHandler for h in opener.handlers
    ), "默认的重定向处理器还在——防护会被绕过去"


def test_the_tool_layer_reports_a_refused_redirect():
    """被拒的重定向要变成一条**非空**错误观察——模型得看见原因。"""
    registry = ToolRegistry()
    register_web_tools(registry)
    result = registry.call("fetch_url", {"url": "http://127.0.0.1:1/x"})
    assert result.is_error
    assert result.content.strip()
