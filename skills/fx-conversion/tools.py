"""fx-conversion 技能**自带的工具**。

这个文件是给「跟着 skill 一起走」用的：SKILL.md 说的是流程，这里是流程需要的动作。
harness 挂载 skill 时会 import 本模块、调用下面的 ``register(registry)``，
把 ``fetch_boc_rate`` 注册成模型可调用的工具——于是这个技能目录是**自包含**的，
整个文件夹拷到别的项目里照样能用。

安全约定（与本仓库其他工具一致）：

* **代码可信**（本地开发者自己写的，和 SKILL.md 同信任级别）；
  但**返回的数据不可信**（来自官网），所以工具默认 ``trusted=False``，
  观察会标 ``trust="untrusted"`` 并照常过注入护栏；
* **不做任意命令执行**：这里只有这一个具体动作，模型不能借它跑别的；
* **失败即错误观察**：抓不到就抛异常，由 ToolRegistry 转成非空的错误观察，
  绝不返回空串——skill 里也写了对应的退路（退回缓存汇率）。
"""

from __future__ import annotations

import json
import os
from typing import Any

from agent_workbench.web import (
    FetchError,
    currency_name,
    extract_boc_rate,
    fetch_fx_rate,
    http_get,
    parse_boc_table,
)

# 官网牌价页面。可以用环境变量改掉（本地演示、换数据源都用它）。
BOC_URL = os.environ.get(
    "AGENT_FX_BOC_URL", "https://www.bankofchina.com/sourcedb/whpj/"
)

# 中行牌价表的单位是「100 外币换人民币」。
SCALE = 100.0


def register(registry: Any) -> None:
    """把本技能需要的工具注册进 registry。"""

    @registry.tool(
        "fetch_boc_rate",
        "抓取中国银行官网的外汇牌价页面，取出指定外币兑人民币的汇率。"
        "返回 JSON：{\"rate\": 数字, \"base\": \"USD\", \"quote\": \"CNY\", "
        "\"column\": 用的哪一列, \"row\": 整行牌价, \"as_of\": 牌价时间, \"source\": 来源}。"
        "rate 的含义是「1 外币 = 多少人民币」；牌价按 100 外币报价，已折算成 1 单位。"
        "取不到时会报错（错误里带每个来源失败的原因），不要自己编数字。",
        {
            "type": "object",
            "properties": {
                "base": {"type": "string", "description": "外币代码，默认 USD"},
                "column": {
                    "type": "string",
                    "description": "取牌价表里的哪一列：现汇买入价 / 现汇卖出价 / 中行折算价等，可选",
                },
            },
            "additionalProperties": False,
        },
    )
    def fetch_boc_rate(args: dict[str, Any]) -> str:
        base = str(args.get("base", "USD")).upper()
        column = args.get("column")
        column = str(column) if column else None

        try:
            page = http_get(BOC_URL, timeout=20.0)
            found = extract_boc_rate(
                page.body,
                currency_name(base),
                column=column,
                scale=SCALE,
            )
        except FetchError:
            found = None
        if found is None:
            # 官网抓不到就退到通用来源（市场中间价），并在结果里说清楚换了来源
            result = fetch_fx_rate(base, "CNY")
            payload = {
                "rate": result.rate,
                "base": result.base,
                "quote": result.quote,
                "source": result.source,
                "url": result.url,
                "as_of": result.as_of,
                "note": "官网牌价取不到，已改用公开接口的市场中间价（口径与银行牌价不同）",
            }
            if result.attempts:
                payload["previous_attempts"] = result.attempts
            return json.dumps(payload, ensure_ascii=False)

        rate, row, chosen = found
        # 牌价时间：表格里的「发布日期 / 发布时间」两列
        headers, rows = parse_boc_table(page.body)
        as_of = None
        name = currency_name(base)
        if headers and name in rows:
            for head, cell in zip(headers, rows[name]):
                if head == "发布日期":
                    as_of = cell
                elif head == "发布时间" and as_of and len(as_of) <= 10:
                    as_of = f"{as_of} {cell}"
        return json.dumps(
            {
                "rate": round(rate, 6),
                "base": base,
                "quote": "CNY",
                "column": chosen,
                "row": row,
                "as_of": as_of,
                "source": "中国银行 外汇牌价（官网）",
                "url": BOC_URL,
                "note": f"牌价单位为 100 {base} 换人民币，已折算为 1 {base} = {round(rate, 6)} CNY",
            },
            ensure_ascii=False,
        )
