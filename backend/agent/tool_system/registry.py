from .runtime_tools import current_datetime
from .calculator_tools import calculator
from .job_tools import job_match_scorer
from .resume_tools import extract_text_from_resume_pdf
from .company_tools import search_company_info
from .tool_cards import TOOL_CARDS

"""
registry.py 同时承担“注册工具”和“写工具描述”两个职责。

建议工具描述 只由 tool_cards.py 生成。这样以后新增工具时，不用改 Router prompt，只需要：

1. 新建 xxx_tools.py
2. 写 ToolCard
3. 在 TOOL_REGISTRY 注册函数
4. 在 SCENE_CARDS 加入工具名
"""

TOOL_REGISTRY = {
    "current_datetime": current_datetime,
    "calculator": calculator,
    "job_match_scorer": job_match_scorer,
    "extract_text_from_resume_pdf": extract_text_from_resume_pdf,
    "search_company_info": search_company_info,
}


def render_tool_descriptions(tool_names: list[str] | None = None) -> str:
    cards = TOOL_CARDS

    if tool_names is not None:
        cards = {
            name: card
            for name, card in TOOL_CARDS.items()
            if name in tool_names
        }

    parts = []

    for card in cards.values():
        params = "\n".join(
            f"- {name}: {desc}"
            for name, desc in card.parameters.items()
        )

        examples = "\n".join(
            f"- {example}"
            for example in card.examples
        )

        parts.append(
            f"""工具名称：{card.name}
所属场景：{card.scene}
用途：{card.description}
参数：
{params}
示例：
{examples}
是否依赖外部服务：{card.requires_external}
风险等级：{card.risk_level}
"""
        )

    return "\n".join(parts)


TOOL_DESCRIPTIONS = render_tool_descriptions()