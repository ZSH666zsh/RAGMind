from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ToolCard:
    name: str
    scene: str
    description: str
    parameters: dict[str, str]
    examples: list[str] = field(default_factory=list)
    requires_external: bool = False
    risk_level: str = "low"


TOOL_CARDS: dict[str, ToolCard] = {
    "current_datetime": ToolCard(
        name="current_datetime",
        scene="runtime",
        description="查询当前日期、当前时间、今天几号、星期几。",
        parameters={
            "timezone": "时区字符串，例如 Asia/Shanghai，默认 Asia/Shanghai。"
        },
        examples=[
            "今天几号？",
            "现在几点？",
            "今天星期几？",
        ],
    ),

    "calculator": ToolCard(
        name="calculator",
        scene="math",
        description="执行安全的数学表达式计算，包括加减乘除、幂运算、取模。",
        parameters={
            "expression": "数学表达式，例如 1+2*3、(10+5)/3、2**10。"
        },
        examples=[
            "1+2*3 等于多少？",
            "帮我算一下 (10+5)/3",
        ],
    ),

    "job_match_scorer": ToolCard(
    name="job_match_scorer",
    scene="job_search",
    description=(
        "分析上传的简历 PDF 与岗位 JD 的匹配度。"
        "支持语义能力维度匹配、岗位要求提取、技能缺口分析、简历优化建议。"
        "如果提供 company_name，可联网搜索公司实时信息并作为轻量加分参考。"
    ),
    parameters={
        "resume_pdf_path": "上传简历 PDF 在后端的文件路径。优先使用。",
        "resume_text": "简历文本。仅在没有 resume_pdf_path 时使用。",
        "job_description": "岗位 JD、招聘要求或岗位描述。",
        "company_name": "公司名称，可选。如果提供，将联网搜索公司信息。",
        "position_name": "岗位名称，可选。",
        "enable_company_search": "是否启用联网公司信息搜索，默认 true。",
    },
    examples=[
        "帮我分析这个岗位和我上传的简历匹配吗？",
        "根据这份 JD 和我的简历 PDF，分析我还缺什么能力",
        "帮我结合字节跳动这个 AI Agent 实习岗位分析简历匹配度",
    ],
    requires_external=True,
    risk_level="medium",
),
}