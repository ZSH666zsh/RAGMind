from dataclasses import dataclass, field

from .tool_cards import TOOL_CARDS


@dataclass(frozen=True)
class SceneCard:
    name: str
    description: str
    tool_names: list[str]
    examples: list[str] = field(default_factory=list)


SCENE_CARDS: dict[str, SceneCard] = {
    "runtime": SceneCard(
        name="runtime",
        description="处理当前时间、日期、星期、运行时环境信息等问题。",
        tool_names=["current_datetime"],
        examples=[
            "今天几号？",
            "现在几点？",
        ],
    ),

    "math": SceneCard(
        name="math",
        description="处理确定性的数学计算、表达式求值问题。",
        tool_names=["calculator"],
        examples=[
            "1+2*3 等于多少？",
            "帮我算一下 (10+5)/3",
        ],
    ),

    "job_search": SceneCard(
        name="job_search",
        description=(
            "处理求职 Agent 场景，包括上传简历 PDF 分析、岗位 JD 匹配、公司信息搜索、"
            "技能缺口分析、简历优化和面试准备。"
        ),
        tool_names=[
            "job_match_scorer",
        ],
        examples=[
            "帮我看看这个岗位和我上传的简历匹配吗？",
            "根据 JD 和简历 PDF 分析我还缺什么技能",
            "结合公司信息帮我分析这个岗位值不值得投",
        ],
    ),
}


def get_scene_tools(scene_name: str) -> dict:
    scene = SCENE_CARDS.get(scene_name)
    if scene is None:
        return {}

    return {
        name: TOOL_CARDS[name]
        for name in scene.tool_names
        if name in TOOL_CARDS
    }


def render_scene_descriptions() -> str:
    parts = []
    for scene in SCENE_CARDS.values():
        examples = "\n".join(f"  - {x}" for x in scene.examples)
        parts.append(
            f"""场景名称：{scene.name}
用途：{scene.description}
可用工具：{", ".join(scene.tool_names)}
示例：
{examples}
"""
        )
    return "\n".join(parts)
