from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.language_models import BaseChatModel

from .schemas import SceneDecision, ToolDecision
from .registry import TOOL_REGISTRY, render_tool_descriptions
from .scenes import SCENE_CARDS, get_scene_tools, render_scene_descriptions


SCENE_ROUTER_PROMPT = """\
你是场景路由器。

你的任务：
根据用户问题，选择最合适的工具场景。

规则：
1. 只选择场景，不要回答用户问题。
2. 如果没有合适场景，返回 scene_name="none"。
3. 不要编造场景。
4. 只能从下面的场景中选择。

可用场景：

{scene_descriptions}
"""


TOOL_ROUTER_PROMPT = """\
你是工具路由器。

你的任务：
在当前场景允许的工具列表中，选择最适合解决用户问题的一个工具，并提取参数。

规则：
1. 只负责选择工具和提取参数，不要回答用户问题。
2. 如果当前场景下没有合适工具，返回 tool_name="none"。
3. 不要选择工具列表之外的工具。
4. 不要编造未知参数。
5. 如果上下文中已经提供了参数，例如 resume_pdf_path，可以直接使用。
6. 如果用户问题中包含岗位 JD，请把完整 JD 放入 job_description。
7. 如果用户提到公司名，请提取 company_name。
8. 如果用户提到岗位名，请提取 position_name。

当前场景：{scene_name}

上下文中已知参数：
{context}

可用工具：

{tool_descriptions}
"""


async def select_scene(query: str, llm: BaseChatModel) -> SceneDecision:
    structured_llm = llm.with_structured_output(SceneDecision)

    prompt = SCENE_ROUTER_PROMPT.format(
        scene_descriptions=render_scene_descriptions()
    )

    try:
        decision: SceneDecision = await structured_llm.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=query),
        ])

        if decision.scene_name not in SCENE_CARDS and decision.scene_name != "none":
            return SceneDecision(scene_name="none", reason="invalid scene")

        return decision

    except Exception:
        return SceneDecision(scene_name="none", reason="scene routing failed")


def _inject_context_args(tool_name: str, args: dict, context: dict | None) -> dict:
    context = context or {}
    args = dict(args or {})

    if tool_name == "job_match_scorer":
        resume_pdf_path = context.get("resume_pdf_path")
        if resume_pdf_path and not args.get("resume_pdf_path"):
            args["resume_pdf_path"] = resume_pdf_path

        if "enable_company_search" not in args:
            args["enable_company_search"] = True

    return args


async def select_tool(
    query: str,
    llm: BaseChatModel,
    scene_name: str | None = None,
    context: dict | None = None,
) -> ToolDecision:
    if scene_name is None:
        scene_decision = await select_scene(query, llm)
        scene_name = scene_decision.scene_name

    if scene_name == "none":
        return ToolDecision(tool_name="none", args={}, reason="no suitable scene")

    scene_tools = get_scene_tools(scene_name)
    allowed_tool_names = set(scene_tools.keys())

    if not allowed_tool_names:
        return ToolDecision(tool_name="none", args={}, reason="scene has no tools")

    structured_llm = llm.with_structured_output(ToolDecision)

    prompt = TOOL_ROUTER_PROMPT.format(
        scene_name=scene_name,
        context=context or {},
        tool_descriptions=render_tool_descriptions(list(allowed_tool_names)),
    )

    try:
        decision: ToolDecision = await structured_llm.ainvoke([
            SystemMessage(content=prompt),
            HumanMessage(content=query),
        ])

        if decision.tool_name not in allowed_tool_names:
            return ToolDecision(tool_name="none", args={}, reason="tool not allowed in selected scene")

        if decision.tool_name not in TOOL_REGISTRY:
            return ToolDecision(tool_name="none", args={}, reason="tool not registered")

        decision.args = _inject_context_args(decision.tool_name, decision.args, context)

        return decision

    except Exception:
        return ToolDecision(tool_name="none", args={}, reason="tool routing failed")