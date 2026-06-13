from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.language_models import BaseChatModel


def deterministic_answer(tool_name: str, tool_result: dict) -> str | None:
    if not tool_result.get("ok"):
        return f"工具调用失败：{tool_result.get('error')}"

    data = tool_result.get("data") or {}

    if tool_name == "current_datetime":
        return (
            f"今天是 {data['date']}，"
            f"星期{data['weekday']}，"
            f"当前时间是 {data['time']}。"
        )

    if tool_name == "calculator":
        return f"{data['expression']} = {data['result']}"

    if tool_name == "job_match_scorer":
        matched = data.get("matched_skills", [])
        missing = data.get("missing_skills", [])
        suggestions = data.get("suggestions", [])
        requirements = data.get("requirements", [])
        company_info = data.get("company_info")

        matched_text = "、".join(matched) if matched else "暂无明显匹配能力"
        missing_text = "、".join(missing) if missing else "暂无明显能力缺口"

        req_text = "\n".join(
            f"- {r}" for r in requirements[:8]
        ) or "未提取到明确岗位要求。"

        suggestion_text = "\n".join(
            f"{i}. {s}" for i, s in enumerate(suggestions, 1)
        ) or "暂无额外建议。"

        company_text = ""
        if company_info:
            if company_info.get("ok"):
                company_text = (
                    "\n\n联网公司信息：已检索公司相关信息，"
                    "并作为轻量参考纳入评分；原始搜索结果不直接展示，避免噪声干扰。"
                )
            else:
                company_text = f"\n\n联网公司信息：获取失败，原因：{company_info.get('error')}"

        return f"""岗位匹配分析结果：

    匹配分：{data.get("score")} / 100
    匹配等级：{data.get("level")}

    评分细节：
    - JD 能力总权重：{data.get("weighted_total")}
    - 简历命中权重：{data.get("weighted_matched")}
    - 公司信息加分：{data.get("company_bonus")}

    已匹配能力维度：
    {matched_text}

    待补足能力维度：
    {missing_text}

    岗位关键要求：
    {req_text}

    优化建议：
    {suggestion_text}
    {company_text}
    """

    return None


async def tool_answer(
    query: str,
    tool_name: str,
    tool_result: dict,
    llm: BaseChatModel,
) -> str:
    direct = deterministic_answer(tool_name, tool_result)
    if direct is not None:
        return direct

    resp = await llm.ainvoke([
        SystemMessage(content="""\
你是工具结果表达助手。
必须严格基于工具结果回答。
不要使用自己的记忆补充实时事实。
"""),
        HumanMessage(content=f"用户问题：{query}\n\n工具名称：{tool_name}\n\n工具结果：{tool_result}"),
    ])

    return resp.content