import re
from collections import defaultdict

from .resume_tools import extract_text_from_resume_pdf
from .company_tools import search_company_info


SKILL_ALIASES: dict[str, list[str]] = {
    "python": ["python"],
    "backend": ["后端", "backend", "api", "接口", "服务端"],
    "frontend": ["前端", "frontend", "react", "vue", "javascript", "typescript"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "docker": ["docker", "容器化", "container"],
    "database": ["mysql", "postgresql", "redis", "mongodb", "数据库"],

    "llm": [
        "llm", "large language model", "大语言模型",
        "openai", "chatgpt", "qwen", "deepseek", "siliconflow",
    ],

    "rag": [
        "rag", "retrieval augmented generation", "检索增强",
        "知识库", "向量检索", "论文问答",
    ],

    "agent": [
        "agent", "ai agent", "智能体", "多智能体",
        "langgraph", "langchain", "tool calling", "function calling",
        "工具调用", "工具系统", "tool router", "tool executor",
        "场景化", "scene router",
    ],

    "vector_db": [
        "milvus", "qdrant", "faiss", "chroma",
        "vector database", "向量数据库", "向量库",
    ],

    "retrieval": [
        "retrieval", "检索", "bm25", "dense retrieval",
        "rerank", "reranker", "重排序", "hybrid search", "混合检索",
    ],

    "evaluation": [
        "eval", "evaluation", "评测", "指标", "recall@k",
        "groundedness", "citation", "引用准确率",
    ],
}


DEFAULT_SKILL_WEIGHTS: dict[str, float] = {
    "python": 1.0,
    "backend": 0.9,
    "frontend": 0.6,
    "fastapi": 0.8,
    "flask": 0.5,
    "docker": 0.6,
    "database": 0.6,

    "llm": 1.3,
    "rag": 1.4,
    "agent": 1.5,
    "vector_db": 1.2,
    "retrieval": 1.2,
    "evaluation": 1.0,
}


def _normalize_text(text: str) -> str:
    return (
        text.lower()
        .replace("，", ",")
        .replace("。", ".")
        .replace("；", ";")
        .replace("：", ":")
    )


def _extract_semantic_skills(text: str) -> dict[str, list[str]]:
    normalized = _normalize_text(text)
    found: dict[str, list[str]] = defaultdict(list)

    for canonical_skill, aliases in SKILL_ALIASES.items():
        for alias in aliases:
            if alias.lower() in normalized:
                found[canonical_skill].append(alias)

    return dict(found)


def _split_requirements(job_description: str) -> list[str]:
    text = job_description.strip()

    numbered = re.split(r"(?:^|\s)(?:\d+[\.\、\)]\s*)", text)
    numbered = [x.strip(" \n\t;；。") for x in numbered if x.strip()]

    if len(numbered) >= 2:
        return numbered[:12]

    lines = [line.strip(" -•\t") for line in text.splitlines() if line.strip()]
    if len(lines) >= 2:
        return lines[:12]

    sentences = re.split(r"[。.!?；;]", text)
    return [s.strip() for s in sentences if s.strip()][:12]


"""
语义匹配评分逻辑：

1. 以 JD 中出现的能力维度作为评分分母。
   这样可以避免“简历技能很多但和岗位无关”导致分数虚高。

2. 每个能力维度有不同权重。
   例如 Agent/RAG/LLM 对 AI Agent 岗位更重要，因此权重高于普通前端或 Docker。

3. 使用语义归一化后的能力维度匹配。
   例如：
   - JD 写 Agent
   - 简历写 LangGraph / 工具调用 / 多智能体
   也算命中 agent 维度。

4. 公司联网信息只作为轻量 bonus。
   搜索结果可能有噪声，因此最多加 5 分，避免实时信息污染主评分。
"""

def _calculate_semantic_score(
    resume_skills: dict[str, list[str]],
    jd_skills: dict[str, list[str]],
    company_info: dict | None = None,
) -> dict:
    jd_skill_names = set(jd_skills.keys())
    resume_skill_names = set(resume_skills.keys())

    if not jd_skill_names:
        return {
            "score": 50,
            "matched_skills": [],
            "missing_skills": [],
            "weighted_total": 0,
            "weighted_matched": 0,
            "company_bonus": 0,
        }

    weighted_total = 0.0
    weighted_matched = 0.0
    matched_skills = []
    missing_skills = []

    for skill in sorted(jd_skill_names):
        weight = DEFAULT_SKILL_WEIGHTS.get(skill, 0.7)
        weighted_total += weight

        if skill in resume_skill_names:
            weighted_matched += weight
            matched_skills.append(skill)
        else:
            missing_skills.append(skill)

    base_score = weighted_matched / weighted_total * 100 if weighted_total else 50

    company_bonus = 0.0
    if company_info and company_info.get("ok"):
        company_text = " ".join(
            (item.get("title", "") + " " + item.get("content", ""))
            for item in company_info.get("results", [])
        )
        company_skills = set(_extract_semantic_skills(company_text).keys())
        overlap = company_skills & resume_skill_names

        # 公司信息只做轻量参考，最多 2 分
        company_bonus = min(len(overlap) * 0.8, 2.0)

    final_score = round(min(base_score + company_bonus, 100))

    # 只要还有 JD 明确要求但简历未覆盖的能力，就不允许满分
    if missing_skills:
        final_score = min(final_score, 94)

    return {
        "score": final_score,
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "weighted_total": round(weighted_total, 2),
        "weighted_matched": round(weighted_matched, 2),
        "company_bonus": round(company_bonus, 2),
    }


def _build_suggestions(missing_skills: list[str], matched_skills: list[str]) -> list[str]:
    suggestions = []

    if "agent" in missing_skills:
        suggestions.append("补充 Agent 相关表述，例如场景化 Tool Router、工具选择、工具执行、工具结果表达、反思重试。")

    if "llm" in missing_skills:
        suggestions.append("补充 LLM 工程经验，例如模型调用、结构化输出、提示词约束、流式生成或异常兜底。")

    if "rag" in missing_skills:
        suggestions.append("突出 RAG 链路，包括文档解析、向量检索、重排序、引用生成、答案 groundedness。")

    if "vector_db" in missing_skills:
        suggestions.append("补充向量数据库经验，例如 Milvus、Qdrant、FAISS 的索引、召回、过滤和性能优化。")

    if "retrieval" in missing_skills:
        suggestions.append("补充检索优化细节，例如 BM25 + Dense 混合检索、RRF 融合、CrossEncoder 重排序。")

    if "evaluation" in missing_skills:
        suggestions.append("补充评测闭环，例如 recall@k、引用准确率、工具调用成功率、回答 groundedness。")

    if "agent" in matched_skills and "rag" in matched_skills:
        suggestions.append("你已经具备 Agent + RAG 项目基础，建议把项目难点从“搭建系统”改写为“工具误调用、检索噪声、引用可信度、评测闭环”等工程问题。")

    if not suggestions:
        suggestions.append("整体匹配度较好，建议补充更多量化结果，例如延迟、召回率、工具成功率或评测指标。")

    return suggestions


def job_match_scorer(
    job_description: str,
    resume_pdf_path: str = "",
    resume_text: str = "",
    company_name: str = "",
    position_name: str = "",
    enable_company_search: bool = True,
) -> dict:
    if resume_pdf_path:
        resume_data = extract_text_from_resume_pdf(resume_pdf_path)
        resume_text = resume_data["text"]

    if not resume_text.strip():
        raise ValueError("resume_pdf_path or resume_text is required")

    if not job_description.strip():
        raise ValueError("job_description is required")

    resume_skills = _extract_semantic_skills(resume_text)
    jd_skills = _extract_semantic_skills(job_description)
    requirements = _split_requirements(job_description)

    company_info = None
    if enable_company_search and company_name:
        company_info = search_company_info(company_name, position_name)

    score_data = _calculate_semantic_score(
        resume_skills=resume_skills,
        jd_skills=jd_skills,
        company_info=company_info,
    )

    score = score_data["score"]

    if score >= 80:
        level = "strong_match"
    elif score >= 60:
        level = "medium_match"
    else:
        level = "weak_match"

    suggestions = _build_suggestions(
        missing_skills=score_data["missing_skills"],
        matched_skills=score_data["matched_skills"],
    )

    return {
        "score": score,
        "level": level,
        "resume_pdf_path": resume_pdf_path,
        "company_name": company_name,
        "position_name": position_name,
        "resume_skills": resume_skills,
        "jd_skills": jd_skills,
        "matched_skills": score_data["matched_skills"],
        "missing_skills": score_data["missing_skills"],
        "weighted_total": score_data["weighted_total"],
        "weighted_matched": score_data["weighted_matched"],
        "company_bonus": score_data["company_bonus"],
        "requirements": requirements,
        "suggestions": suggestions,
        "company_info": company_info,
    }