"""에이전트: 상태 · 노드 · 조건 분기 · 그래프 조립 · 실행 헬퍼."""

from __future__ import annotations

import hashlib
import operator
from datetime import date
from typing import Annotated, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from . import config
from .config import MAX_GENERATIONS, MAX_REWRITES, web_search_available
from .knowledge import get_vectorstore, vectorstore_ready
from .llm import ask_structured, escape_braces, get_llm, make_prompt, structured, text_of
from .tools import CALC_TOOL_MAP, CALC_TOOLS

# 이 경로의 답변에는 '법률 자문 아님' 안내를 붙인다
DISCLAIMER_ROUTES = {"vectorstore", "web_search", "calculator"}
CALC_MAX_STEPS = 4   # 계산 도구 호출 반복 최대 횟수


# ─────────────────────────────────────────────────────────────
# 구조화 출력 스키마 (Router / Grader)
# ─────────────────────────────────────────────────────────────
class RouteQuery(BaseModel):
    """사용자 질문을 가장 적합한 처리 경로로 보낸다."""

    datasource: Literal["vectorstore", "web_search", "calculator", "general"] = Field(
        description=(
            "vectorstore: 근로기준법·최저임금법·퇴직급여법 등 법 조문과 권리·의무 해석(해고, 연차, 휴게, 임금체불 등). "
            "web_search: 최신 뉴스, 올해·내년 최저임금 결정, 최근 판례·법 개정처럼 법령 원문에 없는 최신 정보. "
            "calculator: 시급·근무시간·입사일 같은 구체적인 숫자를 주고 주휴수당·월급·퇴직금 금액이나 최저임금 미달 여부를 계산해 달라는 질문. "
            "숫자 없이 받을 수 있는지·요건이 뭔지 묻는 질문은 vectorstore. "
            "general: 인사말이나 노동법과 무관한 질문."
        )
    )


class MultiQuery(BaseModel):
    queries: list[str] = Field(description="벡터 검색에 쓸 서로 다른 관점의 검색 질의 3개")


class GradeDocument(BaseModel):
    relevant: Literal["yes", "no"] = Field(description="문서가 질문에 답하는 데 도움이 되면 yes")


class GradeHallucination(BaseModel):
    # 문제 목록을 먼저 쓰게 한 뒤 판정하게 한다: 판정부터 내리고 사소한 지적으로 'no'를 정당화하는 일을 줄인다.
    problems: list[str] = Field(
        default_factory=list,
        description=(
            "참고자료와 모순되거나 참고자료에 전혀 없는 '핵심 사실'(결론, 숫자, 조문, 요건)만 짧게 나열. "
            "표현 차이, 요약·단순화, 자료의 공식으로 계산한 예시, '자료에서 확인되지 않는다'고 밝힌 문장, "
            "문제가 없다고 판단한 항목은 넣지 않는다. 없으면 빈 목록."
        ),
    )
    grounded: Literal["yes", "no"] = Field(description="problems가 비어 있으면 yes, 하나라도 있으면 no")


class GradeAnswer(BaseModel):
    resolves: Literal["yes", "no"] = Field(description="답변이 질문을 실제로 해결하면 yes")


class RewrittenQuery(BaseModel):
    query: str = Field(description="검색이 더 잘 되도록 다시 쓴 질문")


# ─────────────────────────────────────────────────────────────
# 상태
# ─────────────────────────────────────────────────────────────
class AgentState(TypedDict, total=False):
    question: str                                # 사용자 원 질문
    query: str                                   # 현재 검색 질의(재작성될 수 있음)
    route: str
    documents: list[Document]                    # 법령 검색 결과(평가 통과분)
    web_results: list[Document]
    generation: str
    rewrites: int
    generations: int
    grounded: bool
    verdict: str                                 # check_generation 결과: regenerate / rewrite / end
    trace: Annotated[list[str], operator.add]    # 실행 경로 기록
    feedback: list[str]                          # 환각 검증에서 지적된 주장 (재생성 때 고치도록 전달)
    profile: str                                 # 사용자가 알려준 상황 (예: "사업장 규모: 5인 미만") — 선택
    style: str                                   # 답변 길이: "brief" / "detailed"(기본)
    allow_web: bool                              # 웹 검색 허용 여부 (기본 True)


def web_enabled(state: AgentState) -> bool:
    return web_search_available() and state.get("allow_web", True)


def profile_block(state: AgentState) -> str:
    profile = state.get("profile", "").strip()
    # 질문자는 근로자 본인이다 (사업주로 오해하지 않도록 명시)
    return f"\n\n<사용자 상황 (질문한 근로자 본인의 근무 조건)>\n{profile}\n</사용자 상황>" if profile else ""


def style_rule(state: AgentState) -> str:
    if state.get("style") == "brief":
        return "답변은 핵심만 3~5문장 이내로 짧게 쓰세요. 근거 조문은 꼭 표시하세요."
    return "결론을 먼저 말하고, 근거와 주의할 점을 자세히 설명하세요."


def context_of(state: AgentState) -> list[Document]:
    return state.get("documents", []) + state.get("web_results", [])


def fmt_docs(docs: list[Document]) -> str:
    out = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("url") or d.metadata.get("source", "")
        out.append(f'<doc id={i} source="{src}">\n{d.page_content}\n</doc>')
    return "\n\n".join(out) if out else "(참고자료 없음)"


# ─────────────────────────────────────────────────────────────
# 검색 후처리
# ─────────────────────────────────────────────────────────────
def rrf_merge(result_lists: list[list[Document]], k: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion: 여러 질의의 검색 결과를 하나의 순위로 합친다."""
    scores: dict[str, float] = {}
    pool: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = hashlib.sha256(doc.page_content.encode()).hexdigest()
            pool[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return [pool[key] for key in sorted(scores, key=scores.__getitem__, reverse=True)]


def long_context_reorder(docs: list[Document]) -> list[Document]:
    """LongContextReorder: 관련도 높은 문서를 맨 앞과 맨 뒤에 두어 'Lost in the Middle'을 완화."""
    reordered: list[Document] = []
    for i, doc in enumerate(reversed(docs)):
        if i % 2 == 1:
            reordered.append(doc)
        else:
            reordered.insert(0, doc)
    return reordered


def insufficient_evidence_message(docs: list[Document]) -> str:
    """근거가 없거나 검증에 실패했을 때 내보내는 정직한 안내문 (찾은 조문 목록만 알려준다)."""
    lines = ["참고자료로 확인된 답변을 만들지 못했습니다."]
    refs: list[str] = []
    for d in docs:
        title = d.page_content.splitlines()[0].removeprefix("[웹]").strip() if d.page_content else ""
        url = d.metadata.get("url", "")
        ref = f"{title} ({url})" if url and title else (url or title)  # 웹 자료는 제목과 링크를 함께
        if ref and ref not in refs:
            refs.append(ref)
    if refs:
        lines.append("관련 가능성이 있는 자료:")
        lines += [f"  - {r}" for r in refs[:5]]
    else:
        tips = []
        if not vectorstore_ready():
            tips.append("`python main.py ingest`로 data/ 지식베이스를 인덱싱")
        if not web_search_available():
            tips.append(".env에 TAVILY_API_KEY를 넣어 웹 검색 활성화")
        if tips:
            lines.append("다음을 해 보세요: " + ", ".join(tips))
    lines.append("질문을 더 구체적으로(상황, 사업장 규모, 근무 기간 등) 바꿔 다시 물어보세요.")
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────
# 노드
# ─────────────────────────────────────────────────────────────
def route_question(state: AgentState) -> AgentState:
    """Adaptive RAG: 질문 분석(Query Analysis) 후 경로 결정."""
    prompt = make_prompt("당신은 한국 노동법 상담 시스템의 라우터입니다. 질문을 가장 적합한 경로로 분류하세요.", "{question}")
    result = ask_structured(prompt, RouteQuery, {"question": state["question"]})
    route = result.datasource if result else "vectorstore"
    note = "" if result else " (분류 실패 → 기본 경로)"
    has_kb = vectorstore_ready()
    if route == "web_search" and not web_enabled(state) and has_kb:
        route, note = "vectorstore", " (웹 검색 사용 안 함 → 법령 검색)"
    if route == "vectorstore" and not has_kb:
        route, note = ("web_search", " (벡터DB 없음 → 웹 검색)") if web_enabled(state) else ("vectorstore", " (벡터DB 비어 있음)")
    return {
        "route": route,
        "query": state["question"],
        "rewrites": 0,
        "generations": 0,
        "documents": [],
        "web_results": [],
        "feedback": [],
        "trace": [f"route → {route}{note}"],
    }


def retrieve(state: AgentState) -> AgentState:
    """Advanced RAG: Multi-Query(Pre) → MMR(Retrieval) → RRF + Reorder(Post)."""
    query = state["query"]
    if not vectorstore_ready():
        # 지식베이스가 없으면 재작성 루프를 돌지 않고 바로 다음 단계로 넘긴다.
        return {"documents": [], "rewrites": MAX_REWRITES, "trace": ["retrieve: 벡터DB 비어 있음"]}
    prompt = make_prompt(
        "사용자 질문을 한국 노동법 조문 검색용 질의 3개로 바꾸세요. "
        "구어체를 법률 용어로 바꾸고(예: 알바→단시간근로자, 잘렸다→해고, 월차→연차유급휴가), "
        "관련 법령명이나 개념을 포함해 서로 다른 관점으로 작성하세요.",
        "{query}",
    )
    try:
        result = ask_structured(prompt, MultiQuery, {"query": query + profile_block(state)})
        extra = [q.strip() for q in (result.queries if result else []) if q.strip()][:3]
    except Exception:  # Multi-Query는 보조 기능이라 실패해도 원 질문만으로 검색한다
        extra = []
    queries = list(dict.fromkeys([query, *extra]))  # 같은 질의를 두 번 검색하지 않는다

    vs = get_vectorstore()
    results = [
        vs.max_marginal_relevance_search(q, k=config.MMR_K, fetch_k=config.MMR_FETCH_K, lambda_mult=config.MMR_LAMBDA)
        for q in queries
    ]
    docs = long_context_reorder(rrf_merge(results)[: config.TOP_N])
    return {"documents": docs, "trace": [f"retrieve: 질의 {len(queries)}개 × MMR → 문서 {len(docs)}개"]}


def grade_documents(state: AgentState) -> AgentState:
    """Self-RAG Grade Documents / CRAG 관련성 검토: 관련 없는 문서를 걸러낸다."""
    docs = state.get("documents", [])
    if not docs:
        return {"documents": [], "trace": ["grade_documents: 평가할 문서 없음"]}
    prompt = make_prompt(
        "검색된 법령 문서가 사용자 질문에 답하는 데 필요한 정보를 담고 있는지 평가하세요. 키워드만 겹치고 내용이 무관하면 no.",
        "질문: {question}\n\n문서:\n{document}",
    )
    grader = prompt | structured(GradeDocument)
    verdicts = grader.batch(
        [{"question": state["question"], "document": d.page_content} for d in docs],
        config={"max_concurrency": config.GRADE_CONCURRENCY},
    )
    # 평가 결과를 못 받은 문서(None)는 근거를 잃지 않도록 남겨 둔다. 최종 답변은 환각 검증을 한 번 더 거친다.
    kept = [d for d, v in zip(docs, verdicts, strict=True) if v is None or v.relevant == "yes"]
    return {"documents": kept, "trace": [f"grade_documents: {len(docs)}개 중 {len(kept)}개 관련"]}


def transform_query(state: AgentState) -> AgentState:
    """CRAG/Self-RAG Query Rewrite: 검색이 잘 되도록 질문을 다시 쓴다."""
    prompt = make_prompt(
        "아래 질문으로 법령 검색이 잘 되지 않았습니다. 의도를 유지하면서 구체적인 법률 용어와 쟁점을 담아 다시 쓰세요.",
        "원 질문: {question}\n이전 검색 질의: {query}",
    )
    result = ask_structured(prompt, RewrittenQuery, {"question": state["question"], "query": state["query"]})
    new_query = result.query.strip() if result and result.query.strip() else state["question"]
    n = state.get("rewrites", 0) + 1
    # 이전 질의로 얻은 웹 결과·생성 횟수·검증 지적은 새 질의에 섞이지 않도록 초기화한다.
    return {
        "query": new_query,
        "rewrites": n,
        "web_results": [],
        "generations": 0,
        "feedback": [],
        "trace": [f"transform_query #{n}: {new_query}"],
    }


def web_search(state: AgentState) -> AgentState:
    """Corrective RAG: 지식베이스에 없거나 최신 정보가 필요하면 웹 검색으로 보완."""
    if not web_enabled(state):
        reason = "꺼짐" if web_search_available() else "TAVILY_API_KEY 없음"
        return {"web_results": [], "trace": [f"web_search: {reason} → 건너뜀"]}
    try:
        from tavily import TavilyClient  # 선택 패키지: 없으면 웹 검색만 건너뛴다

        res = TavilyClient(api_key=config.env("TAVILY_API_KEY")).search(
            query=f"{state['query']} 노동법", max_results=4, search_depth="advanced"
        )
        docs = [
            Document(page_content=f"[웹] {r.get('title', '')}\n{r.get('content', '')}", metadata={"url": r.get("url", "")})
            for r in res.get("results", [])
            if r.get("content")
        ]
    except Exception as e:
        return {"web_results": [], "trace": [f"web_search 실패: {type(e).__name__}: {e}"]}
    return {"web_results": docs, "trace": [f"web_search: 결과 {len(docs)}개"]}


def generate(state: AgentState) -> AgentState:
    """Generation: System Prompt + User Input + Context → LLM."""
    context_docs = context_of(state)
    if not context_docs:
        # 근거가 하나도 없으면 LLM이 기억으로 지어내지 않도록 답변 자체를 만들지 않는다.
        return {
            "generation": insufficient_evidence_message([]),
            "generations": MAX_GENERATIONS,
            "trace": ["generate: 참고자료 없음 → 근거 부족 안내"],
        }
    system = (
        "당신은 한국 노동법 상담 에이전트입니다. 오늘 날짜는 {today}입니다.\n"
        "규칙:\n"
        "1. 반드시 <참고자료>에 있는 내용만 근거로 답하세요. 자료에 없는 내용은 추측하지 말고 '자료에서 확인되지 않는다'고 말하세요.\n"
        "2. 법령 근거는 [근로기준법 제55조]처럼, 웹 자료는 (출처: URL)처럼 표시하세요.\n"
        "3. {style}\n"
        "4. 쉬운 말로 설명하고 한국어로 답하세요. 한자나 다른 언어 문자를 섞지 말고 한글로만 쓰세요.\n"
        "5. <사용자 상황>이 있으면 그 상황(사업장 규모, 고용 형태 등)에 맞춰 적용되는 내용과 안 되는 내용을 구분해 답하세요."
    )
    if state.get("generations", 0) > 0:
        system += "\n6. 이전 답변에 자료로 뒷받침되지 않는 내용이 있었습니다. 자료에 명시된 사실만 사용하세요."
        problems = [escape_braces(p) for p in state.get("feedback", [])][:8]
        if problems:
            system += " 특히 다음 주장은 빼거나 자료에 맞게 고치세요:\n" + "\n".join(f"   - {p}" for p in problems)
    prompt = make_prompt(system, "<참고자료>\n{context}\n</참고자료>{profile}\n\n질문: {question}")
    answer = text_of(
        (prompt | get_llm()).invoke(
            {
                "today": date.today().isoformat(),
                "style": style_rule(state),
                "context": fmt_docs(context_docs),
                "profile": profile_block(state),
                "question": state["question"],
            }
        )
    )
    n = state.get("generations", 0) + 1
    return {"generation": answer, "generations": n, "trace": [f"generate #{n} (참고자료 {len(context_docs)}개)"]}


def check_generation(state: AgentState) -> AgentState:
    """Self-RAG: Hallucination Check → Answer Relevance Check. 결과를 verdict로 남긴다."""
    context_docs = context_of(state)
    if not context_docs:
        return {"grounded": False, "verdict": "end", "trace": ["check_generation: 참고자료 없음 → 검증 생략"]}
    if not state.get("generation", "").strip():
        # 빈 답변은 검증할 것이 없다: 재생성 한도 안이면 다시 만들고, 아니면 안내문으로 바꾼다
        if state.get("generations", 0) < MAX_GENERATIONS:
            return {"grounded": False, "verdict": "regenerate", "feedback": [], "trace": ["check_generation: 빈 답변 → 재생성"]}
        return {
            "grounded": False,
            "verdict": "end",
            "generation": insufficient_evidence_message(context_docs),
            "trace": ["check_generation: 빈 답변 → 근거 부족 안내"],
        }

    h_prompt = make_prompt(
        "답변의 핵심 사실(결론, 숫자, 조문, 요건)이 참고자료로 뒷받침되는지 평가하세요.\n"
        "먼저 문제가 되는 핵심 주장을 problems에 나열한 뒤, 그 목록으로 grounded를 정하세요.\n"
        "- 문제: 핵심 사실이 자료와 모순되거나, 자료에 없는 숫자·요건·법 내용을 지어낸 경우.\n"
        "- 문제 아님: 표현 차이, 요약·단순화(예: '4주 평균 1주 15시간'을 '주 15시간'으로 줄여 씀), "
        "질문 속 일상 용어를 자료의 법률 용어로 연결한 것(예: 알바 → 단시간근로자), 자료의 공식에 예시 숫자를 넣어 계산한 것, 자료의 맥락에서 자연스럽게 알 수 있는 내용(예: 기사 날짜로 본 연도), "
        "자료에 없다고 밝히는 문장, 전문가 상담 권유 같은 일반 안내.\n"
        "<사용자 상황>은 사용자가 직접 알려준 사실이므로 근거로 인정합니다.",
        "<참고자료>\n{context}\n</참고자료>{profile}\n\n<답변>\n{generation}\n</답변>",
    )
    h_result = ask_structured(
        h_prompt,
        GradeHallucination,
        {"context": fmt_docs(context_docs), "profile": profile_block(state), "generation": state["generation"]},
    )
    # 판정을 못 받으면 '실패'로 본다: 검증되지 않은 답변을 통과시키지 않는다.
    grounded = h_result is not None and h_result.grounded == "yes"

    if not grounded:
        problems = list(h_result.problems) if h_result else []
        if state.get("generations", 0) < MAX_GENERATIONS:
            return {
                "grounded": False,
                "verdict": "regenerate",
                "feedback": problems,
                "trace": [f"hallucination_check: 실패 → 재생성 (지적 {len(problems)}건)"],
            }
        # 재생성 한도까지 근거를 못 맞췄다면 검증되지 않은 답변을 내보내지 않는다.
        return {
            "grounded": False,
            "verdict": "end",
            "generation": insufficient_evidence_message(context_docs),
            "trace": ["hallucination_check: 한도 도달 → 근거 부족 안내로 대체"],
        }
    trace = ["hallucination_check: 통과"]

    a_prompt = make_prompt("답변이 사용자 질문을 실제로 해결하는지 평가하세요.", "질문: {question}\n\n답변: {generation}")
    a_result = ask_structured(a_prompt, GradeAnswer, {"question": state["question"], "generation": state["generation"]})
    resolves = a_result is None or a_result.resolves == "yes"  # 판정 불가 시 재작성 루프를 돌지 않는다
    can_retry = state.get("route") == "vectorstore" and state.get("rewrites", 0) < MAX_REWRITES and vectorstore_ready()
    if not resolves and can_retry:
        return {"grounded": True, "verdict": "rewrite", "trace": trace + ["relevance_check: 실패 → 질문 재작성"]}
    trace.append(f"relevance_check: {'통과' if resolves else '미흡'}")
    return {"grounded": True, "verdict": "end", "trace": trace}


def calculator(state: AgentState) -> AgentState:
    """Agentic: LLM이 계산 도구를 골라 호출하고 결과를 설명한다."""
    llm = get_llm().bind_tools(CALC_TOOLS)
    messages = [
        SystemMessage(
            content=(
                f"당신은 노동법 임금 계산 도우미입니다. 오늘은 {date.today().isoformat()}입니다. "
                "필요한 도구를 호출해 계산하고, 도구 결과의 수식과 법적 근거를 인용해 쉽게 설명하세요. "
                "계산에 꼭 필요한 값(시급, 근무시간, 입사일 등)이 질문에 없으면 추측하지 말고 무엇이 필요한지 물어보세요. "
                "연도가 없으면 올해 기준으로 계산하세요. 한자를 섞지 말고 한글로 답하세요. " + style_rule(state)
            )
        ),
        HumanMessage(content=state["question"] + profile_block(state)),
    ]
    used: list[str] = []
    for _ in range(CALC_MAX_STEPS):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            fn = CALC_TOOL_MAP.get(call["name"])
            try:
                result = fn.invoke(call["args"]) if fn else f"알 수 없는 도구: {call['name']}"
            except Exception as e:  # 인자 누락·형식 오류는 LLM에 돌려줘 스스로 고치게 한다
                result = f"도구 호출 오류: {e}"
            used.append(call["name"])
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    if isinstance(messages[-1], ToolMessage) or getattr(messages[-1], "tool_calls", None):
        # 반복 한도에 걸려 도구 결과로 끝났다면, 도구 없이 한 번 더 호출해 최종 설명을 만든다.
        messages.append(get_llm().invoke(messages + [HumanMessage(content="지금까지의 계산 결과로 최종 답변을 정리해 주세요.")]))
    return {
        "generation": text_of(messages[-1]).strip()
        or "계산 결과를 정리하지 못했습니다. 시급·근무시간 등을 포함해 다시 질문해 주세요.",
        "grounded": True,
        "trace": [f"calculator: {', '.join(used) or '도구 호출 없음'}"],
    }


def general(state: AgentState) -> AgentState:
    prompt = make_prompt(
        "당신은 한국 노동법 상담 에이전트입니다. 노동법과 무관한 질문에는 짧게 답하고, "
        "근로시간·임금·해고·연차·퇴직금·최저임금 같은 주제를 물어보면 도울 수 있다고 안내하세요.",
        "{question}",
    )
    return {"generation": text_of((prompt | get_llm()).invoke({"question": state["question"]})), "grounded": True, "trace": ["general"]}


# ─────────────────────────────────────────────────────────────
# 조건 분기 (Edges)
# ─────────────────────────────────────────────────────────────
def decide_route(state: AgentState) -> str:
    return {"vectorstore": "retrieve", "web_search": "web_search", "calculator": "calculator"}.get(state["route"], "general")


def decide_after_grading(state: AgentState) -> str:
    """CRAG 분기: 관련 문서 0개 → 질문 재작성(한도 내) 또는 웹 검색 / 부족하면 웹 보완 / 충분하면 생성."""
    n = len(state.get("documents", []))
    if n == 0:
        if state.get("rewrites", 0) < MAX_REWRITES:
            return "transform_query"
        return "web_search" if web_enabled(state) else "generate"
    if n < 2 and web_enabled(state):
        return "web_search"
    return "generate"


def decide_after_check(state: AgentState) -> str:
    return state.get("verdict", "end")


# ─────────────────────────────────────────────────────────────
# 그래프 조립
# ─────────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(AgentState)
    for name, fn in [
        ("route_question", route_question),
        ("retrieve", retrieve),
        ("grade_documents", grade_documents),
        ("transform_query", transform_query),
        ("web_search", web_search),
        ("generate", generate),
        ("check_generation", check_generation),
        ("calculator", calculator),
        ("general", general),
    ]:
        g.add_node(name, fn)

    g.add_edge(START, "route_question")
    g.add_conditional_edges(
        "route_question",
        decide_route,
        {"retrieve": "retrieve", "web_search": "web_search", "calculator": "calculator", "general": "general"},
    )
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges(
        "grade_documents",
        decide_after_grading,
        {"transform_query": "transform_query", "web_search": "web_search", "generate": "generate"},
    )
    g.add_edge("transform_query", "retrieve")
    g.add_edge("web_search", "generate")
    g.add_edge("generate", "check_generation")
    g.add_conditional_edges(
        "check_generation", decide_after_check, {"regenerate": "generate", "rewrite": "transform_query", "end": END}
    )
    g.add_edge("calculator", END)
    g.add_edge("general", END)
    return g.compile()


# ─────────────────────────────────────────────────────────────
# 실행 헬퍼 (CLI·웹 공통)
# ─────────────────────────────────────────────────────────────
EMPTY_ANSWER = "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."


def run_agent(app, question: str, profile: str = "", style: str = "detailed", allow_web: bool = True) -> AgentState:
    state: AgentState = {"question": question, "trace": [], "profile": profile, "style": style, "allow_web": allow_web}
    return app.invoke(state, {"recursion_limit": config.RECURSION_LIMIT})


def answer_text(final: AgentState) -> str:
    return (final.get("generation") or "").strip() or EMPTY_ANSWER


def needs_disclaimer(final: AgentState) -> bool:
    return final.get("route") in DISCLAIMER_ROUTES
