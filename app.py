"""노동법 상담 에이전트 웹 버전 (Streamlit)

실행:  streamlit run app.py
에이전트 로직은 main.py를 그대로 사용한다.
"""

from __future__ import annotations

import streamlit as st

import main as agent

st.set_page_config(page_title="노동법 상담 에이전트", page_icon="⚖️", layout="centered")

EXAMPLES = [
    "알바인데 주휴수당 받을 수 있어?",
    "5인 미만 사업장도 부당해고 구제신청 할 수 있어?",
    "시급 10320원에 주 20시간 일하면 월급이 얼마야?",
    "2023-03-02 입사, 2025-03-02 퇴사, 3개월 급여 900만원이면 퇴직금은?",
]
ROUTE_LABELS = {
    "vectorstore": "📚 법령 검색",
    "web_search": "🌐 웹 검색",
    "calculator": "🧮 계산기",
    "general": "💬 일반 대화",
}


@st.cache_resource(show_spinner="지식베이스를 준비하는 중입니다 (처음 한 번만)...")
def load_app():
    """인덱스 확인·구축과 그래프 컴파일은 서버 프로세스당 한 번만 한다."""
    agent.ensure_index()
    return agent.build_graph()


def run_question(app, question: str) -> dict:
    final = app.invoke({"question": question, "trace": []}, {"recursion_limit": 50})
    text = final.get("generation", "") or "답변을 만들지 못했습니다. 질문을 바꿔 다시 시도해 주세요."
    route = final.get("route", "")
    return {
        "content": text,
        "route": route,
        "trace": final.get("trace", []),
        "disclaimer": route in {"vectorstore", "web_search", "calculator"},
    }


def render_assistant(msg: dict) -> None:
    st.markdown(msg["content"])
    if msg.get("disclaimer"):
        st.caption(agent.DISCLAIMER)
    if msg.get("trace"):
        label = ROUTE_LABELS.get(msg.get("route", ""), "실행 경로")
        with st.expander(f"실행 경로 · {label}"):
            for step in msg["trace"]:
                st.markdown(f"- `{step}`")


# ── 사이드바 ────────────────────────────────────────────────
with st.sidebar:
    st.header("⚖️ 노동법 상담 에이전트")
    st.caption("근로기준법·최저임금법·퇴직급여법 등 내장 지식베이스를 근거로 답하는 RAG 에이전트입니다.")
    st.divider()
    st.markdown("**설정**")
    st.markdown(f"- LLM: `{agent.LLM_MODEL}`\n- 임베딩: `{agent.EMBEDDING_MODEL}`")
    st.markdown(f"- 웹 검색: {'켜짐' if agent.web_search_available() else '꺼짐 (TAVILY_API_KEY 없음)'}")
    show_trace = st.toggle("실행 경로 보기", value=True)
    if st.button("대화 지우기", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ── 본문 ────────────────────────────────────────────────────
st.title("노동법 상담")

if not agent.API_KEY:
    st.error("BAZE_API_KEY가 없습니다. `.env`에 키를 넣고 다시 실행하세요.")
    st.stop()
if agent.os.getenv("BAZE_API_KEY") and not agent.BASE_URL:
    st.error("BAZE_BASE_URL이 없습니다. `.env`에 Baze API 주소를 넣고 다시 실행하세요.")
    st.stop()

try:
    app = load_app()
except Exception as e:  # 인덱싱 실패(키·네트워크 등)는 캐시되지 않으므로 새로고침하면 다시 시도한다
    st.error(f"지식베이스 준비 실패: {agent.describe_error(e)}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []

if not st.session_state.messages:
    st.info("임금, 근로시간, 해고, 연차, 퇴직금, 최저임금 등 궁금한 점을 물어보세요.")
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state.pending = ex
            st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            render_assistant(msg if show_trace else {**msg, "trace": []})
        else:
            st.markdown(msg["content"])

question = st.chat_input("질문을 입력하세요") or st.session_state.pop("pending", None)
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("법령을 찾아보고 답변을 검증하는 중..."):
            try:
                msg = {"role": "assistant", **run_question(app, question)}
            except Exception as e:
                msg = {"role": "assistant", "content": f"⚠️ {agent.describe_error(e)}", "route": "", "trace": []}
        render_assistant(msg if show_trace else {**msg, "trace": []})
    st.session_state.messages.append(msg)
