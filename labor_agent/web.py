"""웹 UI (Streamlit) — `streamlit run app.py` 또는 `streamlit run main.py`."""

from __future__ import annotations

import hmac
import sys
from datetime import date, datetime

from . import config
from .graph import EMPTY_ANSWER, answer_text, build_graph, needs_disclaimer, run_agent
from .knowledge import ensure_index, knowledge_files
from .llm import describe_error

EXAMPLES = [
    "알바인데 주휴수당 받을 수 있어?",
    "5인 미만 사업장도 부당해고 구제신청 할 수 있어?",
    "시급 10320원에 주 20시간 일하면 월급이 얼마야?",
    "2023-03-02 입사, 2025-03-02 퇴사, 3개월 급여 900만원이면 퇴직금은?",
]
NOT_SELECTED = "선택 안 함"
WORKPLACE_SIZES = [NOT_SELECTED, "상시 5명 이상", "상시 4명 이하 (5인 미만)"]
EMPLOYMENT_TYPES = [NOT_SELECTED, "정규직", "계약직 (기간제)", "단시간 (아르바이트·파트타임)", "일용직", "파견·용역"]
TENURES = [NOT_SELECTED, "1년 미만", "1년 이상 ~ 3년 미만", "3년 이상"]
STYLES = {"자세히": "detailed", "핵심만 간단히": "brief"}
HELP_LINKS = """
- 고용노동부 고객상담센터 ☎ **1350**
- 대한법률구조공단 ☎ **132**
- [고용노동부 누리집](https://www.moel.go.kr)
"""


def running_in_streamlit() -> bool:
    if "streamlit" not in sys.modules:  # streamlit run으로 실행됐다면 이미 불러와져 있다
        return False
    try:
        from streamlit.runtime import exists

        return exists()
    except Exception:
        return False


def build_profile(size: str, employment: str, tenure: str) -> str:
    items = [("사업장 규모", size), ("고용 형태", employment), ("근속 기간", tenure)]
    return "\n".join(f"{k}: {v}" for k, v in items if v != NOT_SELECTED)


def export_chat(messages: list[dict]) -> str:
    lines = [f"노동법 상담 기록 ({datetime.now():%Y-%m-%d %H:%M})", ""]
    for m in messages:
        lines += [("[질문] " if m["role"] == "user" else "[답변] ") + m["content"], ""]
    lines.append(config.DISCLAIMER)
    return "\n".join(lines)


def _log(message: str) -> None:
    """원인은 화면 대신 서버 로그에만 남긴다 (모델·API 같은 내부 정보 숨김)."""
    print(message, file=sys.stderr)


def run_web_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="노동법 상담", page_icon="⚖️", layout="centered")

    @st.cache_resource(show_spinner="상담 준비 중입니다...")
    def load_app():
        """인덱스 확인·구축과 그래프 컴파일은 서버 프로세스당 한 번만 한다."""
        ensure_index()
        return build_graph()

    st.session_state.setdefault("messages", [])

    # ── 선택: APP_PASSWORD를 설정하면 비밀번호를 아는 사람만 쓸 수 있다 (공개 배포 시 API 사용료 보호)
    password = config.env("APP_PASSWORD")
    if password and not st.session_state.get("authed"):
        st.title("노동법 상담", anchor=False)
        with st.form("login"):
            entered = st.text_input("비밀번호", type="password")
            if st.form_submit_button("입장", width="stretch"):
                if hmac.compare_digest(entered.encode(), password.encode()):
                    st.session_state.authed = True
                    st.rerun()
                st.error("비밀번호가 맞지 않습니다.")
        st.stop()

    # ── 사이드바: 사용자가 실제로 쓰는 설정만 둔다
    with st.sidebar:
        st.header("⚖️ 노동법 상담", anchor=False)
        st.caption("임금·근로시간·해고·연차·퇴직금 궁금증을 법령 근거와 함께 알려드립니다.")

        st.subheader("내 근로 정보", anchor=False)
        st.caption("알려주시면 상황에 맞춰 답변합니다. (선택)")
        size = st.selectbox("사업장 규모", WORKPLACE_SIZES)
        employment = st.selectbox("고용 형태", EMPLOYMENT_TYPES)
        tenure = st.selectbox("근속 기간", TENURES)

        st.subheader("답변 설정", anchor=False)
        style = st.radio("답변 길이", list(STYLES), horizontal=True)
        web_ok = config.web_search_available()
        allow_web = st.toggle(
            "최신 정보 웹 검색",
            value=web_ok,
            disabled=not web_ok,
            help="법령 자료에 없는 최신 소식(최저임금 결정, 법 개정 등)을 웹에서 함께 찾아봅니다."
            if web_ok
            else "현재 웹 검색을 사용할 수 없습니다.",
        )

        st.divider()
        export_slot = st.empty()  # 답변이 끝난 뒤 채운다 (첫 답변 직후에도 바로 보이도록)
        if st.button("새 상담 시작", width="stretch"):
            st.session_state.messages = []
            st.session_state.pop("pending", None)
            st.rerun()

        st.subheader("도움받을 곳", anchor=False)
        st.markdown(HELP_LINKS)

    # ── 본문
    st.title("노동법 상담", anchor=False)

    if problem := config.config_problem():
        st.error("상담 서비스를 준비하지 못했습니다. 관리자에게 문의해 주세요.")
        _log(f"[!] {problem}")
        st.stop()
    if not knowledge_files():
        _log(f"[!] 지식베이스 파일 없음: {config.DATA_DIR / config.KB_FILENAME} 또는 {config.BASE_DIR / config.KB_FILENAME}")

    try:
        app = load_app()
    except Exception as e:  # 실패는 캐시되지 않으므로 새로고침하면 다시 시도한다
        st.error("상담 서비스를 준비하지 못했습니다. 잠시 후 새로고침해 주세요.")
        _log(f"[!] 지식베이스 준비 실패: {describe_error(e)}")
        st.stop()

    if not st.session_state.messages:
        st.info("궁금한 점을 입력하거나 아래 예시를 눌러 보세요. 왼쪽에서 내 근로 정보를 고르면 더 정확하게 답변합니다.")
        cols = st.columns(2)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 2].button(ex, key=f"ex{i}", width="stretch"):
                st.session_state.pending = ex
                st.rerun()

    def render_assistant(msg: dict) -> None:
        st.markdown(msg["content"])
        if msg.get("disclaimer"):
            st.caption(config.DISCLAIMER)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_assistant(msg)
            else:
                st.markdown(msg["content"])

    # 입력창에 친 질문이 예시 버튼보다 우선한다. 남은 예시는 버려서 다음 실행에 끼어들지 않게 한다.
    typed = st.chat_input("예: 수습기간에도 최저임금을 다 받아야 하나요?")
    pending = st.session_state.pop("pending", None)
    question = (typed or pending or "").strip()
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("관련 법령을 찾아 답변을 준비하고 있어요..."):
                try:
                    final = run_agent(
                        app,
                        question,
                        profile=build_profile(size, employment, tenure),
                        style=STYLES.get(style, "detailed"),
                        allow_web=allow_web,
                    )
                    text = answer_text(final)
                    msg = {"role": "assistant", "content": text, "disclaimer": text != EMPTY_ANSWER and needs_disclaimer(final)}
                    _log(f"[trace] {' | '.join(final.get('trace', []))}")  # 실행 경로는 로그로만
                except Exception as e:
                    _log(f"[!] 답변 실패: {describe_error(e)}")
                    msg = {"role": "assistant", "content": "⚠️ 일시적인 오류로 답변하지 못했습니다. 잠시 후 다시 시도해 주세요."}
            render_assistant(msg)
        st.session_state.messages.append(msg)

    if st.session_state.messages:
        export_slot.download_button(
            "상담 내용 저장",
            export_chat(st.session_state.messages),
            file_name=f"노동법상담_{date.today():%Y%m%d}.txt",
            width="stretch",
        )
