"""설정: 환경 변수 읽기, API 제공자 자동 선택, 상수."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent   # 프로젝트 루트 (main.py, app.py가 있는 곳)
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "vector_db"
KB_FILENAME = "labor_law_kb.md"

# 실행 위치(cwd)와 관계없이 프로젝트 루트의 .env를 읽는다.
# override=True: 컴퓨터 전체에 같은 이름의 환경 변수가 있어도 이 프로젝트에서는 .env 값을 우선한다.
# (.env는 이 프로젝트 프로세스 안에서만 적용되며, 다른 프로젝트나 시스템 환경 변수는 바꾸지 않는다)
load_dotenv(BASE_DIR / ".env", override=True)


def _load_streamlit_secrets() -> None:
    """Streamlit Cloud 배포 시 Secrets(.streamlit/secrets.toml)에 넣은 키를 환경 변수로 옮긴다.
    이미 있는 환경 변수는 덮어쓰지 않는다. CLI 실행 때는 streamlit을 불러오지 않는다(시작 속도)."""
    if "streamlit" not in sys.modules:
        return
    try:
        import streamlit as st
        from streamlit.runtime import exists

        if not exists():
            return
        for key, value in st.secrets.to_dict().items():
            if isinstance(value, (str, int, float)) and not os.getenv(key):
                os.environ[key] = str(value)
    except Exception:  # secrets.toml이 없거나 형식이 틀려도 앱은 계속 뜨게 한다
        pass


_load_streamlit_secrets()

# Windows 콘솔에서 한글이 깨지지 않도록 출력 인코딩을 UTF-8로 맞춘다.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass


def env(*names: str, default: str = "") -> str:
    """여러 환경 변수 중 처음으로 값이 있는 것을 돌려준다."""
    for name in names:
        value = (os.getenv(name) or "").strip()
        if value:
            return value
    return default


def select_provider() -> tuple[str, str, str | None]:
    """사용할 API를 환경 변수로 자동 선택한다. 키·주소가 '짝으로 다 갖춰진' 것만 고른다 (위에서부터 우선).
      baze   : BAZE_API_KEY + BAZE_BASE_URL                       (Baze 게이트웨이, OpenAI 호환)
      azure  : AOAI_ENDPOINT + AOAI_API_KEY                       (Azure OpenAI, 과제 실습 환경)
               또는 AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY   (서로 다른 이름끼리는 섞지 않는다)
      openai : OPENAI_API_KEY (+ OPENAI_BASE_URL)
    """
    if env("BAZE_API_KEY") and env("BAZE_BASE_URL"):
        return "baze", env("BAZE_API_KEY"), env("BAZE_BASE_URL")
    for endpoint, key in (("AOAI_ENDPOINT", "AOAI_API_KEY"), ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY")):
        if env(endpoint) and env(key):
            return "azure", env(key), env(endpoint)
    if env("OPENAI_API_KEY"):
        return "openai", env("OPENAI_API_KEY"), env("OPENAI_BASE_URL") or None
    if env("BAZE_API_KEY"):  # 주소만 빠진 경우: config_problem()이 무엇이 빠졌는지 알려준다
        return "baze", env("BAZE_API_KEY"), None
    return "openai", "", None


PROVIDER, API_KEY, BASE_URL = select_provider()

if PROVIDER == "azure":
    # Azure는 모델명 대신 '배포 이름'으로 호출한다.
    LLM_MODEL = env("LLM_MODEL", "AOAI_DEPLOY_GPT4O_MINI", default="gpt-4o-mini")
    EMBEDDING_MODEL = env("EMBEDDING_MODEL", "AOAI_DEPLOY_EMBED_3_SMALL", default="text-embedding-3-small")
    AZURE_API_VERSION = env("AOAI_API_VERSION", "OPENAI_API_VERSION", "AZURE_OPENAI_API_VERSION", default="2024-10-21")
else:
    LLM_MODEL = env("LLM_MODEL", default="gpt-4o-mini")
    EMBEDDING_MODEL = env("EMBEDDING_MODEL", default="text-embedding-3-small")
    AZURE_API_VERSION = ""


def config_problem() -> str | None:
    """API 설정이 빠졌으면 안내문을, 문제없으면 None을 돌려준다."""
    if not API_KEY:
        return (
            "API 키가 없습니다. 다음 중 하나를 환경 변수나 .env에 넣어주세요: "
            "BAZE_API_KEY+BAZE_BASE_URL / AOAI_ENDPOINT+AOAI_API_KEY (Azure) / OPENAI_API_KEY"
        )
    if PROVIDER == "baze" and not BASE_URL:
        return "BAZE_BASE_URL이 없습니다. .env에 Baze API 주소(예: https://.../v1/gateway)를 넣어주세요."
    return None


def web_search_available() -> bool:
    return bool(env("TAVILY_API_KEY"))


# ── 검색·생성 파라미터
CHUNK_SIZE = 1000          # 조문이 이보다 길면 하위 청크로 다시 분할
CHUNK_OVERLAP = 150
MMR_K = 4                  # 쿼리 하나당 MMR로 가져올 문서 수
MMR_FETCH_K = 12           # MMR 후보군 크기
MMR_LAMBDA = 0.6           # 1에 가까울수록 관련성, 0에 가까울수록 다양성
TOP_N = 6                  # 재정렬 후 LLM에 넘길 최대 문서 수
MAX_REWRITES = 2           # 질문 재작성(재검색) 최대 횟수
MAX_GENERATIONS = 2        # 환각 검증 실패 시 재생성 최대 횟수
EMBED_BATCH = 100          # 임베딩 API 한 번에 보낼 청크 수
GRADE_CONCURRENCY = 4      # 문서 관련성 평가 동시 요청 수 (요청 한도 429 방지)
RECURSION_LIMIT = 50       # 재작성 2회 × (검색·평가·생성·검증 + 재생성) 최악 경로도 이 안에 끝난다

# 연도별 최저임금(시급, 원). 매년 8월 고시 → 이듬해 1월 1일 시행.
# 표에 없는 연도는 웹 검색으로 확인하도록 안내한다.
MINIMUM_WAGE = {2023: 9_620, 2024: 9_860, 2025: 10_030, 2026: 10_320}

DISCLAIMER = "※ 이 답변은 일반적인 법령 정보이며 법률 자문이 아닙니다. 구체적인 사안은 고용노동부(국번 없이 1350)나 노무사와 상담하세요."
