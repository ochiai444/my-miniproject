"""
노동법 상담 에이전트 (Labor Law RAG Agent)

RAG Essentials 강의에서 다룬 기법을 하나의 LangGraph 에이전트로 묶은 미니 프로젝트.

  [Knowledge Base]  내장 지식베이스(data/labor_law_kb.md) → 법령별·조문(제N조) 단위 Semantic Chunking
                    + 메타데이터 → OpenAI Embedding → FAISS(Flat Index, 코사인) 인덱싱 (자동, 변경 감지)
  [Adaptive RAG]    질문 분석 후 vectorstore / web_search / calculator / general 로 라우팅
  [Advanced RAG]    Pre-Retrieval : Multi-Query(질문 재작성·법률 용어 변환)
                    Retrieval     : MMR 검색 (중복 줄이고 다양성 확보)
                    Post-Retrieval: RRF 재정렬 + LongContextReorder
  [Corrective RAG]  관련 문서가 없거나 부족하면 질문 재작성 → 웹 검색으로 보완
  [Self-RAG]        Grade Documents → Hallucination Check → Answer Relevance Check
  [Agentic]         주휴수당·퇴직금·월급 환산·최저임금 위반 여부 계산 도구 호출

사용법:
  python main.py chat              # 대화형 상담 (처음 실행 시 지식베이스 자동 인덱싱)
  python main.py ask "질문"        # 한 번만 질문
  python main.py graph             # 에이전트 그래프(Mermaid) 출력
  python main.py ingest            # 벡터DB 강제 재구축
"""

from __future__ import annotations

import argparse
import hashlib
import json
import operator
import os
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import END, START, StateGraph

load_dotenv()

# Windows 콘솔에서 한글이 깨지지 않도록 출력 인코딩을 UTF-8로 맞춘다.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

# ─────────────────────────────────────────────────────────────
# 설정
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_DIR = BASE_DIR / "vector_db"

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

CHUNK_SIZE = 1000          # 조문이 이보다 길면 하위 청크로 다시 분할
CHUNK_OVERLAP = 150
MMR_K = 4                  # 쿼리 하나당 MMR로 가져올 문서 수
MMR_FETCH_K = 12           # MMR 후보군 크기
TOP_N = 6                  # 재정렬 후 LLM에 넘길 최대 문서 수
MAX_REWRITES = 2           # 질문 재작성(재검색) 최대 횟수
MAX_GENERATIONS = 2        # 환각 검증 실패 시 재생성 최대 횟수

# 연도별 최저임금(시급, 원). 매년 8월 고시 → 이듬해 1월 1일 시행.
# 표에 없는 연도는 웹 검색으로 확인하도록 안내한다.
MINIMUM_WAGE = {2023: 9_620, 2024: 9_860, 2025: 10_030, 2026: 10_320}

DISCLAIMER = "※ 이 답변은 일반적인 법령 정보이며 법률 자문이 아닙니다. 구체적인 사안은 고용노동부(국번 없이 1350)나 노무사와 상담하세요."


# ─────────────────────────────────────────────────────────────
# 모델 (API 키 없이도 계산기·청킹은 테스트할 수 있도록 지연 생성)
# ─────────────────────────────────────────────────────────────
_llm = None
_embeddings = None
_vectorstore = None


def get_llm():
    global _llm
    if _llm is None:
        from langchain_openai import ChatOpenAI

        # gpt-5 이후·o 시리즈(추론 모델)는 temperature 지정을 거부할 수 있어 기본값을 쓴다.
        reasoning = re.match(r"^(o\d|gpt-[5-9])", LLM_MODEL)
        _llm = ChatOpenAI(model=LLM_MODEL) if reasoning else ChatOpenAI(model=LLM_MODEL, temperature=0)
    return _llm


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        from langchain_openai import OpenAIEmbeddings

        _embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    return _embeddings


class FaissStore:
    """FAISS Flat Index 기반의 작은 벡터 저장소.

    - 벡터를 L2 정규화한 뒤 내적(IndexFlatIP)으로 검색 → 코사인 유사도와 같다.
    - Flat Index는 근사 없이 전수 비교하므로 정확하고, 법령 몇 개(수천 청크) 규모에서는 충분히 빠르다.
    - 문서 본문·메타데이터는 docs.json에 함께 저장한다 (pickle 미사용).
    """

    INDEX_FILE = "index.faiss"
    DOCS_FILE = "docs.json"

    def __init__(self, directory: Path, embeddings):
        self.dir = directory
        self.embeddings = embeddings
        self.index = None
        self.docs: list[Document] = []
        if (directory / self.INDEX_FILE).exists() and (directory / self.DOCS_FILE).exists():
            import faiss
            import numpy as np

            # faiss.read_index는 Windows 한글 경로를 못 여는 경우가 있어 바이트로 읽어 역직렬화한다
            buf = np.frombuffer((directory / self.INDEX_FILE).read_bytes(), dtype="uint8")
            self.index = faiss.deserialize_index(buf)
            raw = json.loads((directory / self.DOCS_FILE).read_text(encoding="utf-8"))
            self.docs = [Document(page_content=d["text"], metadata=d["meta"]) for d in raw]

    def count(self) -> int:
        return 0 if self.index is None else self.index.ntotal

    def build(self, docs: list[Document], vectors: list[list[float]]) -> None:
        """새 인덱스를 임시 파일에 다 쓴 뒤 한 번에 교체한다 (중간 실패 시 기존 인덱스 유지)."""
        import faiss
        import numpy as np

        x = np.asarray(vectors, dtype="float32")
        faiss.normalize_L2(x)
        index = faiss.IndexFlatIP(x.shape[1])
        index.add(x)

        self.dir.mkdir(parents=True, exist_ok=True)
        tmp_index, tmp_docs = self.dir / (self.INDEX_FILE + ".tmp"), self.dir / (self.DOCS_FILE + ".tmp")
        tmp_index.write_bytes(faiss.serialize_index(index).tobytes())
        tmp_docs.write_text(
            json.dumps([{"text": d.page_content, "meta": d.metadata} for d in docs], ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_index, self.dir / self.INDEX_FILE)
        os.replace(tmp_docs, self.dir / self.DOCS_FILE)
        self.index, self.docs = index, docs

    def max_marginal_relevance_search(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5) -> list[Document]:
        """MMR: 질의와의 관련성과 이미 고른 문서와의 차별성을 함께 고려해 k개를 고른다."""
        import faiss
        import numpy as np
        from langchain_core.vectorstores.utils import maximal_marginal_relevance

        if not self.count():
            return []
        q = np.asarray([self.embeddings.embed_query(query)], dtype="float32")
        faiss.normalize_L2(q)
        _, idx = self.index.search(q, min(fetch_k, self.count()))
        cand = [int(i) for i in idx[0] if i >= 0]
        cand_vecs = [self.index.reconstruct(i).tolist() for i in cand]
        picked = maximal_marginal_relevance(q[0], cand_vecs, lambda_mult=lambda_mult, k=min(k, len(cand)))
        return [self.docs[cand[i]] for i in picked]


def get_vectorstore() -> FaissStore:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = FaissStore(DB_DIR, get_embeddings())
    return _vectorstore


def vectorstore_ready() -> bool:
    if not (DB_DIR / FaissStore.INDEX_FILE).exists():
        return False
    try:
        return get_vectorstore().count() > 0
    except Exception:
        return False


def web_search_available() -> bool:
    return bool(os.getenv("TAVILY_API_KEY"))


# ─────────────────────────────────────────────────────────────
# 1. Knowledge Base 구축 : Extract → Split → Embed → Index
# ─────────────────────────────────────────────────────────────
# 한 파일 안에서 법령을 구분하는 마크다운 제목: "# 근로기준법"
LAW_HEADING = re.compile(r"(?m)^#\s+(.+?)\s*$")
# 줄 맨 앞에 오는 "제55조(휴일)" / "제7조의2(…)" / "제5조 삭제 <2020. 5. 26.>" 형태를 조문 시작으로 본다.
# 본문 속 "제2조제1항" 같은 인용은 줄 맨 앞이 아니거나 뒤에 제목·삭제가 없어서 제외된다.
ARTICLE_HEADER = re.compile(r"(?m)^\s*(제\s*\d+\s*조(?:\s*의\s*\d+)?)\s*(?:\(([^)\n]{1,40})\)|(삭제))")
# "부칙 <법률 제20520호, 2024. 10. 22.>" 같은 부칙 시작 줄 (부칙의 제1조가 본칙 제1조와 섞이지 않도록 구분)
ADDENDA_HEADER = re.compile(r"(?m)^\s*부\s*칙(?:\s*<[^>\n]*>)?\s*$")


def extract_text(path: Path) -> str:
    """① Extract Text: 지식베이스 문서(MD·TXT)를 읽고 HTML 주석(작성 안내문)을 제거한다."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return re.sub(r"<!--.*?-->", "", raw, flags=re.S)


def law_name_from_path(path: Path) -> str:
    """'근로기준법(법률)(20251023).md' → '근로기준법'"""
    name = re.sub(r"\(.*?\)", "", path.stem)
    return name.replace("_", " ").strip() or path.stem


def split_by_law(text: str, default_law: str) -> list[tuple[str, str]]:
    """'# 근로기준법' 같은 마크다운 제목으로 한 파일 안의 여러 법령을 나눈다. 제목이 없으면 파일명이 법령명."""
    heads = list(LAW_HEADING.finditer(text))
    if not heads:
        return [(default_law, text)]
    sections = []
    for i, h in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        sections.append((h.group(1).strip(), text[h.end() : end]))
    return sections


def split_law_text(text: str, law_name: str, source: str) -> list[Document]:
    """② Split Text: 조문 단위 Semantic Chunking + Chunking with Metadata.

    - 법령은 '제N조(제목)'이 의미 단위이므로 조문 경계로 먼저 자른다.
    - 긴 조문은 RecursiveCharacterTextSplitter(overlap 포함)로 다시 나누되,
      모든 하위 청크 앞에 '[근로기준법 제55조(휴일)]' 헤더를 붙여 맥락을 잃지 않게 한다.
    - 조문 구조가 없는 문서(가이드북 등)는 일반 재귀 분할로 처리한다.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", ". ", " ", ""],
    )
    headers = list(ARTICLE_HEADER.finditer(text))

    if not headers:
        return [
            Document(
                page_content=f"[{law_name}]\n{chunk}",
                metadata={"law": law_name, "article": "", "title": "", "source": source},
            )
            for chunk in splitter.split_text(text)
            if chunk.strip()
        ]

    docs: list[Document] = []
    preamble = text[: headers[0].start()].strip()
    if preamble:
        for chunk in splitter.split_text(preamble):
            docs.append(
                Document(
                    page_content=f"[{law_name} 머리말]\n{chunk}",
                    metadata={"law": law_name, "article": "", "title": "머리말", "source": source},
                )
            )

    addenda = [(a.start(), a.group(0).strip()) for a in ADDENDA_HEADER.finditer(text)]
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        # 다음 부칙 시작 줄이 이 조문 안에 있으면 거기서 끊는다
        end = min([end] + [pos for pos, _ in addenda if m.start() < pos < end])
        body = text[m.start() : end].strip()
        article = re.sub(r"\s+", "", m.group(1))
        if m.group(3):  # 삭제된 조문: 내용이 없으므로 인덱싱하지 않는다
            continue
        title = m.group(2).strip()
        section = next((label for pos, label in reversed(addenda) if pos < m.start()), "")
        if section:
            article = f"{re.sub(r'\s+', '', section)} {article}"  # 예: "부칙<법률제20520호,2024.10.22.> 제1조"
        header = f"[{law_name} {article}({title})]"
        pieces = [body] if len(body) <= CHUNK_SIZE else splitter.split_text(body)
        for j, piece in enumerate(pieces):
            docs.append(
                Document(
                    page_content=f"{header}\n{piece}",
                    metadata={
                        "law": law_name,
                        "article": article,
                        "title": title,
                        "part": j,
                        "source": source,
                    },
                )
            )
    return docs


def knowledge_files(data_dir: Path = DATA_DIR) -> list[Path]:
    return sorted(p for p in data_dir.glob("*") if p.suffix.lower() in {".md", ".txt"})


def index_is_stale(data_dir: Path = DATA_DIR) -> bool:
    """인덱스가 없거나, 지식베이스 파일이 인덱스보다 나중에 수정됐으면 True."""
    index_file = DB_DIR / FaissStore.INDEX_FILE
    files = knowledge_files(data_dir)
    if not files:
        return False
    if not index_file.exists():
        return True
    return max(p.stat().st_mtime for p in files) > index_file.stat().st_mtime


def ensure_index(data_dir: Path = DATA_DIR) -> None:
    """처음 실행하거나 지식베이스가 바뀌었으면 자동으로 (다시) 인덱싱한다."""
    if index_is_stale(data_dir):
        print("[i] 지식베이스를 인덱싱합니다 (처음 실행 또는 data/ 변경 감지)...")
        global _vectorstore
        ingest(data_dir)
        _vectorstore = None


def ingest(data_dir: Path = DATA_DIR) -> int:
    """③ Embedding + ④ Indexing: 청크를 임베딩해 FAISS 인덱스로 저장한다.

    기존 인덱스를 잃지 않도록 (1) 텍스트 추출·청킹 → (2) 임베딩 계산을 모두 끝낸 뒤에야
    (3) 새 인덱스로 교체한다. 중간에 실패하면 기존 DB는 그대로 남는다.
    """
    files = knowledge_files(data_dir)
    if not files:
        print(f"[!] {data_dir} 에 지식베이스 파일(.md/.txt)이 없습니다.")
        return 0

    all_docs: list[Document] = []
    for path in files:
        text = extract_text(path)
        if len(text.strip()) < 20:
            print(f"  - {path.name}: 내용이 비어 있음 → 건너뜀")
            continue
        for law, section in split_by_law(text, law_name_from_path(path)):
            docs = split_law_text(section, law, path.name)
            n_articles = len({d.metadata["article"] for d in docs if d.metadata["article"]})
            print(f"  - {path.name} › {law}: 조문 {n_articles}개 → 청크 {len(docs)}개")
            all_docs.extend(docs)

    if not all_docs:
        print("[!] 인덱싱할 청크가 없습니다. 기존 벡터DB는 그대로 둡니다.")
        return 0

    # (2) 임베딩을 먼저 계산 — API 오류가 나도 기존 DB는 건드리지 않은 상태
    texts = [d.page_content for d in all_docs]
    batch = 200
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch):
        vectors.extend(get_embeddings().embed_documents(texts[start : start + batch]))

    # (3) 교체: 임시 파일에 쓴 뒤 원자적으로 바꿔치기 (FaissStore.build)
    get_vectorstore().build(all_docs, vectors)
    print(f"[✓] 총 {len(all_docs)}개 청크를 '{DB_DIR.name}/' 에 인덱싱했습니다.")
    return len(all_docs)


# ─────────────────────────────────────────────────────────────
# 2. 계산 도구 (Agentic RAG의 외부 Tool)
# ─────────────────────────────────────────────────────────────
WEEKS_PER_MONTH = 365 / 7 / 12  # ≈ 4.345주


def _won(x: float) -> str:
    return f"{round(x):,}원"


def _parse_date(s: str) -> date:
    return datetime.strptime(s.strip(), "%Y-%m-%d").date()


def _minus_months(d: date, months: int) -> date:
    y, m = d.year, d.month - months
    while m <= 0:
        m += 12
        y -= 1
    import calendar

    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


@tool
def calc_weekly_holiday_pay(hourly_wage: float, weekly_hours: float) -> str:
    """주휴수당을 계산한다.
    hourly_wage: 시급(원).
    weekly_hours: 1주 소정근로시간. 주마다 다르면 4주 동안을 평균한 1주 소정근로시간을 넣는다."""
    if weekly_hours < 15:
        return (
            f"4주 평균 1주 소정근로시간 {weekly_hours}시간은 15시간 미만이라 주휴수당 지급 대상이 아닙니다 "
            "(근로기준법 제18조제3항: 4주 동안 평균하여 1주 15시간 미만인 근로자는 제55조 주휴일 적용 제외)."
        )
    paid_hours = min(weekly_hours, 40) / 40 * 8
    weekly = paid_hours * hourly_wage
    return (
        f"주휴시간 = min({weekly_hours}, 40) ÷ 40 × 8 = {paid_hours:.2f}시간 (주 5일 기준 1일 소정근로시간 비례)\n"
        f"주휴수당(1주) = {paid_hours:.2f}시간 × {_won(hourly_wage)} = {_won(weekly)}\n"
        f"월 환산(×{WEEKS_PER_MONTH:.3f}주, 추정치) ≈ {_won(weekly * WEEKS_PER_MONTH)}\n"
        "근거: 근로기준법 제55조(유급휴일), 시행령 제30조. 그 주의 소정근로일을 개근해야 발생합니다."
    )


@tool
def calc_monthly_wage(hourly_wage: float, weekly_hours: float) -> str:
    """시급과 1주 소정근로시간(4주 평균)으로 주휴수당을 포함한 월급(세전)을 계산한다."""
    holiday = min(weekly_hours, 40) / 40 * 8 if weekly_hours >= 15 else 0
    exact = (weekly_hours + holiday) * WEEKS_PER_MONTH
    # 실무에서는 월 유급시간을 반올림해 정수로 쓴다 (주 40시간 → 208.57 → 209시간)
    monthly_hours = round(exact)
    return (
        f"월 유급시간 = (소정 {weekly_hours}h + 주휴 {holiday:.2f}h) × {WEEKS_PER_MONTH:.3f}주 = {exact:.2f} → {monthly_hours}시간\n"
        f"월급(세전) = {monthly_hours}시간 × {_won(hourly_wage)} = {_won(monthly_hours * hourly_wage)}\n"
        "참고: 주 40시간이면 월 209시간이며, 최저임금 월 환산액도 이 기준(최저임금법 시행령 제5조)으로 고시됩니다."
    )


@tool
def check_minimum_wage(hourly_wage: float, year: int) -> str:
    """시급이 해당 연도 최저임금 이상인지 확인하고 월 환산액(209시간 기준)을 알려준다."""
    if year not in MINIMUM_WAGE:
        known = ", ".join(f"{y}년 {w:,}원" for y, w in sorted(MINIMUM_WAGE.items()))
        return f"{year}년 최저임금은 내장 표에 없습니다(내장: {known}). 웹 검색이나 최저임금위원회 고시로 확인해야 합니다."
    mw = MINIMUM_WAGE[year]
    diff = hourly_wage - mw
    verdict = "최저임금 이상입니다." if diff >= 0 else f"최저임금보다 시간당 {_won(-diff)} 적어 최저임금법 위반 소지가 있습니다."
    return (
        f"{year}년 최저임금: 시급 {mw:,}원 (월 209시간 환산 {_won(mw * 209)})\n"
        f"입력 시급 {_won(hourly_wage)} → {verdict}\n"
        "근거: 최저임금법 제6조(최저임금의 효력). 1년 이상 근로계약을 맺은 수습 3개월 이내 근로자는 10% 감액 가능하나 "
        "단순노무직은 제외됩니다(최저임금법 제5조제2항, 시행령 제3조)."
    )


@tool
def calc_severance_pay(
    start_date: str,
    end_date: str,
    last_3_months_wages: float,
    annual_bonus: float = 0,
    annual_leave_allowance: float = 0,
    weekly_hours: float = 40,
    daily_ordinary_wage: float = 0,
) -> str:
    """퇴직금을 계산한다.
    start_date/end_date: 입사일·퇴사일(마지막 근무일 다음 날), 'YYYY-MM-DD'.
    last_3_months_wages: 퇴직 전 3개월 기본급·수당 총액(원, 세전). 상여금·연차수당은 빼고 넣는다.
    annual_bonus: 최근 1년 상여금 총액, annual_leave_allowance: 최근 1년 연차수당 총액(선택, 3개월 임금과 중복 금지).
    weekly_hours: 4주 평균 1주 소정근로시간(기본 40).
    daily_ordinary_wage: 1일 통상임금(선택). 평균임금보다 크면 이 값을 기준으로 한다."""
    try:
        start, end = _parse_date(start_date), _parse_date(end_date)
    except ValueError:
        return "날짜 형식은 YYYY-MM-DD 이어야 합니다."
    if end <= start:
        return "퇴사일은 입사일보다 뒤여야 합니다."
    if weekly_hours < 15:
        return (
            f"4주 평균 1주 소정근로시간 {weekly_hours}시간은 15시간 미만이라 퇴직금 지급 대상이 아닙니다 "
            "(근로자퇴직급여 보장법 제4조제1항 단서)."
        )
    # 계속근로기간 1년: 입사일의 1년 뒤 같은 날짜가 퇴사일(마지막 근무일 다음 날) 이전이어야 한다
    try:
        anniversary = start.replace(year=start.year + 1)
    except ValueError:  # 2월 29일 입사
        anniversary = date(start.year + 1, 3, 1)
    total_days = (end - start).days
    if end < anniversary:
        return (
            f"재직기간이 {start}~{end - timedelta(days=1)}로 1년 미만이라 퇴직금 지급 대상이 아닙니다 "
            f"(근로자퇴직급여 보장법 제4조제1항: 계속근로기간 1년 미만 제외, 퇴사일이 {anniversary} 이후여야 함)."
        )
    period_days = (end - _minus_months(end, 3)).days
    wage_sum = last_3_months_wages + annual_bonus * 3 / 12 + annual_leave_allowance * 3 / 12
    avg_daily = wage_sum / period_days
    base_daily, base_label = avg_daily, "평균임금"
    if daily_ordinary_wage > avg_daily:
        base_daily, base_label = daily_ordinary_wage, "통상임금(평균임금보다 커서 대체)"
    severance = base_daily * 30 * total_days / 365
    return (
        f"재직일수: {total_days}일\n"
        f"1일 평균임금 = (3개월 임금 {_won(last_3_months_wages)} + 상여 {_won(annual_bonus)}×3/12 "
        f"+ 연차수당 {_won(annual_leave_allowance)}×3/12) ÷ {period_days}일 = {_won(avg_daily)}\n"
        f"적용 1일 임금: {_won(base_daily)} ({base_label})\n"
        f"퇴직금 = {_won(base_daily)} × 30일 × {total_days}/365 = {_won(severance)}\n"
        "근거: 근로자퇴직급여 보장법 제8조, 근로기준법 제2조제1항제6호(평균임금)·제2조제2항(통상임금이 더 크면 통상임금). "
        "고용노동부 퇴직금 계산기(moel.go.kr)로 교차 확인을 권장합니다."
    )


CALC_TOOLS = [calc_weekly_holiday_pay, calc_monthly_wage, check_minimum_wage, calc_severance_pay]
CALC_TOOL_MAP = {t.name: t for t in CALC_TOOLS}


# ─────────────────────────────────────────────────────────────
# 3. 구조화 출력 스키마 (Router / Grader)
# ─────────────────────────────────────────────────────────────
class RouteQuery(BaseModel):
    """사용자 질문을 가장 적합한 처리 경로로 보낸다."""

    datasource: Literal["vectorstore", "web_search", "calculator", "general"] = Field(
        description=(
            "vectorstore: 근로기준법·최저임금법·퇴직급여법 등 법 조문과 권리·의무 해석(해고, 연차, 휴게, 임금체불 등). "
            "web_search: 최신 뉴스, 올해·내년 최저임금 결정, 최근 판례·법 개정처럼 법령 원문에 없는 최신 정보. "
            "calculator: 주휴수당·월급 환산·퇴직금·최저임금 미달 여부처럼 숫자를 넣어 계산해야 하는 질문. "
            "general: 인사말이나 노동법과 무관한 질문."
        )
    )


class MultiQuery(BaseModel):
    queries: list[str] = Field(description="벡터 검색에 쓸 서로 다른 관점의 검색 질의 3개")


class GradeDocument(BaseModel):
    relevant: Literal["yes", "no"] = Field(description="문서가 질문에 답하는 데 도움이 되면 yes")


class GradeHallucination(BaseModel):
    grounded: Literal["yes", "no"] = Field(description="답변의 사실 주장이 모두 참고자료로 뒷받침되면 yes")


class GradeAnswer(BaseModel):
    resolves: Literal["yes", "no"] = Field(description="답변이 질문을 실제로 해결하면 yes")


class RewrittenQuery(BaseModel):
    query: str = Field(description="검색이 더 잘 되도록 다시 쓴 질문")


# ─────────────────────────────────────────────────────────────
# 4. 에이전트 상태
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


def fmt_docs(docs: list[Document]) -> str:
    out = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("url") or d.metadata.get("source", "")
        out.append(f"<doc id={i} source=\"{src}\">\n{d.page_content}\n</doc>")
    return "\n\n".join(out) if out else "(참고자료 없음)"


# ─────────────────────────────────────────────────────────────
# 5. 노드
# ─────────────────────────────────────────────────────────────
def route_question(state: AgentState) -> AgentState:
    """Adaptive RAG: 질문 분석(Query Analysis) 후 경로 결정."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "당신은 한국 노동법 상담 시스템의 라우터입니다. 질문을 가장 적합한 경로로 분류하세요."),
            ("human", "{question}"),
        ]
    )
    route = (prompt | get_llm().with_structured_output(RouteQuery)).invoke({"question": state["question"]}).datasource
    note = ""
    if route == "vectorstore" and not vectorstore_ready():
        route, note = ("web_search", " (벡터DB 없음 → 웹 검색)") if web_search_available() else ("vectorstore", " (벡터DB 비어 있음)")
    return {"route": route, "query": state["question"], "rewrites": 0, "generations": 0, "trace": [f"route → {route}{note}"]}


def _rrf_merge(result_lists: list[list[Document]], k: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion: 여러 질의의 검색 결과를 하나의 순위로 합친다."""
    scores: dict[str, float] = {}
    pool: dict[str, Document] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            key = hashlib.md5(doc.page_content.encode()).hexdigest()
            pool[key] = doc
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
    return [pool[key] for key in sorted(scores, key=scores.get, reverse=True)]


def long_context_reorder(docs: list[Document]) -> list[Document]:
    """LongContextReorder: 관련도 높은 문서를 맨 앞과 맨 뒤에 두어 'Lost in the Middle'을 완화."""
    reordered: list[Document] = []
    for i, doc in enumerate(reversed(docs)):
        if i % 2 == 1:
            reordered.append(doc)
        else:
            reordered.insert(0, doc)
    return reordered


def retrieve(state: AgentState) -> AgentState:
    """Advanced RAG: Multi-Query(Pre) → MMR(Retrieval) → RRF + Reorder(Post)."""
    query = state["query"]
    if not vectorstore_ready():
        # 지식베이스가 없으면 재작성 루프를 돌지 않고 바로 다음 단계로 넘긴다.
        return {"documents": [], "rewrites": MAX_REWRITES, "trace": ["retrieve: 벡터DB 비어 있음"]}
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "사용자 질문을 한국 노동법 조문 검색용 질의 3개로 바꾸세요. "
                "구어체를 법률 용어로 바꾸고(예: 알바→단시간근로자, 잘렸다→해고, 월차→연차유급휴가), "
                "관련 법령명이나 개념을 포함해 서로 다른 관점으로 작성하세요.",
            ),
            ("human", "{query}"),
        ]
    )
    try:
        extra = (prompt | get_llm().with_structured_output(MultiQuery)).invoke({"query": query}).queries[:3]
    except Exception:
        extra = []
    queries = [query, *extra]

    vs = get_vectorstore()
    results = [vs.max_marginal_relevance_search(q, k=MMR_K, fetch_k=MMR_FETCH_K, lambda_mult=0.6) for q in queries]
    docs = long_context_reorder(_rrf_merge(results)[:TOP_N])
    return {"documents": docs, "trace": [f"retrieve: 질의 {len(queries)}개 × MMR → 문서 {len(docs)}개"]}


def grade_documents(state: AgentState) -> AgentState:
    """Self-RAG Grade Documents / CRAG 관련성 검토: 관련 없는 문서를 걸러낸다."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "검색된 법령 문서가 사용자 질문에 답하는 데 필요한 정보를 담고 있는지 평가하세요. 키워드만 겹치고 내용이 무관하면 no."),
            ("human", "질문: {question}\n\n문서:\n{document}"),
        ]
    )
    grader = prompt | get_llm().with_structured_output(GradeDocument)
    docs = state.get("documents", [])
    verdicts = grader.batch([{"question": state["question"], "document": d.page_content} for d in docs]) if docs else []
    kept = [d for d, v in zip(docs, verdicts) if v.relevant == "yes"]
    return {"documents": kept, "trace": [f"grade_documents: {len(docs)}개 중 {len(kept)}개 관련"]}


def transform_query(state: AgentState) -> AgentState:
    """CRAG/Self-RAG Query Rewrite: 검색이 잘 되도록 질문을 다시 쓴다."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "아래 질문으로 법령 검색이 잘 되지 않았습니다. 의도를 유지하면서 구체적인 법률 용어와 쟁점을 담아 다시 쓰세요."),
            ("human", "원 질문: {question}\n이전 검색 질의: {query}"),
        ]
    )
    new_query = (prompt | get_llm().with_structured_output(RewrittenQuery)).invoke(
        {"question": state["question"], "query": state["query"]}
    ).query
    n = state.get("rewrites", 0) + 1
    # 이전 질의로 얻은 웹 결과·생성 횟수는 새 질의에 섞이지 않도록 초기화한다.
    return {"query": new_query, "rewrites": n, "web_results": [], "generations": 0, "trace": [f"transform_query #{n}: {new_query}"]}


def web_search(state: AgentState) -> AgentState:
    """Corrective RAG: 지식베이스에 없거나 최신 정보가 필요하면 웹 검색으로 보완."""
    if not web_search_available():
        return {"web_results": [], "trace": ["web_search: TAVILY_API_KEY 없음 → 건너뜀"]}
    from tavily import TavilyClient

    try:
        res = TavilyClient(api_key=os.environ["TAVILY_API_KEY"]).search(
            query=f"{state['query']} 노동법", max_results=4, search_depth="advanced"
        )
        docs = [
            Document(page_content=f"[웹] {r.get('title', '')}\n{r.get('content', '')}", metadata={"url": r.get("url", "")})
            for r in res.get("results", [])
        ]
    except Exception as e:
        return {"web_results": [], "trace": [f"web_search 실패: {e}"]}
    return {"web_results": docs, "trace": [f"web_search: 결과 {len(docs)}개"]}


def insufficient_evidence_message(state: AgentState, docs: list[Document]) -> str:
    """근거가 없거나 검증에 실패했을 때 내보내는 정직한 안내문 (찾은 조문 목록만 알려준다)."""
    lines = ["참고자료로 확인된 답변을 만들지 못했습니다."]
    refs = []
    for d in docs:
        ref = d.page_content.splitlines()[0] if d.page_content else ""
        ref = d.metadata.get("url") or ref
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


def generate(state: AgentState) -> AgentState:
    """Generation: System Prompt + User Input + Context → LLM."""
    context_docs = state.get("documents", []) + state.get("web_results", [])
    if not context_docs:
        # 근거가 하나도 없으면 LLM이 기억으로 지어내지 않도록 답변 자체를 만들지 않는다.
        return {
            "generation": insufficient_evidence_message(state, []),
            "generations": MAX_GENERATIONS,
            "trace": ["generate: 참고자료 없음 → 근거 부족 안내"],
        }
    strict = state.get("generations", 0) > 0
    system = (
        "당신은 한국 노동법 상담 에이전트입니다. 오늘 날짜는 {today}입니다.\n"
        "규칙:\n"
        "1. 반드시 <참고자료>에 있는 내용만 근거로 답하세요. 자료에 없는 내용은 추측하지 말고 '자료에서 확인되지 않는다'고 말하세요.\n"
        "2. 법령 근거는 [근로기준법 제55조]처럼, 웹 자료는 (출처: URL)처럼 표시하세요.\n"
        "3. 먼저 결론을 한두 문장으로 말하고, 근거와 주의할 점을 이어서 설명하세요.\n"
        "4. 쉬운 말로 설명하고 한국어로 답하세요."
    )
    if strict:
        system += "\n5. 이전 답변에 자료로 뒷받침되지 않는 내용이 있었습니다. 자료에 명시된 사실만 사용하세요."
    prompt = ChatPromptTemplate.from_messages([("system", system), ("human", "<참고자료>\n{context}\n</참고자료>\n\n질문: {question}")])
    answer = (prompt | get_llm()).invoke(
        {"today": date.today().isoformat(), "context": fmt_docs(context_docs), "question": state["question"]}
    ).content
    n = state.get("generations", 0) + 1
    return {"generation": answer, "generations": n, "trace": [f"generate #{n} (참고자료 {len(context_docs)}개)"]}


def check_generation(state: AgentState) -> AgentState:
    """Self-RAG: Hallucination Check → Answer Relevance Check. 결과를 verdict로 남긴다."""
    context_docs = state.get("documents", []) + state.get("web_results", [])
    if not context_docs:
        return {"grounded": False, "verdict": "end", "trace": ["check_generation: 참고자료 없음 → 검증 생략"]}
    llm = get_llm()

    h_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", "답변의 사실 주장(숫자, 조문, 요건)이 참고자료로 뒷받침되는지 평가하세요. 자료에 없다고 밝히는 문장은 허용합니다."),
            ("human", "<참고자료>\n{context}\n</참고자료>\n\n<답변>\n{generation}\n</답변>"),
        ]
    )
    grounded = (h_prompt | llm.with_structured_output(GradeHallucination)).invoke(
        {"context": fmt_docs(context_docs), "generation": state["generation"]}
    ).grounded == "yes"

    if not grounded:
        if state.get("generations", 0) < MAX_GENERATIONS:
            return {"grounded": False, "verdict": "regenerate", "trace": ["hallucination_check: 실패 → 재생성"]}
        # 재생성 한도까지 근거를 못 맞췄다면 검증되지 않은 답변을 내보내지 않는다.
        return {
            "grounded": False,
            "verdict": "end",
            "generation": insufficient_evidence_message(state, context_docs),
            "trace": ["hallucination_check: 한도 도달 → 근거 부족 안내로 대체"],
        }
    trace = ["hallucination_check: 통과"]

    a_prompt = ChatPromptTemplate.from_messages(
        [("system", "답변이 사용자 질문을 실제로 해결하는지 평가하세요."), ("human", "질문: {question}\n\n답변: {generation}")]
    )
    resolves = (a_prompt | llm.with_structured_output(GradeAnswer)).invoke(
        {"question": state["question"], "generation": state["generation"]}
    ).resolves == "yes"
    can_retry = state.get("route") == "vectorstore" and state.get("rewrites", 0) < MAX_REWRITES and vectorstore_ready()
    if not resolves and can_retry:
        return {"grounded": grounded, "verdict": "rewrite", "trace": trace + ["relevance_check: 실패 → 질문 재작성"]}
    trace.append(f"relevance_check: {'통과' if resolves else '미흡'}")
    return {"grounded": grounded, "verdict": "end", "trace": trace}


def calculator(state: AgentState) -> AgentState:
    """Agentic: LLM이 계산 도구를 골라 호출하고 결과를 설명한다."""
    llm = get_llm().bind_tools(CALC_TOOLS)
    messages = [
        SystemMessage(
            content=(
                f"당신은 노동법 임금 계산 도우미입니다. 오늘은 {date.today().isoformat()}입니다. "
                "필요한 도구를 호출해 계산하고, 도구 결과의 수식과 법적 근거를 인용해 쉽게 설명하세요. "
                "계산에 꼭 필요한 값(시급, 근무시간, 입사일 등)이 질문에 없으면 추측하지 말고 무엇이 필요한지 물어보세요. "
                "연도가 없으면 올해 기준으로 계산하세요."
            )
        ),
        HumanMessage(content=state["question"]),
    ]
    used: list[str] = []
    for _ in range(4):
        ai = llm.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            fn = CALC_TOOL_MAP.get(call["name"])
            result = fn.invoke(call["args"]) if fn else f"알 수 없는 도구: {call['name']}"
            used.append(call["name"])
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
    if isinstance(messages[-1], ToolMessage) or getattr(messages[-1], "tool_calls", None):
        # 반복 한도에 걸려 도구 결과로 끝났다면, 도구 없이 한 번 더 호출해 최종 설명을 만든다.
        messages.append(get_llm().invoke(messages + [HumanMessage(content="지금까지의 계산 결과로 최종 답변을 정리해 주세요.")]))
    return {
        "generation": messages[-1].content,
        "grounded": True,
        "trace": [f"calculator: {', '.join(used) or '도구 호출 없음'}"],
    }


def general(state: AgentState) -> AgentState:
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "당신은 한국 노동법 상담 에이전트입니다. 노동법과 무관한 질문에는 짧게 답하고, "
                "근로시간·임금·해고·연차·퇴직금·최저임금 같은 주제를 물어보면 도울 수 있다고 안내하세요.",
            ),
            ("human", "{question}"),
        ]
    )
    return {"generation": (prompt | get_llm()).invoke({"question": state["question"]}).content, "grounded": True, "trace": ["general"]}


# ─────────────────────────────────────────────────────────────
# 6. 조건 분기 (Edges)
# ─────────────────────────────────────────────────────────────
def decide_route(state: AgentState) -> str:
    return {"vectorstore": "retrieve", "web_search": "web_search", "calculator": "calculator"}.get(state["route"], "general")


def decide_after_grading(state: AgentState) -> str:
    """CRAG 분기: 관련 문서 0개 → 질문 재작성(한도 내) 또는 웹 검색 / 부족하면 웹 보완 / 충분하면 생성."""
    n = len(state.get("documents", []))
    if n == 0:
        if state.get("rewrites", 0) < MAX_REWRITES:
            return "transform_query"
        return "web_search" if web_search_available() else "generate"
    if n < 2 and web_search_available():
        return "web_search"
    return "generate"


def decide_after_check(state: AgentState) -> str:
    return state.get("verdict", "end")


# ─────────────────────────────────────────────────────────────
# 7. 그래프 조립
# ─────────────────────────────────────────────────────────────
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("route_question", route_question)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("transform_query", transform_query)
    g.add_node("web_search", web_search)
    g.add_node("generate", generate)
    g.add_node("check_generation", check_generation)
    g.add_node("calculator", calculator)
    g.add_node("general", general)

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
# 8. CLI
# ─────────────────────────────────────────────────────────────
def require_api_key():
    if not os.getenv("OPENAI_API_KEY"):
        sys.exit("[!] OPENAI_API_KEY가 없습니다. .env.example을 복사해 .env를 만들고 키를 넣어주세요.")


def answer(app, question: str, verbose: bool = True) -> str:
    # 재작성 2회 × (검색·평가·생성·검증 + 재생성) 최악 경로도 50단계 안에 끝난다.
    final: AgentState = app.invoke({"question": question, "trace": []}, {"recursion_limit": 50})
    if verbose:
        print("\n[실행 경로]")
        for step in final.get("trace", []):
            print(f"  · {step}")
    text = final.get("generation", "")
    if final.get("route") in {"vectorstore", "web_search", "calculator"}:
        text += f"\n\n{DISCLAIMER}"
    return text


def main():
    parser = argparse.ArgumentParser(description="노동법 상담 RAG 에이전트")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="data/ 지식베이스로 벡터DB를 강제로 다시 구축 (평소엔 자동)")
    p_ing.add_argument("--data-dir", type=Path, default=DATA_DIR)
    sub.add_parser("chat", help="대화형 상담")
    p_ask = sub.add_parser("ask", help="질문 한 번 하기")
    p_ask.add_argument("question")
    for p in (sub.choices["chat"], p_ask):
        p.add_argument("-q", "--quiet", action="store_true", help="실행 경로 숨기기")
    sub.add_parser("graph", help="에이전트 그래프를 Mermaid로 출력")
    args = parser.parse_args()

    if args.cmd == "graph":
        print(build_graph().get_graph().draw_mermaid())
        return

    require_api_key()
    if args.cmd == "ingest":
        ingest(args.data_dir)
        return

    ensure_index()
    app = build_graph()

    if args.cmd == "ask":
        print(answer(app, args.question, verbose=not args.quiet))
        return

    print("노동법 상담 에이전트입니다. 질문을 입력하세요. (종료: exit)")
    while True:
        try:
            q = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit", "q", "종료"}:
            break
        if q:
            try:
                print("\n" + answer(app, q, verbose=not args.quiet))
            except Exception as e:
                print(f"[오류] {e}")


if __name__ == "__main__":
    main()
