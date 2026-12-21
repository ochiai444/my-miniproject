# 노동법 상담 에이전트 (Labor Law RAG Agent)

> 알바 주휴수당, 퇴직금, 해고 예고, 연차… 근로기준법 조문을 근거로 답하고, 필요하면 계산까지 해 주는 RAG 에이전트

**RAG Essentials** 강의에서 배운 기법(Naïve RAG → Advanced → Adaptive → Corrective → Self-RAG)을 하나의 LangGraph 에이전트로 묶은 미니 프로젝트입니다. 강의의 *세무 AI* 사례처럼 질문 의도에 따라 **법령 검색 / 웹 검색 / 계산기**로 나눠 보내고, 답변을 스스로 검증한 뒤 조문 출처와 함께 돌려줍니다.

```
# 예시 출력 (LLM 응답 문장은 실행할 때마다 달라질 수 있음)
질문> 주 20시간 일하는 알바인데 시급 10,320원이면 주휴수당 얼마예요?

[실행 경로]
  · route → calculator
  · calculator: calc_weekly_holiday_pay

주 20시간이면 주휴수당 대상이며, 1주 41,280원(월 약 179,371원)입니다.
- 주휴시간 = 20 ÷ 40 × 8 = 4시간 → 4시간 × 10,320원 = 41,280원
- 근거: 근로기준법 제55조, 시행령 제30조 (그 주 소정근로일을 개근해야 발생)
```

---

## 1. 적용한 RAG 기법

| 강의 개념 | 이 프로젝트에서의 구현 | 코드 위치 (`labor_agent/`) |
|---|---|---|
| **Knowledge Base** | 주요 노동법 4개, 30개 조문을 요약한 내장 지식베이스 `data/labor_law_kb.md`. 처음 실행할 때 자동 인덱싱하고, 파일 추가·수정·삭제, 청킹 설정·임베딩 모델 변경, 인덱스 손상을 감지하면 다시 인덱싱 | `knowledge.ensure_index`, `index_is_stale` |
| **Extract Text** | MD·TXT를 읽고 작성 안내용 주석 제거, `# 법령명` 제목으로 한 파일 안의 여러 법령을 구분 | `knowledge.extract_text`, `split_by_law` |
| **Split Text: Semantic Chunking** | 법령의 의미 단위인 **조문(제N조)** 경계로 분할. 삭제된 조문은 건너뛰고, 부칙 조문은 `부칙<…> 제1조`로 본칙과 구분 | `knowledge.split_law_text` |
| **Chunking with Overlap** | 긴 조문은 `RecursiveCharacterTextSplitter`(1000자, overlap 150)로 다시 분할 | `split_law_text` |
| **Chunking with Metadata** | 청크마다 `law / article / title / source` 메타데이터와 `[근로기준법 제55조(휴일)]` 헤더 부착 | `split_law_text` |
| **Embedding** | OpenAI `text-embedding-3-small` (가성비, 강의 비교표 참고) | `llm.get_embeddings` |
| **Indexing / Vector DB** | FAISS **Flat Index**(정규화 + 내적 = 코사인). 임베딩을 다 계산한 뒤 임시 파일 → 원자적 교체로 저장해, 중간에 실패해도 기존 인덱스 유지 | `knowledge.FaissStore`, `ingest` |
| **Adaptive RAG** | 질문 분석 → `vectorstore / web_search / calculator / general` 라우팅 | `graph.route_question` |
| **Pre-Retrieval: Multi-Query** | 질문을 법률 용어 질의 3개로 확장 (알바→단시간근로자, 잘렸다→해고) | `graph.retrieve` |
| **Retriever: MMR** | 질의별 MMR 검색(k=4, fetch_k=12)으로 비슷한 조문 중복을 줄임 | `knowledge.FaissStore.max_marginal_relevance_search` |
| **Post-Retrieval: Re-rank** | 여러 질의 결과를 **RRF**(Reciprocal Rank Fusion)로 합쳐 재정렬 | `graph.rrf_merge` |
| **LongContextReorder** | 관련도 높은 문서를 앞·뒤에 배치해 *Lost in the Middle* 완화 | `graph.long_context_reorder` |
| **Self-RAG: Grade Documents** | 검색 문서마다 관련성 yes/no 평가 후 걸러냄 | `graph.grade_documents` |
| **Corrective RAG** | 관련 문서 0개 → 질문 재작성 후 재검색, 그래도 없거나 부족하면 **웹 검색**으로 보완 | `graph.decide_after_grading`, `transform_query`, `web_search` |
| **Self-RAG: Hallucination Check** | 답변이 참고자료에 근거했는지 검증하고, 실패하면 1회 재생성. 그래도 실패하면 답변 대신 **근거 부족 안내**를 반환 | `graph.check_generation` |
| **Self-RAG: Relevance Check** | 답변이 질문을 해결했는지 검증하고, 실패하면 질문 재작성 | `graph.check_generation` |
| **Agentic RAG** | LLM이 주휴수당·월급·퇴직금·최저임금 **계산 도구**를 직접 골라 호출 | `graph.calculator`, `tools.CALC_TOOLS` |

## 2. 에이전트 구조

```mermaid
flowchart TD
    Q([질문]) --> R{route_question<br/>Adaptive 라우팅}
    R -- 법령 해석 --> RET[retrieve<br/>Multi-Query + MMR<br/>RRF + Reorder]
    R -- 최신 정보 --> WEB[web_search<br/>Tavily]
    R -- 계산 --> CALC[calculator<br/>Tool Calling]
    R -- 기타 --> GEN0[general]

    RET --> GRADE{grade_documents<br/>관련성 평가}
    GRADE -- 0개, 재시도 가능 --> TQ[transform_query<br/>질문 재작성]
    TQ --> RET
    GRADE -- 0개 또는 부족 --> WEB
    GRADE -- 충분 --> GEN[generate<br/>출처 표기 답변]
    WEB --> GEN

    GEN --> CHK{check_generation<br/>환각 · 관련성 검증}
    CHK -- "환각 (1회 재생성)" --> GEN
    CHK -- "환각 반복" --> NO([근거 부족 안내])
    CHK -- "질문 미해결 (재작성 최대 2회)" --> TQ
    CHK -- 통과 --> A([답변 + 면책 문구])
    CALC --> A
    GEN0 --> B([답변])
```

`python main.py graph`를 실행하면 실제 컴파일된 그래프를 Mermaid로 출력합니다.

## 3. 설치

> **Python 3.10 ~ 3.13**을 사용하세요. 3.14 이상에서는 numpy/faiss 휠이 아직 없어 설치가 실패할 수 있습니다.

```bash
# 가상환경
python -m venv .venv            # 또는: uv venv --python 3.13 .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt

# API 키 설정
copy .env.example .env          # macOS/Linux: cp .env.example .env
# .env 파일을 열어 BAZE_API_KEY, BAZE_BASE_URL 입력 (TAVILY_API_KEY는 선택)
```

| 환경 변수 | 필수 | 설명 |
|---|---|---|
| `BAZE_API_KEY` | ✅ | Baze 게이트웨이 키 (LLM과 임베딩) |
| `BAZE_BASE_URL` | ✅ | Baze API 주소 (OpenAI 호환, 예: `https://.../v1`) |
| `AOAI_ENDPOINT` / `AOAI_API_KEY` | 대체 | Azure OpenAI (과제 실습 환경). 배포 이름은 `AOAI_DEPLOY_GPT4O_MINI`, `AOAI_DEPLOY_EMBED_3_SMALL`을 자동 사용 |
| `OPENAI_API_KEY` / `OPENAI_BASE_URL` | 대체 | `BAZE_*` 대신 넣으면 OpenAI(또는 다른 호환 서버)에 직접 연결 |
| `TAVILY_API_KEY` | 선택 | 웹 검색(Corrective RAG 보완, 최신 정보). 없으면 웹 검색 단계는 건너뜁니다 |
| `LLM_MODEL` | 선택 | 기본값 `gpt-4o-mini` |
| `EMBEDDING_MODEL` | 선택 | 기본값 `text-embedding-3-small` |

## 4. 지식베이스

별도 데이터를 준비할 필요가 없습니다. `data/labor_law_kb.md`에 주요 조문을 쉬운 말로 요약해 두었고, 처음 실행할 때 자동으로 인덱싱됩니다.

| 법령 | 수록 조문 |
|---|---|
| 근로기준법 | 정의, 적용 범위(5인 미만), 근로계약서, 단시간근로자, 해고 제한·예고·서면통지·구제신청, 금품 청산, 임금 지급, 휴업수당, 근로시간·연장근로, 휴게, 주휴일, 가산수당, 연차, 출산전후휴가, 직장 내 괴롭힘, 취업규칙 (22개) |
| 최저임금법 | 최저임금액(수습 감액), 효력, 결정 절차와 연도별 금액 (3개) |
| 근로자퇴직급여 보장법 | 적용 대상, 퇴직금 계산, 지급 기한 (3개) |
| 남녀고용평등법 | 배우자 출산휴가, 육아휴직 (2개) |

**내용 추가하기**: `data/` 폴더의 `.md`·`.txt` 파일을 고치거나 새로 넣거나 지우면 다음 실행 때 변경을 감지해 다시 인덱싱합니다 (임베딩 모델·서버를 바꿔도 다시 인덱싱). 형식은 아래처럼 `# 법령명` 아래에 `제N조(제목)`으로 시작하는 줄을 쓰면 됩니다.

```markdown
# 근로기준법

제54조(휴게) 근로시간이 4시간이면 30분 이상, 8시간이면 1시간 이상의 휴게시간을 …
```

> 지식베이스는 법령 **원문이 아니라 요약**입니다. 정확한 문구는 [국가법령정보센터](https://www.law.go.kr)에서 확인하세요. 지식베이스에 없는 내용은 웹 검색(Tavily)으로 보완합니다.

## 5. 실행

```bash
# 웹 버전 (브라우저에서 http://localhost:8501) — main.py, app.py 어느 쪽으로 실행해도 됨
streamlit run main.py

# 대화형 상담 (처음 실행 시 지식베이스 자동 인덱싱)
python main.py chat

# 한 번만 질문
python main.py ask "수습 기간에는 최저임금보다 적게 줘도 되나요?"

# 실행 경로 숨기기
python main.py ask "연차는 1년에 며칠 생기나요?" -q

# 에이전트 그래프 출력
python main.py graph

# 벡터DB 강제 재구축 (평소엔 필요 없음)
python main.py ingest
```

### 질문 예시와 라우팅

| 질문 | 경로 | 동작 |
|---|---|---|
| 5인 미만 사업장도 해고 예고를 해야 하나요? | `vectorstore` | 조문 검색 → 평가 → 답변 → 검증 |
| 회사가 30일 전에 말 안 하고 잘랐어요 | `vectorstore` | Multi-Query가 `해고예고`, `해고예고수당` 같은 법률 용어로 바꿔 검색 |
| 내년 최저임금 얼마로 결정됐어? | `web_search` | 법령에 없는 최신 정보라 웹 검색 |
| 2023-03-02 입사, 2026-03-02 퇴사, 3개월 급여 900만원이면 퇴직금은? | `calculator` | `calc_severance_pay` 호출 → 9,008,219원 (주 15시간 미만·1년 미만이면 대상 아님, 통상임금이 더 크면 통상임금 기준) |
| 시급 10,000원인데 2026년 최저임금 위반이에요? | `calculator` | `check_minimum_wage` → 시간당 320원 미달 |

### 웹 배포 (Streamlit Community Cloud, 무료)

1. https://share.streamlit.io 에 GitHub 계정으로 로그인 → **Create app** → 이 저장소 선택
2. Branch `main`, Main file path `main.py`, App URL에 원하는 이름 입력 (→ `https://이름.streamlit.app`)
3. **Advanced settings**에서 Python 3.12를 고르고, **Secrets**에 키를 넣습니다 (`.env`와 같은 내용, TOML 형식):
   ```toml
   BAZE_API_KEY = "baze_..."
   BAZE_BASE_URL = "https://factchat-cloud.mindlogic.ai/v1/gateway"
   LLM_MODEL = "claude-haiku-5-5"
   EMBEDDING_MODEL = "text-embedding-3-small"
   TAVILY_API_KEY = "tvly-..."    # 선택
   APP_PASSWORD = "원하는 비밀번호"  # 선택: 넣으면 비밀번호를 아는 사람만 사용
   ```
4. **Deploy**. 첫 실행 때 지식베이스를 자동으로 인덱싱합니다.

> 공개 앱은 누구나 접속할 수 있고 API 사용료는 키 주인에게 청구됩니다. 링크를 넓게 공유할 거라면 `APP_PASSWORD`를 설정하세요.

## 6. 프로젝트 구조

```
my-miniproject/
├── main.py            # 실행 진입점: python main.py … (CLI) / streamlit run main.py (웹)
├── app.py             # Streamlit 실행용 진입점
├── labor_agent/       # 에이전트 코드
│   ├── config.py      # 환경 변수·API 제공자 자동 선택·상수 (최저임금 표 등)
│   ├── llm.py         # LLM·임베딩 생성, 구조화 출력, API 오류 안내
│   ├── knowledge.py   # 조문 단위 청킹, FAISS 벡터 저장소, 인덱싱·변경 감지
│   ├── tools.py       # 계산 도구 (주휴수당·월급·최저임금·퇴직금)
│   ├── graph.py       # LangGraph 상태·노드·분기·그래프 조립
│   ├── cli.py         # 명령줄 인터페이스
│   └── web.py         # Streamlit 화면
├── tests/
│   └── test_offline.py  # API 키 없이 도는 테스트 (python -m unittest discover -s tests)
├── requirements.txt
├── .env.example
├── data/
│   └── labor_law_kb.md  # 내장 지식베이스 (노동법 4개, 30개 조문 요약)
├── vector_db/         # 자동 생성되는 FAISS 인덱스 (git 제외)
└── RAG.pdf            # 강의 자료 (적용 기법 참고용)
```

## 7. 설계 포인트

- **조문 단위 청킹**: 고정 길이로 자르면 `제55조`의 요건과 효과가 서로 다른 청크로 갈라집니다. 줄 맨 앞의 `제N조(제목)`만 경계로 인식해서, 본문 속 `제2조제1항` 같은 인용은 자르지 않습니다.
- **계산은 LLM이 아니라 코드로**: LLM은 산수를 틀리기 쉽습니다. 수식과 법적 요건(4주 평균 주 15시간 미만은 주휴·퇴직금 제외, 입사 1주년이 지나야 퇴직금 대상)은 Python 함수가 계산하고, LLM은 도구 선택과 설명만 맡습니다.
- **루프 상한**: 질문 재작성은 최대 2회, 답변 생성은 질의마다 최대 2회(재생성 1회)로 제한합니다. 모든 검증이 계속 실패하는 최악의 경우에도 그래프가 반드시 끝나는 것을 테스트로 확인했습니다.
- **정직한 실패**: 참고자료가 없거나 재생성 후에도 근거 검증에 실패하면, 검증되지 않은 답변을 내보내지 않고 *근거 부족 안내*와 관련 가능성이 있는 조문 목록만 보여줍니다.
- **Vector DB 선택**: 처음에는 Chroma를 썼지만, 개발 PC(Windows)에서 `chromadb` 1.0~1.5가 데이터 추가 시 크래시가 나서 FAISS로 바꿨습니다. 지식베이스 규모(수십~수천 청크)에서는 근사 검색(HNSW·IVF) 없이 Flat Index로도 충분히 빠르고 결과가 정확합니다.

## 8. 한계와 개선 아이디어

- 최저임금 표(`labor_agent/config.py`의 `MINIMUM_WAGE`, 지식베이스 최저임금법 제8조)는 2023~2026년만 들어 있습니다. 새 연도가 고시되면 두 곳 모두 추가해야 합니다(표에 없는 연도는 웹 검색으로 확인하라고 안내합니다).
- 계산기는 주 5일 근무와 단순한 임금 구성을 가정합니다. 실제 퇴직금은 고용노동부 퇴직금 계산기로 교차 확인하세요.
- 지식베이스는 30개 조문 요약이라 범위가 제한적입니다. 조문을 추가하거나 고용노동부 Q&A 같은 자료를 `data/`에 넣으면 커버리지가 늘어납니다.
- 판례·행정해석은 포함하지 않았습니다. 판례 데이터를 별도 인덱스로 두고 라우터에 경로를 추가하면 확장할 수 있습니다.
- 질문·답변 평가셋을 만들어 청크 크기, k, MMR λ 같은 설정을 실험하면 품질을 높일 수 있습니다. 강의의 *Lesson Learned*에서 말한 "다양한 실험을 빠르게 적용"에 해당합니다.

> ※ 이 에이전트의 답변은 일반적인 법령 정보이며 법률 자문이 아닙니다. 구체적인 사안은 고용노동부(국번 없이 1350)나 공인노무사와 상담하세요.
