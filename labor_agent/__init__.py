"""노동법 상담 에이전트 (Labor Law RAG Agent)

RAG Essentials 강의에서 다룬 기법을 하나의 LangGraph 에이전트로 묶은 미니 프로젝트.

  [Knowledge Base]  내장 지식베이스(data/labor_law_kb.md) → 법령별·조문(제N조) 단위 Semantic Chunking
                    + 메타데이터 → Embedding → FAISS(Flat Index, 코사인) 인덱싱 (자동, 변경 감지)
  [Adaptive RAG]    질문 분석 후 vectorstore / web_search / calculator / general 로 라우팅
  [Advanced RAG]    Pre-Retrieval : Multi-Query(질문 재작성·법률 용어 변환)
                    Retrieval     : MMR 검색 (중복 줄이고 다양성 확보)
                    Post-Retrieval: RRF 재정렬 + LongContextReorder
  [Corrective RAG]  관련 문서가 없거나 부족하면 질문 재작성 → 웹 검색으로 보완
  [Self-RAG]        Grade Documents → Hallucination Check → Answer Relevance Check
  [Agentic]         주휴수당·퇴직금·월급 환산·최저임금 위반 여부 계산 도구 호출

모듈 구성:
  config     환경 변수·API 제공자 선택·상수
  llm        LLM·임베딩 생성, 구조화 출력, API 오류 안내
  knowledge  지식베이스 청킹, FAISS 벡터 저장소, 인덱싱
  tools      임금 계산 도구 (주휴수당·월급·최저임금·퇴직금)
  graph      에이전트 상태·노드·분기·그래프 조립, 실행 헬퍼
  cli        명령줄 인터페이스 (python main.py ...)
  web        Streamlit 웹 UI (streamlit run app.py)
"""
