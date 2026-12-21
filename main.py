"""노동법 상담 에이전트 실행 진입점.

  python main.py chat              # 대화형 상담 (처음 실행 시 지식베이스 자동 인덱싱)
  python main.py ask "질문"        # 한 번만 질문
  python main.py graph             # 에이전트 그래프(Mermaid) 출력
  python main.py ingest            # 벡터DB 강제 재구축
  streamlit run main.py            # 웹 UI (streamlit run app.py 와 같음)

코드는 labor_agent/ 패키지에 있다 (구성은 labor_agent/__init__.py 참고).
"""

from labor_agent.cli import main
from labor_agent.web import run_web_app, running_in_streamlit

if __name__ == "__main__":
    # `streamlit run main.py`로 실행되면 웹 UI, `python main.py ...`로 실행되면 CLI
    if running_in_streamlit():
        run_web_app()
    else:
        main()
