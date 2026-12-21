"""명령줄 인터페이스.

  python main.py chat              # 대화형 상담 (처음 실행 시 지식베이스 자동 인덱싱)
  python main.py ask "질문"        # 한 번만 질문
  python main.py graph             # 에이전트 그래프(Mermaid) 출력
  python main.py ingest            # 벡터DB 강제 재구축
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import config
from .graph import answer_text, build_graph, needs_disclaimer, run_agent
from .knowledge import ensure_index, ingest
from .llm import describe_error

EXIT_WORDS = {"exit", "quit", "q", "종료"}


def answer(app, question: str, verbose: bool = True) -> str:
    final = run_agent(app, question)
    if verbose:
        print("\n[실행 경로]")
        for step in final.get("trace", []):
            print(f"  · {step}")
    text = answer_text(final)
    if needs_disclaimer(final):
        text += f"\n\n{config.DISCLAIMER}"
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="노동법 상담 RAG 에이전트")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="data/ 지식베이스로 벡터DB를 강제로 다시 구축 (평소엔 자동)")
    p_ing.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p_chat = sub.add_parser("chat", help="대화형 상담")
    p_ask = sub.add_parser("ask", help="질문 한 번 하기")
    p_ask.add_argument("question")
    for p in (p_chat, p_ask):
        p.add_argument("-q", "--quiet", action="store_true", help="실행 경로 숨기기")
    sub.add_parser("graph", help="에이전트 그래프를 Mermaid로 출력")
    return parser


def chat_loop(app, verbose: bool) -> None:
    print("노동법 상담 에이전트입니다. 질문을 입력하세요. (종료: exit)")
    while True:
        try:
            q = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if q.lower() in EXIT_WORDS:
            return
        if not q:
            continue
        try:
            print("\n" + answer(app, q, verbose=verbose))
        except KeyboardInterrupt:
            print("\n[답변 중단]")
        except Exception as e:
            print(f"[오류] {describe_error(e)}")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.cmd == "graph":
        print(build_graph().get_graph().draw_mermaid())
        return

    if problem := config.config_problem():
        sys.exit(f"[!] {problem}")
    try:
        if args.cmd == "ingest":
            if not ingest(args.data_dir):
                sys.exit(1)
            return
        ensure_index()
        app = build_graph()
        if args.cmd == "ask":
            print(answer(app, args.question, verbose=not args.quiet))
            return
    except KeyboardInterrupt:
        sys.exit("\n[중단됨]")
    except Exception as e:
        sys.exit(f"[오류] {describe_error(e)}")

    chat_loop(app, verbose=not args.quiet)
