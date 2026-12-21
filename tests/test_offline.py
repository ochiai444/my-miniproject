"""API 키 없이 돌아가는 테스트: 계산 도구, 청킹, 벡터 저장소, 검색 후처리, 그래프 분기.

실행: python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document  # noqa: E402

from labor_agent import config, graph, knowledge, tools  # noqa: E402
from labor_agent.web import build_profile, export_chat  # noqa: E402


class CalculatorTests(unittest.TestCase):
    def test_weekly_holiday_pay(self):
        out = tools.calc_weekly_holiday_pay.invoke({"hourly_wage": 10320, "weekly_hours": 20})
        self.assertIn("41,280원", out)  # 20/40×8 = 4시간 × 10,320원

    def test_weekly_holiday_pay_under_15_hours(self):
        out = tools.calc_weekly_holiday_pay.invoke({"hourly_wage": 10320, "weekly_hours": 14})
        self.assertIn("지급 대상이 아닙니다", out)

    def test_monthly_wage_full_time_is_209_hours(self):
        out = tools.calc_monthly_wage.invoke({"hourly_wage": 10320, "weekly_hours": 40})
        self.assertIn("209시간", out)
        self.assertIn("2,156,880원", out)

    def test_monthly_wage_notes_missing_overtime_premium(self):
        out = tools.calc_monthly_wage.invoke({"hourly_wage": 10320, "weekly_hours": 45})
        self.assertIn("가산수당", out)

    def test_invalid_inputs_return_message(self):
        self.assertIn("0보다 커야", tools.calc_monthly_wage.invoke({"hourly_wage": 0, "weekly_hours": 40}))
        self.assertIn("168", tools.calc_weekly_holiday_pay.invoke({"hourly_wage": 10000, "weekly_hours": 200}))
        self.assertIn("0보다 커야", tools.check_minimum_wage.invoke({"hourly_wage": -1, "year": 2026}))

    def test_minimum_wage(self):
        self.assertIn("위반 소지", tools.check_minimum_wage.invoke({"hourly_wage": 10000, "year": 2026}))
        self.assertIn("이상입니다", tools.check_minimum_wage.invoke({"hourly_wage": 10320, "year": 2026}))
        self.assertIn("내장 표에 없습니다", tools.check_minimum_wage.invoke({"hourly_wage": 10320, "year": 2030}))

    def test_severance_pay(self):
        out = tools.calc_severance_pay.invoke(
            {"start_date": "2023-03-02", "end_date": "2025-03-02", "last_3_months_wages": 9_000_000}
        )
        self.assertIn("재직일수: 731일", out)
        self.assertIn("÷ 90일 = 100,000원", out)
        self.assertIn("6,008,219원", out)

    def test_severance_under_one_year(self):
        out = tools.calc_severance_pay.invoke(
            {"start_date": "2024-03-02", "end_date": "2025-03-01", "last_3_months_wages": 9_000_000}
        )
        self.assertIn("1년 미만", out)

    def test_severance_bad_input(self):
        bad_date = tools.calc_severance_pay.invoke({"start_date": "2024/01/01", "end_date": "2025-03-01", "last_3_months_wages": 1})
        self.assertIn("YYYY-MM-DD", bad_date)
        zero = tools.calc_severance_pay.invoke({"start_date": "2020-01-01", "end_date": "2025-03-01", "last_3_months_wages": 0})
        self.assertIn("0보다 커야", zero)

    def test_minus_months(self):
        self.assertEqual(tools._minus_months(date(2025, 3, 2), 3), date(2024, 12, 2))
        self.assertEqual(tools._minus_months(date(2025, 5, 31), 3), date(2025, 2, 28))
        self.assertEqual(tools._minus_months(date(2025, 1, 15), 13), date(2023, 12, 15))


class ChunkingTests(unittest.TestCase):
    def test_builtin_knowledge_base(self):
        sections = dict(knowledge.chunk_file(config.DATA_DIR / config.KB_FILENAME))
        self.assertIn("근로기준법", sections)
        self.assertIn("최저임금법", sections)
        articles = {d.metadata["article"] for d in sections["근로기준법"]}
        self.assertTrue({"제55조", "제76조의2", "제60조"} <= articles)
        doc = next(d for d in sections["근로기준법"] if d.metadata["article"] == "제55조")
        self.assertTrue(doc.page_content.startswith("[근로기준법 제55조(휴일)]"))

    def test_deleted_articles_and_addenda(self):
        text = "제1조(목적) 본칙 목적.\n제2조 삭제 <2020. 5. 26.>\n부칙 <법률 제1호, 2024. 1. 1.>\n제1조(시행일) 공포한 날부터 시행."
        docs = knowledge.split_law_text(text, "테스트법", "t.md")
        articles = [d.metadata["article"] for d in docs]
        self.assertEqual(articles[0], "제1조")
        self.assertNotIn("제2조", articles)
        self.assertTrue(articles[1].endswith("제1조") and articles[1].startswith("부칙"))
        self.assertNotIn("부칙", docs[0].page_content)  # 본칙 제1조에 부칙이 섞이지 않는다

    def test_text_before_first_heading_is_kept(self):
        sections = knowledge.split_by_law("머리 안내문\n\n# 근로기준법\n제1조(목적) 내용", "파일법")
        self.assertEqual([law for law, _ in sections], ["파일법", "근로기준법"])

    def test_bom_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kb.md"
            path.write_bytes("\ufeff# 근로기준법\n제1조(목적) 이 법은 근로조건의 기준을 정한다.".encode())
            self.assertEqual([law for law, _ in knowledge.chunk_file(path)], ["근로기준법"])


class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "db"

    def tearDown(self):
        self.tmp.cleanup()

    def test_build_and_reload(self):
        docs = [Document(page_content="가", metadata={"a": 1}), Document(page_content="나", metadata={})]
        knowledge.FaissStore(self.dir, load=False).build(docs, [[1.0, 0.0], [0.0, 1.0]], {"m": 1})
        loaded = knowledge.FaissStore(self.dir)
        self.assertEqual(loaded.count(), 2)
        self.assertEqual(loaded.docs[0].metadata, {"a": 1})

    def test_mmr_search(self):
        class FakeEmbeddings:
            def embed_query(self, text):
                return [1.0, 0.0] if text == "가" else [0.0, 1.0]

        docs = [Document(page_content=t) for t in ("가", "나", "다")]
        store = knowledge.FaissStore(self.dir, FakeEmbeddings(), load=False)
        store.build(docs, [[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], {})
        self.assertEqual(store.max_marginal_relevance_search("가", k=1, fetch_k=3)[0].page_content, "가")

    def test_corrupted_store_is_rejected(self):
        docs = [Document(page_content="가"), Document(page_content="나")]
        knowledge.FaissStore(self.dir, load=False).build(docs, [[1.0, 0.0], [0.0, 1.0]], {})
        (self.dir / knowledge.FaissStore.DOCS_FILE).write_text(json.dumps([{"text": "가", "meta": {}}]), encoding="utf-8")
        with self.assertRaises(ValueError):
            knowledge.FaissStore(self.dir)

    def test_index_is_stale(self):
        data = Path(self.tmp.name) / "data"
        data.mkdir()
        (data / "kb.md").write_text("# 법\n제1조(목적) 내용입니다. 충분히 긴 본문.", encoding="utf-8")
        with mock.patch.object(config, "DB_DIR", self.dir):
            self.assertTrue(knowledge.index_is_stale(data))  # 인덱스 없음
            manifest = knowledge.build_manifest(knowledge.knowledge_files(data))
            knowledge.FaissStore(self.dir, load=False).build([Document(page_content="x")], [[1.0, 0.0]], manifest)
            self.assertFalse(knowledge.index_is_stale(data))
            with mock.patch.object(config, "CHUNK_SIZE", 500):
                self.assertTrue(knowledge.index_is_stale(data))  # 청킹 설정 변경
            (data / "kb.md").write_text("# 법\n제1조(목적) 바뀐 내용입니다. 충분히 긴 본문.", encoding="utf-8")
            self.assertTrue(knowledge.index_is_stale(data))  # 파일 변경


class RetrievalPostProcessingTests(unittest.TestCase):
    def test_rrf_merge_prefers_docs_found_by_many_queries(self):
        a, b, c = (Document(page_content=t) for t in "abc")
        merged = graph.rrf_merge([[a, b], [b, c], [b]])
        self.assertEqual(merged[0].page_content, "b")
        self.assertEqual(len(merged), 3)

    def test_long_context_reorder_puts_best_at_edges(self):
        docs = [Document(page_content=str(i)) for i in range(1, 6)]  # 1이 가장 관련 높음
        order = [d.page_content for d in graph.long_context_reorder(docs)]
        self.assertEqual(order[0], "1")
        self.assertEqual(order[-1], "2")
        self.assertEqual(sorted(order), ["1", "2", "3", "4", "5"])


class GraphTests(unittest.TestCase):
    def test_graph_compiles(self):
        nodes = set(graph.build_graph().get_graph().nodes)
        self.assertTrue({"route_question", "retrieve", "calculator", "check_generation"} <= nodes)

    def test_decide_after_grading(self):
        with mock.patch.object(graph, "web_search_available", return_value=False):
            self.assertEqual(graph.decide_after_grading({"documents": [], "rewrites": 0}), "transform_query")
            self.assertEqual(graph.decide_after_grading({"documents": [], "rewrites": 2}), "generate")
            self.assertEqual(graph.decide_after_grading({"documents": [Document(page_content="x")]}), "generate")
        with mock.patch.object(graph, "web_search_available", return_value=True):
            self.assertEqual(graph.decide_after_grading({"documents": [], "rewrites": 2}), "web_search")
            self.assertEqual(graph.decide_after_grading({"documents": [Document(page_content="x")]}), "web_search")
            self.assertEqual(
                graph.decide_after_grading({"documents": [Document(page_content="x")], "allow_web": False}), "generate"
            )

    def test_empty_generation_is_regenerated_then_replaced(self):
        docs = [Document(page_content="[근로기준법 제55조(휴일)]\n내용")]
        first = graph.check_generation({"documents": docs, "generation": "  ", "generations": 1})
        self.assertEqual(first["verdict"], "regenerate")
        last = graph.check_generation({"documents": docs, "generation": "", "generations": config.MAX_GENERATIONS})
        self.assertEqual(last["verdict"], "end")
        self.assertIn("근로기준법 제55조", last["generation"])

    def test_answer_helpers(self):
        self.assertEqual(graph.answer_text({"generation": " "}), graph.EMPTY_ANSWER)
        self.assertTrue(graph.needs_disclaimer({"route": "calculator"}))
        self.assertFalse(graph.needs_disclaimer({"route": "general"}))

    def test_web_search_skipped_without_key(self):
        with mock.patch.object(graph, "web_search_available", return_value=False):
            out = graph.web_search({"query": "q"})
        self.assertEqual(out["web_results"], [])


class WebHelperTests(unittest.TestCase):
    def test_build_profile_skips_unselected(self):
        self.assertEqual(build_profile("상시 5명 이상", "선택 안 함", "3년 이상"), "사업장 규모: 상시 5명 이상\n근속 기간: 3년 이상")

    def test_export_chat(self):
        out = export_chat([{"role": "user", "content": "질문"}, {"role": "assistant", "content": "답"}])
        self.assertIn("[질문] 질문", out)
        self.assertIn(config.DISCLAIMER, out)


if __name__ == "__main__":
    unittest.main()
