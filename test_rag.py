"""
test_rag.py
Unit tests for the parts of the RAG pipeline that don't require network access
or heavy ML dependencies (FAISS, sentence-transformers, Groq). These run in
any plain Python environment - including CI with no internet - and cover:

  - chunk_text(): the sliding-window chunker
  - load_documents(): reading the sample docs folder
  - build_prompt(): citation-instruction formatting
  - questions.json: structural validity of the test question set

Run with:  python -m unittest test_rag.py -v
"""

import json
import os
import unittest

from rag_core import chunk_text, load_documents, build_prompt


class TestChunkText(unittest.TestCase):
    def test_short_text_returns_single_chunk(self):
        text = "This is a short sentence."
        chunks = chunk_text(text, size=800, overlap=150)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(chunk_text("", size=800, overlap=150), [])
        self.assertEqual(chunk_text("   ", size=800, overlap=150), [])

    def test_long_text_splits_into_multiple_overlapping_chunks(self):
        text = "word " * 500  # ~2500 chars, well over the 800-char chunk size
        chunks = chunk_text(text, size=800, overlap=150)
        self.assertGreater(len(chunks), 1)
        # every chunk should respect the size cap
        for c in chunks:
            self.assertLessEqual(len(c), 800)
        # consecutive chunks should overlap: the tail of chunk[i] should
        # reappear at the start of chunk[i+1]
        for i in range(len(chunks) - 1):
            tail = chunks[i][-100:]
            self.assertIn(tail[:50], chunks[i + 1] + chunks[i])

    def test_no_chunk_is_only_whitespace(self):
        text = "a" * 900
        chunks = chunk_text(text, size=800, overlap=150)
        for c in chunks:
            self.assertTrue(c.strip())


class TestLoadDocuments(unittest.TestCase):
    def setUp(self):
        self.folder = os.path.join(os.path.dirname(__file__), "sample_docs")

    def test_loads_all_three_sample_docs(self):
        docs = load_documents(self.folder)
        names = sorted(name for name, _ in docs)
        self.assertEqual(
            names,
            ["ai_usage_guidelines.txt", "company_handbook.txt", "remote_work_policy.txt"],
        )

    def test_each_document_has_nonempty_content(self):
        docs = load_documents(self.folder)
        for name, text in docs:
            self.assertGreater(len(text.strip()), 100, f"{name} looks suspiciously short")


class TestBuildPrompt(unittest.TestCase):
    def setUp(self):
        self.sample_chunks = [
            {"doc_name": "company_handbook.txt", "chunk_index": 0, "text": "Employees get 18 days of paid leave."},
            {"doc_name": "remote_work_policy.txt", "chunk_index": 1, "text": "Remote work is limited to 2 days per week."},
        ]

    def test_prompt_contains_numbered_sources(self):
        prompt = build_prompt("How many leave days?", self.sample_chunks)
        self.assertIn("[Source 1: company_handbook.txt", prompt)
        self.assertIn("[Source 2: remote_work_policy.txt", prompt)

    def test_prompt_contains_citation_instruction(self):
        prompt = build_prompt("test", self.sample_chunks)
        self.assertIn("cite the source", prompt)

    def test_prompt_contains_fallback_instruction(self):
        prompt = build_prompt("test", self.sample_chunks)
        self.assertIn("I don't have enough information in the provided documents to answer that.", prompt)

    def test_prompt_includes_the_question(self):
        question = "How many days of paid leave are there?"
        prompt = build_prompt(question, self.sample_chunks)
        self.assertIn(question, prompt)

    def test_empty_chunks_still_produces_valid_prompt(self):
        prompt = build_prompt("test", [])
        self.assertIn("Question: test", prompt)


class TestQuestionsJson(unittest.TestCase):
    def setUp(self):
        path = os.path.join(os.path.dirname(__file__), "questions.json")
        with open(path) as f:
            self.questions = json.load(f)

    def test_has_ten_questions(self):
        self.assertEqual(len(self.questions), 10)

    def test_every_question_has_required_fields(self):
        required = {"id", "question", "expected_source", "type"}
        for q in self.questions:
            self.assertTrue(required.issubset(q.keys()), f"Question {q.get('id')} missing fields")

    def test_ids_are_unique_and_sequential(self):
        ids = [q["id"] for q in self.questions]
        self.assertEqual(ids, list(range(1, 11)))

    def test_includes_an_out_of_scope_question(self):
        types = [q["type"] for q in self.questions]
        self.assertIn("out_of_scope_should_decline", types)

    def test_includes_a_cross_document_question(self):
        types = [q["type"] for q in self.questions]
        self.assertIn("cross_document_comparison", types)


if __name__ == "__main__":
    unittest.main(verbosity=2)
