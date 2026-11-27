from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from engine import ADJUDICATION, CONFLICTS, EXTRACTION, INDIVIDUAL, ReviewError, audit, read_document
from report import render_html


class Client:
    model = "stub"
    versions = {"stub-1"}

    def __init__(self, set_anchor="L00003", omitted=False):
        self.set_anchor = set_anchor
        self.omitted = omitted

    def generate(self, instruction, material, schema):
        if schema == EXTRACTION:
            return {"requirements": [
                {"source_id": "Ф-1", "summary": "Порог < 50", "type": "functional",
                 "anchors": ["L00002"]},
            ]}
        if schema == INDIVIDUAL:
            return {"reviews": [] if self.omitted else [{"id": "R-001", "issues": []}]}
        if schema == ADJUDICATION:
            return {"retain": ["C001"]}
        if schema == CONFLICTS:
            return {"conflicts": []}
        return {"issues": [
            {"category": "contradiction", "priority": "P0", "title": "Порог меняется",
             "rationale": "Разные границы", "change": "Уточнить границу", "owner": "Владелец",
             "question": "Какая граница?", "anchors": ["L00002", self.set_anchor],
             "requirements": ["R-001"], "scenario": "Проверить значение 50"},
        ]}


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        input_path = Path(self.tmp.name) / "sample.md"
        input_path.write_text("# Пример\n\nФ-1: порог < 50\nAPI: порог ≤ 50\n", encoding="utf-8")
        self.document = read_document(input_path)

    def test_trace_is_preserved_in_report(self):
        result = audit(self.document, Client())
        self.assertEqual(result["requirements"][0]["source_id"], "Ф-1")
        self.assertEqual(result["requirements"][0]["issues"], ["D-01"])
        self.assertEqual(result["anchors"]["L00002"], {
            "location": "строка 3", "text": "Ф-1: порог < 50", "section": "Пример",
        })
        output = render_html(result)
        self.assertIn("Ф-1: порог &lt; 50", output)
        self.assertIn("API: порог ≤ 50", output)
        self.assertIn('href="#D-01"', output)

    def test_unknown_citation_fails_run(self):
        with self.assertRaisesRegex(ReviewError, "неподтверждённая ссылка"):
            audit(self.document, Client(set_anchor="L00999"))

    def test_missing_individual_review_fails_run(self):
        with self.assertRaisesRegex(ReviewError, "пропущенное или повторное"):
            audit(self.document, Client(omitted=True))


if __name__ == "__main__":
    unittest.main()
