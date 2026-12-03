"""Tests for analyzer.py - sanitising, schema validation and failure paths."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_3_pro_vision"
SAMPLES = ROOT / "samples"
for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import analyzer                                     # noqa: E402


class SanitizeFieldNamesTests(unittest.TestCase):
    def test_strips_unsafe_characters(self):
        names = analyzer.sanitize_field_names(["Policy Number!", "id@#$", "a;b"])
        # "a;b" splits on ';' inside sanitize? No - list items are taken whole; ';'
        # only splits when a single string is passed.
        self.assertIn("Policy Number", names)
        self.assertIn("id", names)

    def test_comma_string_splits(self):
        names = analyzer.sanitize_field_names("policy number, id number; expiry")
        self.assertEqual(names, ["policy number", "id number", "expiry"])

    def test_cap_at_ten(self):
        names = analyzer.sanitize_field_names([f"field{i}" for i in range(20)])
        self.assertEqual(len(names), analyzer.MAX_CUSTOM_FIELDS)

    def test_duplicates_collapse(self):
        names = analyzer.sanitize_field_names(["Name", "name", "NAME"])
        self.assertEqual(names, ["Name"])

    def test_empty_garbage_returns_empty(self):
        self.assertEqual(analyzer.sanitize_field_names(["!!!", "   "]), [])


class PayloadValidationTests(unittest.TestCase):
    def test_unknown_doc_type_becomes_other(self):
        payload = analyzer.AnalysisPayload.model_validate(
            {"document_type": "hologram", "summary": "x"})
        self.assertEqual(payload.document_type, "other")

    def test_known_types_pass(self):
        for kind in analyzer.DOCUMENT_TYPES:
            payload = analyzer.AnalysisPayload.model_validate(
                {"document_type": kind})
            self.assertEqual(payload.document_type, kind)

    def test_insights_capped(self):
        payload = analyzer.AnalysisPayload.model_validate(
            {"insights": [f"i{i}" for i in range(20)]})
        self.assertEqual(len(payload.insights), 8)

    def test_parse_strips_code_fences(self):
        raw = '```json\n{"document_type": "receipt", "summary": "a receipt"}\n```'
        payload = analyzer._parse_analysis(raw)
        self.assertEqual(payload.document_type, "receipt")

    def test_parse_rejects_non_json(self):
        with self.assertRaises(ValueError):
            analyzer._parse_analysis("no json here")


class TypeExtractionTests(unittest.TestCase):
    def test_type_fields_cover_known_types_only(self):
        for doc_type in analyzer.TYPE_FIELDS:
            self.assertIn(doc_type, analyzer.DOCUMENT_TYPES)
            self.assertNotEqual(doc_type, "other")
        self.assertNotIn("other", analyzer.TYPE_FIELDS)

    def test_type_field_names_are_safe(self):
        for names in analyzer.TYPE_FIELDS.values():
            for name in names:
                self.assertRegex(name, r"^[a-z0-9_]+$")

    def test_parse_extraction_reads_fields_object(self):
        raw = '{"fields": {"vendor": "ACME", "total": "42.00"}}'
        out = analyzer._parse_extraction(raw, ("vendor", "total", "missing"))
        self.assertEqual(out["vendor"], "ACME")
        self.assertEqual(out["missing"], "")

    def test_parse_extraction_rejects_missing_fields(self):
        with self.assertRaises(ValueError):
            analyzer._parse_extraction('{"vendor": "ACME"}', ("vendor",))

    def test_ask_extraction_skips_other_type(self):
        class FakeResult:
            notes = ""
            status = "ok"
        self.assertEqual(analyzer._ask_extraction(None, "other", [], [], FakeResult()), {})


class AnalyzeDocumentFailureTests(unittest.TestCase):
    """Paths that must fail cleanly without touching the model."""

    def test_missing_file(self):
        result = analyzer.analyze_document("Z:/definitely/not/here.pdf")
        self.assertEqual(result.status, analyzer.STATUS_ERROR)
        self.assertIn("not found", result.notes)

    def test_unsupported_suffix_is_error_or_ok(self):
        # A .txt is not a document the engine reads; whatever it returns must be a
        # defined status, never an exception.
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
            tmp.write(b"hello")
            path = tmp.name
        try:
            result = analyzer.analyze_document(path)
            self.assertIn(result.status,
                          (analyzer.STATUS_OK, analyzer.STATUS_ERROR,
                           analyzer.STATUS_PARTIAL))
        finally:
            Path(path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
