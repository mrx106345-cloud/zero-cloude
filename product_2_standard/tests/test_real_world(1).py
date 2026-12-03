"""Regression pinned to a REAL customer failure, not a generated sample.

Source: a customer export that the shipped Standard build produced
(``zero_cloud_lite_20260929_153017.json``). The document was a 7-page *energy-audit
report* - not an invoice. The engine nevertheless reported it as ``ok`` at confidence
0.90 and labelled the row "Extracted", while two things were wrong at once:

* a totals line ("Computed vs entered actual bills") was emitted as a line item whose
  amount equalled the subtotal, inflating the item total to roughly twice the subtotal;
* the notes said ``arithmetic mismatch`` but the status was still ``ok``.

The exact numbers are replayed through the pure functions so the fix cannot silently
regress. No model weights are needed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PRODUCT = Path(__file__).resolve().parents[1]
if str(PRODUCT) not in sys.path:
    sys.path.insert(0, str(PRODUCT))

import extractor  # noqa: E402

#: Exactly what the shipped build read from complete-energy-audit-report.pdf.
REAL_PAYLOAD = {
    "vendor": "Electricity Tariff",
    "invoice_number": "123456789",
    "invoice_date": "2026-09-28",
    "subtotal": 178596280.25,
    "tax_amount": 1785962.8,
    "grand_total": 196455902.05,
    "currency": "INR",
    "line_items": [
        {"description": "Energy charge", "quantity": 1.0,
         "unit_price": 170023350.0, "amount": 170023350.0},
        {"description": "Demand charge", "quantity": 1.0,
         "unit_price": 64550.0, "amount": 64550.0},
        {"description": "PF adjustment", "quantity": 1.0,
         "unit_price": 8501167.5, "amount": 8501167.5},
        {"description": "Electricity duty", "quantity": 1.0,
         "unit_price": 6212.75, "amount": 6212.75},
        {"description": "Computed vs entered actual bills", "quantity": 1.0,
         "unit_price": 178596280.25, "amount": 178596280.25},
    ],
}


def _record():
    return extractor._to_record(extractor.InvoicePayload(**REAL_PAYLOAD), "real.pdf", 7)


class RealWorldEnergyAuditRegressionTests(unittest.TestCase):
    def test_totals_row_is_not_kept_as_a_line_item(self):
        record = _record()
        extractor._prune_total_rows(record)
        descriptions = [item.description.lower() for item in record.line_items]
        self.assertNotIn("computed vs entered actual bills", descriptions)
        self.assertEqual(len(record.line_items), 4)

    def test_no_line_item_duplicates_the_subtotal(self):
        record = _record()
        extractor._prune_total_rows(record)
        for item in record.line_items:
            self.assertNotAlmostEqual(item.amount, record.subtotal, delta=extractor.MONEY_TOLERANCE)

    def test_item_total_no_longer_doubles(self):
        record = _record()
        extractor._prune_total_rows(record)
        item_sum = sum(item.amount for item in record.line_items if item.amount is not None)
        # Before the fix this was ~2x the subtotal (357,191,560.50 vs 178,596,280.25).
        self.assertLess(item_sum, record.subtotal * 1.05)

    def test_mismatch_is_reported_and_never_ok(self):
        record = _record()
        notes, consistent, _derived = extractor._reconcile(record)
        self.assertFalse(consistent)
        self.assertIn("mismatch", notes)
        _confidence, status = extractor._score(record, consistent)
        self.assertNotEqual(status, extractor.STATUS_OK,
                            "a wrong total must never be labelled 'Extracted'")


if __name__ == "__main__":
    unittest.main(verbosity=2)
