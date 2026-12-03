"""Licence v2 (ZC2-) tests: format, binding, expiry and product parity."""

from __future__ import annotations

import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PRODUCT = ROOT / "product_1_lite"
for extra in (str(PRODUCT), str(ROOT / "tools")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import licence_core                                   # noqa: E402
import zc_ui                                          # noqa: E402

MCH = "A1B2C3D4E5F6"
VERSION = "9.9.9"
FUTURE = (date.today() + timedelta(days=365)).strftime("%Y%m%d")
PAST = (date.today() - timedelta(days=1)).strftime("%Y%m%d")


def _key(product="LITE", version=VERSION, mch=MCH, expiry=FUTURE):
    return licence_core.issue_key(product, version, machine_id=mch, expiry=expiry)


class CoreFormatTests(unittest.TestCase):
    def test_round_trip(self):
        ok, msg = licence_core.verify_key(
            _key(), product="lite", version=VERSION, machine_id=MCH)
        self.assertTrue(ok, msg)

    def test_lifetime_accepted(self):
        key = _key(expiry="LIFETIME")
        ok, _ = licence_core.verify_key(key, product="LITE",
                                        version=VERSION, machine_id=MCH)
        self.assertTrue(ok)

    def test_rejects_wrong_machine_version_product_expiry(self):
        key = _key()
        for kwargs in ({"machine_id": "000000000000"},
                       {"version": "0.0.1"}, {"product": "PRO"},
                       {"today": date(2999, 1, 1)}):
            base = {"product": "LITE", "version": VERSION, "machine_id": MCH}
            base.update(kwargs)
            ok, _ = licence_core.verify_key(key, **base)
            self.assertFalse(ok, f"should reject {kwargs}")

    def test_rejects_malformed_and_tampered(self):
        for bad in ("", "ZC-LITE-20260101-ABC", "garbage",
                    _key()[:-1] + ("0" if _key()[-1] != "0" else "1")):
            ok, _ = licence_core.verify_key(bad, product="LITE",
                                            version=VERSION, machine_id=MCH)
            self.assertFalse(ok, f"should reject {bad!r}")

    def test_machine_id_normalisation(self):
        self.assertEqual(licence_core.normalise_machine_id("a1b2-c3d4 e5f6"), MCH)
        with self.assertRaises(ValueError):
            licence_core.issue_key("LITE", VERSION, "tooshort", FUTURE)


class ProductVerifyTests(unittest.TestCase):
    """zc_ui.verify_license_v2 must accept generator-issued keys and reject bad ones."""

    def setUp(self):
        self._fp = mock.patch.object(zc_ui, "machine_fingerprint",
                                     return_value=MCH)
        self._fp.start()
        self.addCleanup(self._fp.stop)

    def _key_for_this_product(self, **kw):
        params = dict(product=zc_ui.PRODUCT.upper(),
                      version=zc_ui.APP_VERSION, machine_id=MCH, expiry=FUTURE)
        params.update(kw)
        return licence_core.issue_key(**params)

    def test_valid_key_accepted(self):
        ok, msg = zc_ui.verify_license_v2(self._key_for_this_product())
        self.assertTrue(ok, msg)

    def test_wrong_machine_rejected(self):
        ok, _ = zc_ui.verify_license_v2(self._key_for_this_product(machine_id="F6E5D4C3B2A1"))
        self.assertFalse(ok)

    def test_wrong_version_rejected(self):
        ok, _ = zc_ui.verify_license_v2(self._key_for_this_product(version="0.0.0"))
        self.assertFalse(ok)

    def test_expired_rejected(self):
        ok, _ = zc_ui.verify_license_v2(self._key_for_this_product(expiry=PAST))
        self.assertFalse(ok)

    def test_other_edition_rejected(self):
        other = "PRO" if zc_ui.PRODUCT.upper() != "PRO" else "LITE"
        ok, _ = zc_ui.verify_license_v2(self._key_for_this_product(product=other))
        self.assertFalse(ok)

    def test_old_zc_format_rejected(self):
        old = zc_ui.issue_license(zc_ui.PRODUCT, FUTURE)
        ok, _ = zc_ui.verify_license_v2(old)
        self.assertFalse(ok)

    def test_parity_with_generator_secret(self):
        # The product's embedded secret must produce the same signature as the
        # canonical tools/licence_core.py - this is the parity guarantee.
        product, version, mch, expiry = "LITE", VERSION, MCH, FUTURE
        canonical = licence_core._signature(product, version, mch, expiry)
        embedded = zc_ui._licence_signature(product, version, mch, expiry)
        self.assertEqual(canonical, embedded)
        self.assertEqual(licence_core.licence_secret(), zc_ui._licence_secret())


if __name__ == "__main__":
    unittest.main(verbosity=2)
