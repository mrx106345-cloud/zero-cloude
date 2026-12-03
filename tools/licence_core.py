"""Canonical licence key format shared by the Pryonx generator and the products.

Key layout::

    ZC2-<PRODUCT>-<VERSION>-<MCH>-<EXPIRY>-<SIG>

- PRODUCT  : LITE | STANDARD | PRO
- VERSION  : exact APP_VERSION the key was minted for (a version bump invalidates it)
- MCH      : 12-hex machine fingerprint - one ID covers every edition on that PC
- EXPIRY   : YYYYMMDD, or the literal LIFETIME
- SIG      : HMAC-SHA256(secret, "PRODUCT|VERSION|MCH|EXPIRY")[:20].upper()

The product embeds an equivalent implementation inside ``zc_ui.py`` (which must stay
self-contained and byte-identical across editions); this module is the single source
of truth for the generator and the shared test vectors that prove parity.
"""

from __future__ import annotations

import hashlib
import hmac
import platform
import re
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

PRODUCTS = ("LITE", "STANDARD", "PRO")
KEY_PREFIX = "ZC2"
LIFETIME = "LIFETIME"
SIG_LENGTH = 20
MCH_LENGTH = 12

#: Licence-signing secret. Split into XOR fragments so the product binary does not
#: carry the key material as one obvious string. This is obfuscation, not real
#: protection - see the plan's honest-limits note.
_SECRET_PARTS = (
    b"\x9f\x3c\x71\xa2\x55\x0e\xd8\x44\x6b\x19\xf0\x82",
    b"\x4d\x77\x2e\xb9\x31\xc6\x05\x9a\xd2\x88\x1f\x63",
    b"\xd1\x05\xac\x40\x7e\xf6\x23\xcb\x56\x90\x4a\x7d",
)


def _xor(*parts: bytes) -> bytes:
    out = bytearray(parts[0])
    for part in parts[1:]:
        for i, b in enumerate(part):
            out[i] ^= b
    return bytes(out)


def licence_secret() -> bytes:
    """Reassemble the signing secret from its fragments."""
    return _xor(*_SECRET_PARTS)


def machine_guid() -> str:
    """Raw machine identifier: Windows MachineGuid, else a MAC/hostname fallback."""
    try:
        import winreg  # noqa: PLC0415 - Windows-only, guarded
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SOFTWARE\Microsoft\Cryptography") as key:
            value, _ = winreg.QueryValueEx(key, "MachineGuid")
            if value:
                return str(value)
    except Exception:  # noqa: BLE001 - non-Windows or restricted registry
        pass
    return f"{uuid.getnode():x}|{platform.node()}|{platform.machine()}"


def machine_fingerprint() -> str:
    """12-hex machine ID shown to customers and embedded in keys."""
    digest = hashlib.sha256(f"ZC-MCH|{machine_guid()}".encode()).hexdigest()
    return digest[:MCH_LENGTH].upper()


def format_machine_id(code: str) -> str:
    """Display form XXXX-XXXX-XXXX; the stored form is the bare 12 hex chars."""
    return "-".join(code[i:i + 4] for i in range(0, 12, 4))


def normalise_machine_id(text: str) -> str:
    """Accept pasted/display forms; return the canonical 12-hex string."""
    return re.sub(r"[^0-9A-Fa-f]", "", text or "").upper()[:MCH_LENGTH]


def _signature(product: str, version: str, mch: str, expiry: str) -> str:
    payload = f"{product}|{version}|{mch}|{expiry}".encode()
    return hmac.new(licence_secret(), payload, hashlib.sha256).hexdigest()[:SIG_LENGTH].upper()


def issue_key(product: str, version: str, machine_id: str,
              expiry: str | date | datetime | None = None,
              *, days: int | None = None) -> str:
    """Mint a licence key. ``expiry`` may be a date/datetime, 'LIFETIME', or None
    (requires ``days``). ``days`` counts from today."""
    product = product.upper()
    if product not in PRODUCTS:
        raise ValueError(f"unknown product: {product}")
    version = str(version).strip()
    if not re.fullmatch(r"[0-9][0-9A-Za-z.]*", version) or "-" in version:
        raise ValueError("version must not contain '-'")
    mch = normalise_machine_id(machine_id)
    if len(mch) != MCH_LENGTH:
        raise ValueError("machine id must be 12 hex characters")
    if expiry is None:
        if days is None:
            raise ValueError("expiry date or days required (or 'LIFETIME')")
        expiry = date.today() + timedelta(days=days)
    if isinstance(expiry, datetime):
        expiry = expiry.date()
    if isinstance(expiry, date):
        expiry_str = expiry.strftime("%Y%m%d")
    else:
        expiry_str = str(expiry).strip().upper()
        if expiry_str != LIFETIME and not re.fullmatch(r"\d{8}", expiry_str):
            raise ValueError("expiry must be YYYYMMDD or LIFETIME")
    sig = _signature(product, version, mch, expiry_str)
    return f"{KEY_PREFIX}-{product}-{version}-{mch}-{expiry_str}-{sig}"


def _parse_key(key: str) -> tuple[str, str, str, str, str] | None:
    parts = (key or "").strip().upper().split("-")
    if len(parts) != 6 or parts[0] != KEY_PREFIX:
        return None
    _, product, version, mch, expiry, sig = parts
    if product not in PRODUCTS or not re.fullmatch(r"[0-9A-F]{12}", mch):
        return None
    if expiry != LIFETIME and not re.fullmatch(r"\d{8}", expiry):
        return None
    if not re.fullmatch(r"[0-9A-F]{%d}" % SIG_LENGTH, sig):
        return None
    return product, version, mch, expiry, sig


def verify_key(key: str, *, product: str, version: str,
               machine_id: str | None = None,
               today: date | None = None) -> tuple[bool, str]:
    """Strict verification: product, version, machine, expiry and signature."""
    parsed = _parse_key(key)
    if parsed is None:
        return False, ("Malformed key: expected "
                       "ZC2-<PRODUCT>-<VERSION>-<MACHINE>-<EXPIRY>-<SIGNATURE>.")
    key_product, key_version, mch, expiry, sig = parsed
    product = product.upper()
    if key_product != product:
        return False, f"Key was issued for the {key_product.title()} edition, not {product.title()}."
    if key_version != version:
        return False, (f"Key was issued for version {key_version}; this product is "
                       f"{version}. Request a new key from Pryonx.")
    local = machine_id if machine_id is not None else machine_fingerprint()
    if normalise_machine_id(local) != mch:
        return False, ("Key is bound to a different machine. Send your current "
                       "Machine ID to Pryonx for a new key.")
    if expiry != LIFETIME:
        day = today or date.today()
        if day.strftime("%Y%m%d") > expiry:
            return False, f"Key expired on {expiry[:4]}-{expiry[4:6]}-{expiry[6:]}."
    expected = _signature(key_product, key_version, mch, expiry)
    if not hmac.compare_digest(expected, sig):
        return False, "Signature mismatch: this key was not issued by Pryonx."
    return True, "Licence verified offline."


def key_info(key: str) -> dict:
    """Human-readable summary of a key for the generator's recent-keys list."""
    parsed = _parse_key(key)
    if parsed is None:
        return {}
    product, version, mch, expiry, _ = parsed
    return {"product": product, "version": version, "machine": mch,
            "expiry": expiry, "key": key}


def default_key_path() -> Path:
    base = Path.home() / ".pryonx" / "licence_keys.json"
    return base


def save_key_record(record: dict, path: Path | None = None) -> None:
    import json
    target = path or default_key_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if target.exists():
        try:
            rows = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rows = []
    rows.append(record)
    target.write_text(json.dumps(rows[-50:], indent=2), encoding="utf-8")
