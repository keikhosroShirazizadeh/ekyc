"""Iranian national code (کد ملی) validation and normalisation."""
from __future__ import annotations

import re

_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_INVALID = {str(d) * 10 for d in range(10)}


def normalize_digits(text: str) -> str:
    return (text or "").translate(_FA_DIGITS)


def normalize(code: str) -> str:
    return re.sub(r"\D", "", normalize_digits(code or "")).zfill(10)[-10:]


def is_valid(code: str) -> bool:
    """Check the standard mod-11 check digit."""
    c = normalize(code)
    if len(c) != 10 or not c.isdigit() or c in _INVALID:
        return False
    total = sum(int(c[i]) * (10 - i) for i in range(9))
    r = total % 11
    check = int(c[9])
    return check == r if r < 2 else check == 11 - r


_JALALI_RE = re.compile(r"^(1[2-4]\d{2})[/-](\d{1,2})[/-](\d{1,2})$")
_ISO_RE = re.compile(r"^(1[89]\d{2}|20\d{2})-(\d{1,2})-(\d{1,2})$")


def normalize_birth_date(value: str) -> tuple[str, str] | None:
    """Accept 1370/05/12 or 1991-08-03; return (calendar, normalised)."""
    v = normalize_digits(str(value or "")).strip()
    m = _JALALI_RE.match(v)
    if m:
        y, mo, d = (int(x) for x in m.groups())
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return "jalali", f"{y:04d}/{mo:02d}/{d:02d}"
        return None
    m = _ISO_RE.match(v)
    if m:
        y, mo, d = (int(x) for x in m.groups())
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return "gregorian", f"{y:04d}-{mo:02d}-{d:02d}"
    return None
