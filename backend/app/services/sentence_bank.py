"""Persian challenge sentences for the spoken-liveness step.

Every challenge embeds a freshly drawn number spelled out in words, so the exact
utterance has never existed before: a pre-recorded clip cannot satisfy it.
"""
from __future__ import annotations

import random
import secrets

ONES = ["", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه"]
TEENS = ["ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده",
         "هجده", "نوزده"]
TENS = ["", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود"]
HUNDREDS = ["", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد",
            "هشتصد", "نهصد"]


def number_to_words(n: int) -> str:
    if n == 0:
        return "صفر"
    parts: list[str] = []
    if n >= 1000:
        thousands = n // 1000
        parts.append("هزار" if thousands == 1 else f"{number_to_words(thousands)} هزار")
        n %= 1000
    if n >= 100:
        parts.append(HUNDREDS[n // 100])
        n %= 100
    if 10 <= n <= 19:
        parts.append(TEENS[n - 10])
    else:
        if n >= 20:
            parts.append(TENS[n // 10])
            n %= 10
        if n > 0:
            parts.append(ONES[n])
    return " و ".join(p for p in parts if p)


TEMPLATES = [
    "من {name_hint} هستم و کد تأیید من {num} است.",
    "امروز برای احراز هویت آمده‌ام و شماره امنیتی من {num} است.",
    "این ویدیو برای تأیید هویت من ضبط می‌شود، کد {num}.",
    "با صدای خودم اعلام می‌کنم شماره تأیید {num} را می‌گویم.",
    "درخواست احراز هویت من با کد {num} ثبت شود.",
    "من مالک این حساب هستم و عدد {num} را می‌خوانم.",
]


def draw_challenge(full_name: str | None = None, rng: random.Random | None = None) -> dict:
    rng = rng or random.SystemRandom()
    number = rng.randint(1000, 9999)
    template = rng.choice(TEMPLATES)
    name_hint = (full_name or "").strip()
    if "{name_hint}" in template and not name_hint:
        template = TEMPLATES[1]
    text = template.format(num=number_to_words(number), name_hint=name_hint)
    return {
        "nonce": secrets.token_urlsafe(9),
        "number": number,
        "number_words": number_to_words(number),
        "text": text,
        "keywords": [w for w in number_to_words(number).split() if w != "و"],
    }
