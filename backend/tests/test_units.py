from app.services.national_id import is_valid, normalize, normalize_birth_date
from app.services.sentence_bank import draw_challenge, number_to_words
from app.services.identity_provider import IdentityQuery, MockIdentityProvider, dig
from app.services.asr import keyword_recall
from app.pipeline.registry import known


def test_national_id_checksum():
    assert is_valid("0499370899")          # known-valid sample
    assert not is_valid("0499370898")
    assert not is_valid("1111111111")
    assert normalize("۰۴۹۹۳۷۰۸۹۹") == "0499370899"


def test_birth_date_formats():
    assert normalize_birth_date("1370/5/12") == ("jalali", "1370/05/12")
    assert normalize_birth_date("1991-08-03") == ("gregorian", "1991-08-03")
    assert normalize_birth_date("nonsense") is None


def test_number_words_and_challenge():
    assert number_to_words(1234) == "هزار و دویست و سی و چهار"
    a, b = draw_challenge("علی رضایی"), draw_challenge("علی رضایی")
    assert a["nonce"] != b["nonce"]
    assert a["number_words"] in a["text"]


def test_mock_provider_and_dig():
    r = MockIdentityProvider().verify(IdentityQuery("0499370899", "علی", "رضایی", "1370/05/12"))
    assert r.matched
    assert dig({"result": {"matched": True}}, "result.matched") is True
    assert dig({"a": [{"b": 2}]}, "a.0.b") == 2


def test_keyword_recall():
    assert keyword_recall("کد من هزار و دویست است", ["هزار", "دویست"]) == 1.0
    assert keyword_recall("چیز دیگری گفتم", ["هزار"]) == 0.0


def test_all_step_types_registered():
    from app.pipeline import registry
    registry.autodiscover()
    for t in ("face_capture", "head_turn", "identity_form", "speech_challenge", "completion"):
        assert t in known()
