"""Step 3 - identity data entry, validated against an external service."""
from __future__ import annotations

from ...services.identity_provider import IdentityQuery
from ...services.national_id import is_valid, normalize, normalize_birth_date, normalize_digits
from ..base import Step, StepResult, Submission
from ..registry import step

NAME_MIN = 2


@step("identity_form")
class IdentityFormStep(Step):
    title = "اطلاعات هویتی"
    description = "کد ملی، نام، نام خانوادگی و تاریخ تولد خود را وارد کنید."
    accepts = "json"

    def manifest(self, session) -> dict:
        return {
            "fields": [
                {"name": "national_id", "label": "کد ملی", "type": "text",
                 "inputmode": "numeric", "maxlength": 10, "required": True},
                {"name": "first_name", "label": "نام", "type": "text", "required": True},
                {"name": "last_name", "label": "نام خانوادگی", "type": "text", "required": True},
                {"name": "birth_date", "label": "تاریخ تولد", "type": "text",
                 "placeholder": "۱۳۷۰/۰۵/۱۲", "required": True},
            ],
            "birth_date_formats": ["jalali: 1370/05/12", "gregorian: 1991-08-03"],
        }

    def run(self, session, submission: Submission) -> StepResult:
        f = submission.fields
        national_id = normalize(str(f.get("national_id", "")))
        first_name = str(f.get("first_name", "")).strip()
        last_name = str(f.get("last_name", "")).strip()
        birth_raw = normalize_digits(str(f.get("birth_date", ""))).strip()

        reasons: list[str] = []
        if not is_valid(national_id):
            reasons.append("invalid_national_id")
        if len(first_name) < NAME_MIN:
            reasons.append("invalid_first_name")
        if len(last_name) < NAME_MIN:
            reasons.append("invalid_last_name")
        parsed = normalize_birth_date(birth_raw)
        if parsed is None:
            reasons.append("invalid_birth_date")
        if reasons:
            return StepResult(False, 0.0, reasons, {"stage": "format"})

        calendar, birth_date = parsed
        query = IdentityQuery(national_id, first_name, last_name, birth_date, calendar)
        result = self.services.identity.verify(query)

        details = {
            "stage": "provider", "provider": type(self.services.identity).__name__,
            "matched": result.matched, "message": result.message,
            "status_code": result.status_code,
        }
        if self.p("include_raw_response", False):
            details["raw"] = result.raw
        if result.error:
            details["error"] = result.error
            return StepResult(False, 0.0, ["identity_service_unavailable"], details,
                              fatal=self.p("fail_closed", False))
        if not result.matched:
            return StepResult(False, 0.0, ["identity_mismatch"], details)

        session.identity = {"national_id": national_id, "first_name": first_name,
                            "last_name": last_name, "birth_date": birth_date,
                            "calendar": calendar,
                            "full_name": f"{first_name} {last_name}".strip()}
        return StepResult(True, 1.0, [], details)
