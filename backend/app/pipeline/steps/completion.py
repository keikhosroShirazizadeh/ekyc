"""Final step - calls the downstream success service and issues a reference code."""
from __future__ import annotations

import time

from ..base import Step, StepResult, Submission
from ..registry import step


@step("completion")
class CompletionStep(Step):
    title = "ثبت نهایی"
    description = "نتیجه احراز هویت برای سامانه مقصد ارسال می‌شود."
    accepts = "json"
    auto = True                     # runs without any user submission

    def run(self, session, submission: Submission) -> StepResult:
        summary = {
            "session_id": session.id,
            "identity": session.identity,
            "started_at": int(session.created_at),
            "steps": [
                {"id": sid, "passed": r.passed, "score": round(r.score, 4),
                 "attempts": r.attempts, "reasons": r.reasons}
                for sid, r in session.records.items()
            ],
            "decision": "approved",
        }
        response = self.services.completion.fire(summary)
        session.reference = response.get("reference")

        required_ok = response.get("called", False) is False or response.get("ok", False)
        if not required_ok and self.p("fail_on_hook_error", True):
            return StepResult(False, 0.0, ["completion_hook_failed"],
                              {"hook": response}, fatal=False)
        return StepResult(True, 1.0, [], {"hook": response,
                                          "reference": session.reference,
                                          "finished_at": int(time.time())})
