# افزودن یا حذف یک مرحله

هر مرحله دو تکه دارد: یک کلاس Python در بک‌اند و یک کامپوننت React در فرانت‌اند.
هیچ فایل دیگری لازم نیست تغییر کند.

## ۱) کلاس مرحله

`backend/app/pipeline/steps/otp_sms.py`:

```python
from ..base import Step, StepResult, Submission
from ..registry import step


@step("otp_sms")                     # این نام در pipeline.yaml و در فرانت‌اند استفاده می‌شود
class OtpSmsStep(Step):
    title = "کد پیامکی"
    description = "کد ۶ رقمی ارسال‌شده را وارد کنید."
    accepts = "json"                 # json | multipart

    def prepare(self, session):      # وقتی این مرحله فعال می‌شود صدا زده می‌شود
        code = f"{secrets.randbelow(10**6):06d}"
        session.state[self.id] = {"code": code, "issued_at": time.time()}
        self.services.sms.send(session.identity["mobile"], code)

    def manifest(self, session):     # چیزی که فرانت‌اند برای رندر لازم دارد
        return {"length": 6, "ttl": self.p("ttl", 120)}

    def run(self, session, submission: Submission) -> StepResult:
        expected = session.state.get(self.id, {}).get("code")
        given = str(submission.fields.get("code", "")).strip()
        if not expected:
            return StepResult(False, 0.0, ["challenge_not_issued"])
        if given != expected:
            return StepResult(False, 0.0, ["otp_mismatch"])
        return StepResult(True, 1.0, [], {"verified_at": time.time()})
```

نکته‌ها:
- `self.p("key", default)` پارامترهای YAML را می‌خواند.
- `self.services` به مدل‌ها، سرویس استعلام، replay guard و … دسترسی می‌دهد.
- `StepResult.fatal=True` یعنی نشست بدون تلاش مجدد رد شود.
- `auto = True` یعنی مرحله بدون ورودی کاربر روی سرور اجرا شود (مثل `completion`).

## ۲) ثبت در pipeline

`backend/config/pipeline.yaml` — ترتیب همین فایل، ترتیب اجرا است:

```yaml
  - id: otp
    type: otp_sms
    required: true
    max_attempts: 3
    params: { ttl: 120 }
```

حذف یک مرحله: `enabled: false` بگذارید یا خطوطش را بردارید.
جابه‌جایی: ترتیب آیتم‌ها را عوض کنید. مرحله اختیاری: `required: false`
(اگر رد شود، نشست ادامه پیدا می‌کند).

## ۳) کامپوننت رابط کاربری

`frontend/src/steps/OtpStep.jsx` بسازید و در `frontend/src/steps/index.js` اضافه کنید:

```js
export const STEP_COMPONENTS = {
  ...,
  otp_sms: OtpStep
}
```

کامپوننت این props را می‌گیرد: `step` (شامل `params` از `manifest`)، `submit`،
`retry`، `busy` و `reasons`. برای ارسال:

```js
submit({ payload: { code } })                  // JSON
submit({ files: { video: blob } })             // multipart
```

اگر کامپوننتی ثبت نشده باشد، `GenericStep` نمایش داده می‌شود و برنامه نمی‌شکند.

## ۴) پیام‌های خطا

کدهای `reasons` را در `frontend/src/lib/reasons.js` به متن فارسی نگاشت کنید.

## تست

`backend/tests/test_flow_e2e.py` را الگو بگیرید؛ کل جریان با `TestClient` و مدیای
مصنوعی بدون دوربین اجرا می‌شود.
