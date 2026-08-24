# معماری

```
مرورگر (React)                       سرویس (FastAPI)
──────────────                       ────────────────
CameraFrame ──عکس/ویدیو──▶  POST /api/v1/sessions/{id}/steps/{step}
                                     │
                            Pipeline.submit()
                                     │
                            Step.run(session, submission)
                                     ├── FaceAnalyzer (MediaPipe)  ← لندمارک، زاویه سر، کراپ لب
                                     ├── AntiSpoofDetector (ONNX)  ← MiniFAS
                                     ├── AVSyncScorer (ONNX)       ← SyncLite
                                     ├── IdentityProvider (HTTP)   ← سرویس استعلام هویت
                                     ├── ReplayGuard               ← هش دقیق و ادراکی
                                     └── CompletionHook (HMAC)     ← سرویس موفقیت
                                     │
◀── وضعیت نشست + مرحله بعدی ─────────┘
```

## چرخه یک نشست

1. `POST /sessions` نشست می‌سازد و `Pipeline.begin()` اولین مرحله را آماده می‌کند
   (`prepare()` چالش را تولید می‌کند: ترتیب چرخش سر، جمله فارسی و …).
2. پاسخ شامل `current_step` است: `type`، `title`، `accepts` و `params`
   (خروجی `manifest()`). فرانت‌اند بر اساس `type` کامپوننت را انتخاب می‌کند.
3. کاربر مرحله را ارسال می‌کند؛ `Step.run()` نتیجه می‌دهد. موفق → مکان‌نما جلو
   می‌رود و مرحله بعد آماده می‌شود. ناموفق → `attempts` زیاد می‌شود و کاربر
   تا سقف `max_attempts` دوباره تلاش می‌کند.
4. بعد از آخرین مرحله، `completion` (که `auto=True` است) خودکار اجرا می‌شود،
   وب‌هوک موفقیت را با امضای HMAC می‌زند و کد پیگیری برمی‌گرداند.

## نقاط توسعه

| چیزی که می‌خواهید عوض کنید | کجا |
|---|---|
| افزودن/حذف/جابه‌جایی مرحله | `backend/config/pipeline.yaml` + `steps/` + `frontend/src/steps/index.js` |
| ذخیره‌سازی نشست (Redis و …) | پروتکل `SessionStore` در `app/storage.py` |
| ذخیره مدیا (S3 و …) | `ArtifactStore` در `app/storage.py` |
| سرویس استعلام هویت | `EKYC_IDENTITY_*` یا `register_provider()` |
| مدل‌ها | جایگزینی فایل‌های `app/ml/weights/*.onnx` + `*.json` |
| تطبیق چهره واقعی | `face_signature.set_matcher()` |
| گفتار به متن | `EKYC_ASR_URL` |

## API

| متد | مسیر | کار |
|---|---|---|
| GET | `/api/v1/health` | وضعیت سرویس، بارگذاری مدل‌ها، بک‌اند چهره |
| GET | `/api/v1/pipeline` | تعریف مراحل (برای پنل مدیریت یا تست) |
| POST | `/api/v1/sessions` | ساخت نشست |
| GET | `/api/v1/sessions/{id}` | وضعیت فعلی |
| POST | `/api/v1/sessions/{id}/steps/{step}` | ارسال مرحله (JSON یا multipart) |
| POST | `/api/v1/sessions/{id}/steps/{step}/retry` | صدور چالش تازه |
| GET | `/api/v1/sessions/{id}/result` | نتیجه نهایی و کد پیگیری |

مستندات تعاملی: `http://localhost:8000/docs`

## نکته درباره چند-کارگری (multi-worker)

پیش‌فرض‌ها درون‌حافظه‌ای‌اند: `InMemorySessionStore` و `ReplayGuard`. اگر uvicorn را
با چند worker یا چند نمونه اجرا می‌کنید، این دو را با پیاده‌سازی Redis جایگزین
کنید، وگرنه نشست‌ها بین پروسه‌ها گم می‌شوند. گراف‌های MediaPipe thread-safe نیستند
و به همین دلیل برای هر درخواست یک نمونه ساخته می‌شود.
