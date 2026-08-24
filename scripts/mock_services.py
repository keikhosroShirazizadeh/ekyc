"""Stand-ins for the two services this platform talks to, for local testing.

    uvicorn scripts.mock_services:app --port 9000

Then point the backend at them:

    EKYC_IDENTITY_PROVIDER=http
    EKYC_IDENTITY_URL=http://localhost:9000/identity/verify
    EKYC_COMPLETION_URL=http://localhost:9000/ekyc/completed
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging

from fastapi import FastAPI, Request

logging.basicConfig(level=logging.INFO)
app = FastAPI(title="Mock identity + completion services")
SECRET = "change-me"

# pretend national registry
REGISTRY = {
    "0499370899": {"firstName": "علی", "lastName": "رضایی", "birthDate": "1370/05/12"},
    "0064561538": {"firstName": "مریم", "lastName": "کاظمی", "birthDate": "1365/11/02"},
}


@app.post("/identity/verify")
async def verify(request: Request):
    q = await request.json()
    row = REGISTRY.get(str(q.get("nationalCode", "")))
    matched = bool(row) and all(
        str(q.get(k, "")).strip() == v for k, v in row.items())
    return {"result": {"matched": matched,
                       "message": "اطلاعات مطابقت دارد" if matched
                                  else "اطلاعات با سوابق ثبت احوال مطابقت ندارد"}}


@app.post("/ekyc/completed")
async def completed(request: Request):
    body = await request.body()
    ts = request.headers.get("X-Ekyc-Timestamp", "")
    expected = hmac.new(SECRET.encode(), f"{ts}.".encode() + body, hashlib.sha256).hexdigest()
    valid = hmac.compare_digest(expected, request.headers.get("X-Ekyc-Signature", ""))
    payload = json.loads(body)
    logging.info("completion for %s signature_valid=%s", payload.get("session_id"), valid)
    return {"accepted": valid, "reference": payload.get("reference")}
