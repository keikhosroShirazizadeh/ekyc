"""ASGI entrypoint:  uvicorn app.main:app --reload"""
from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .config import settings

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")

app = FastAPI(title=settings.app_name, version="1.0.0",
              description="Extensible eKYC pipeline: liveness, identity lookup, "
                          "spoken challenge with A/V sync verification.")
app.add_middleware(
    CORSMiddleware, allow_origins=settings.cors_origins or ["*"],
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/")
def root() -> dict:
    return {"service": settings.app_name, "docs": "/docs", "api": "/api/v1"}
