"""Bounded, credential-redacted diagnostics for upstream API failures."""
import logging
import os
import re


def log_failure(provider, exc, response=None, *, detail=None):
    if response is None:
        response = getattr(exc, "response", None)
    if response is not None and detail is None:
        try:
            body = response.json()
        except ValueError:
            body = {}
            if response.headers.get("Content-Type", "").startswith("text/plain"):
                detail = response.text
        if isinstance(body, dict):
            detail = body.get("error") or body.get("detail") or body.get("message") or detail
            if isinstance(detail, dict):
                detail = detail.get("message") or detail.get("error") or detail.get("code")
    if not isinstance(detail, str) or not detail:
        detail = "No provider error message"
    for name in ("GROQ_API_KEY", "TAVILY_API_KEY"):
        key = os.getenv(name)
        if key and key.strip():
            detail = detail.replace(key.strip(), "[redacted]")
    detail = re.sub(r"(?i)\b(?:bearer\s+\S+|(?:gsk_|tvly-)[\w-]+)", "[redacted]", detail)
    detail = " ".join(detail.split())[:400]
    status = response.status_code if response is not None else "none"
    logging.getLogger(__name__).warning("%s failure type=%s status=%s message=%s",
                                        provider, type(exc).__name__, status, detail)
