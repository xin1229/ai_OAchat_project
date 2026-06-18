"""Speech-to-text service backed by the OpenAI audio transcription endpoint."""

from __future__ import annotations

from dataclasses import dataclass

import httpx
from fastapi import HTTPException, UploadFile, status

from app.core.config import settings


@dataclass
class TranscriptionResult:
    text: str
    duration_ms: int | None = None
    language: str | None = None


def _audio_headers() -> dict[str, str]:
    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OPENAI_API_KEY is not configured for ASR.",
        )
    return {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"}


def _parse_duration_ms(payload: dict) -> int | None:
    duration = payload.get("duration")
    if duration is None:
        usage = payload.get("usage") or {}
        duration = usage.get("seconds")
    if isinstance(duration, (int, float)):
        return int(duration * 1000)
    return None


async def transcribe_audio_file(audio_file: UploadFile) -> TranscriptionResult:
    """Transcribe uploaded audio through OpenAI's audio transcription API."""
    if not audio_file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Audio file name is required.",
        )
    audio_bytes = await audio_file.read()
    if not audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    form_data = {
        "model": settings.VOICE_ASR_MODEL,
        "response_format": "verbose_json",
    }
    if settings.VOICE_ASR_LANGUAGE:
        form_data["language"] = settings.VOICE_ASR_LANGUAGE

    files = {
        "file": (
            audio_file.filename,
            audio_bytes,
            audio_file.content_type or "application/octet-stream",
        )
    }

    endpoint = f"{settings.OPENAI_BASE_URL.rstrip('/')}/audio/transcriptions"
    timeout = httpx.Timeout(settings.OPENAI_AUDIO_TIMEOUT_SEC)

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                endpoint,
                headers=_audio_headers(),
                data=form_data,
                files=files,
            )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text or "ASR provider request failed."
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"ASR provider error: {detail}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"ASR network error: {exc}",
        ) from exc

    payload = response.json()
    text = (payload.get("text") or "").strip()
    if not text:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="ASR provider returned an empty transcript.",
        )

    return TranscriptionResult(
        text=text,
        duration_ms=_parse_duration_ms(payload),
        language=payload.get("language"),
    )
