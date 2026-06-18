"""Text-to-speech service backed by OpenAI audio output."""

from __future__ import annotations

from dataclasses import dataclass
import base64

import httpx
from fastapi import HTTPException, status

from app.core.config import settings


@dataclass
class SpeechResult:
    audio_bytes: bytes
    mime_type: str
    format: str


def _audio_headers() -> dict[str, str]:
    if not settings.OPENAI_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="OPENAI_API_KEY is not configured for TTS.",
        )
    return {"Authorization": f"Bearer {settings.OPENAI_API_KEY}"}


def _normalize_format(audio_format: str | None) -> str:
    format_value = (audio_format or settings.VOICE_TTS_FORMAT).lower()
    if format_value not in {"mp3", "wav"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported audio format. Use 'mp3' or 'wav'.",
        )
    return format_value


def _mime_type_for(audio_format: str) -> str:
    return "audio/wav" if audio_format == "wav" else "audio/mpeg"


async def synthesize_text(
    text: str,
    voice: str | None = None,
    audio_format: str | None = None,
) -> SpeechResult:
    """Synthesize assistant text into audio via Chat Completions audio output."""
    if not text.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text for speech synthesis cannot be empty.",
        )
    output_format = _normalize_format(audio_format)
    payload = {
        "model": settings.VOICE_TTS_MODEL,
        "modalities": ["text", "audio"],
        "audio": {
            "voice": voice or settings.VOICE_TTS_VOICE,
            "format": output_format,
        },
        "messages": [
            {
                "role": "user",
                "content": f"Read the following text naturally in Chinese when applicable: {text}",
            }
        ],
    }

    endpoint = f"{settings.OPENAI_BASE_URL.rstrip('/')}/chat/completions"
    timeout = httpx.Timeout(settings.OPENAI_AUDIO_TIMEOUT_SEC)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                endpoint,
                headers={**_audio_headers(), "Content-Type": "application/json"},
                json=payload,
            )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text or "TTS provider request failed."
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"TTS provider error: {detail}",
        ) from exc
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"TTS network error: {exc}",
        ) from exc

    payload = response.json()
    choices = payload.get("choices") or []
    message = (choices[0] or {}).get("message") if choices else None
    audio_payload = (message or {}).get("audio") or {}
    encoded_audio = audio_payload.get("data")
    if not encoded_audio:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="TTS provider returned no audio data.",
        )

    try:
        audio_bytes = base64.b64decode(encoded_audio)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to decode provider audio output.",
        ) from exc

    return SpeechResult(
        audio_bytes=audio_bytes,
        mime_type=_mime_type_for(output_format),
        format=output_format,
    )
