"""Schemas for voice transcription, synthesis, and voice-chat workflows."""

from __future__ import annotations

import base64

from pydantic import BaseModel, Field

from app.ai.agent.agents import DEFAULT_AGENT


class VoiceTranscriptionResponse(BaseModel):
    text: str = Field(description="Transcribed text from the uploaded audio.")
    duration_ms: int | None = Field(
        default=None,
        description="Optional audio duration in milliseconds.",
    )
    language: str | None = Field(
        default=None,
        description="Detected or requested language code.",
    )


class VoiceSynthesisRequest(BaseModel):
    text: str = Field(description="Assistant text that should be converted to audio.")
    voice: str | None = Field(
        default=None,
        description="Preferred voice identifier for the TTS provider.",
    )
    format: str = Field(
        default="mp3",
        description="Requested output audio format.",
    )


class VoiceChatResponse(BaseModel):
    transcript: str = Field(description="Final transcript generated from the user's audio.")
    answer: str = Field(description="Assistant answer text returned by the conversation service.")
    thread_id: str | None = Field(
        default=None,
        description="Conversation thread id for multi-turn continuation.",
    )
    run_id: str | None = Field(
        default=None,
        description="LangGraph run id returned by the agent invocation.",
    )
    audio_ready: bool = Field(
        default=False,
        description="Whether assistant audio has been generated for the response.",
    )
    audio_base64: str | None = Field(
        default=None,
        description="Base64 encoded assistant audio for first-pass voice playback.",
    )
    audio_mime_type: str | None = Field(
        default=None,
        description="MIME type of the generated assistant audio.",
    )


def encode_audio_base64(audio_bytes: bytes) -> str:
    """Encode audio bytes for transport in JSON responses."""
    return base64.b64encode(audio_bytes).decode("utf-8")


class VoiceChatOptions(BaseModel):
    thread_id: str | None = Field(
        default=None,
        description="Existing conversation thread id to continue.",
    )
    agent_id: str = Field(
        default=DEFAULT_AGENT,
        description="Agent id to use for the voice interaction.",
        min_length=1,
    )
    stream_tokens: bool = Field(
        default=False,
        description="Reserved for future streaming voice chat support.",
    )
