"""HTTP voice endpoints that will later be backed by real ASR/TTS providers."""

from __future__ import annotations

from uuid import uuid4

from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import Response

from app.api.schema.chatSchema import UserInput
from app.api.schema.voiceSchema import (
    VoiceChatOptions,
    VoiceChatResponse,
    VoiceSynthesisRequest,
    VoiceTranscriptionResponse,
    encode_audio_base64,
)
from app.services.conversation_service import invoke_conversation
from app.voice.asr_service import transcribe_audio_file
from app.voice.tts_service import synthesize_text

voice_router = APIRouter(prefix="/voice", tags=["voice"])


@voice_router.post("/transcribe", response_model=VoiceTranscriptionResponse)
async def transcribe(audio_file: UploadFile = File(...)) -> VoiceTranscriptionResponse:
    result = await transcribe_audio_file(audio_file)
    return VoiceTranscriptionResponse(
        text=result.text,
        duration_ms=result.duration_ms,
        language=result.language,
    )


@voice_router.post("/speak")
async def speak(request: VoiceSynthesisRequest) -> Response:
    speech = await synthesize_text(
        text=request.text,
        voice=request.voice,
        audio_format=request.format,
    )
    return Response(content=speech.audio_bytes, media_type=speech.mime_type)


@voice_router.post("/chat", response_model=VoiceChatResponse)
async def voice_chat(
    audio_file: UploadFile = File(...),
    thread_id: str | None = Form(default=None),
    agent_id: str = Form(default=VoiceChatOptions.model_fields["agent_id"].default),
) -> VoiceChatResponse:
    thread_id_value = thread_id or str(uuid4())
    transcript = await transcribe_audio_file(audio_file)
    response = await invoke_conversation(
        UserInput(message=transcript.text, thread_id=thread_id_value, agent_id=agent_id)
    )
    speech = await synthesize_text(response.content)
    return VoiceChatResponse(
        transcript=transcript.text,
        answer=response.content,
        thread_id=thread_id_value,
        run_id=response.run_id,
        audio_ready=True,
        audio_base64=encode_audio_base64(speech.audio_bytes),
        audio_mime_type=speech.mime_type,
    )
