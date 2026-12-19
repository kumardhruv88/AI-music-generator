"""Voice profiles: create -> spoken consent -> takes -> ready (F12 enrolment)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, File, Header, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from automix.api.deps import enforce_limit, get_services
from automix.api.routes.files import _read_capped
from automix.container import Services
from automix.models import VoiceProfile, VoiceSample
from automix.voice.service import VoiceService

router = APIRouter(prefix="/v1/voices", tags=["voices"])

ClientId = Header(default=None, max_length=64, alias="X-Client-Id")
MAX_TAKE_MB = 25


class VoiceCreate(BaseModel):
    name: str = Field(min_length=1, max_length=60, examples=["My voice"])


class ChallengeOut(BaseModel):
    phrase: str
    expires_at: str
    attempts: int


class SampleOut(BaseModel):
    sample_id: str
    kind: str
    quality: dict[str, Any]
    created_at: datetime


class VoiceOut(BaseModel):
    voice_id: str
    name: str
    status: str
    challenge: ChallengeOut | None
    consent_verified: bool
    reference_seconds: float
    reference_version: int
    reference_url: str | None
    stats: dict[str, Any]
    samples: list[SampleOut]
    created_at: datetime


def _out(profile: VoiceProfile, samples: list[VoiceSample], base_url: str) -> VoiceOut:
    challenge = None
    if profile.challenge:
        challenge = ChallengeOut(phrase=profile.challenge["phrase"],
                                 expires_at=profile.challenge["expires_at"],
                                 attempts=profile.challenge.get("attempts", 0))
    return VoiceOut(
        voice_id=profile.id, name=profile.name, status=profile.status, challenge=challenge,
        consent_verified=profile.consent is not None,
        reference_seconds=profile.reference_seconds, reference_version=profile.reference_version,
        reference_url=(f"{base_url}/v1/voices/{profile.id}/reference"
                       if profile.reference_file_id else None),
        stats=profile.stats or {},
        samples=[SampleOut(sample_id=s.id, kind=s.kind, quality=s.quality,
                           created_at=s.created_at) for s in samples],
        created_at=profile.created_at,
    )


def _voices(services: Services) -> VoiceService:
    assert services.voices is not None
    return services.voices


def _render(services: Services, profile: VoiceProfile) -> VoiceOut:
    return _out(profile, _voices(services).samples(profile.id),
                services.settings.public_base_url.rstrip("/"))


@router.post("", response_model=VoiceOut, status_code=201)
def create_voice(body: VoiceCreate, services: Services = Depends(get_services),
                 client_id: str | None = ClientId) -> VoiceOut:
    return _render(services, _voices(services).create(client_id, body.name))


@router.get("", response_model=list[VoiceOut])
def list_voices(services: Services = Depends(get_services),
                client_id: str | None = ClientId) -> list[VoiceOut]:
    return [_render(services, p) for p in _voices(services).list(client_id)]


@router.get("/{voice_id}", response_model=VoiceOut)
def get_voice(voice_id: str, services: Services = Depends(get_services),
              client_id: str | None = ClientId) -> VoiceOut:
    return _render(services, _voices(services).get(voice_id, client_id))


@router.delete("/{voice_id}", status_code=204, response_model=None)
def delete_voice(voice_id: str, services: Services = Depends(get_services),
                 client_id: str | None = ClientId) -> Response:
    _voices(services).delete(voice_id, client_id)
    return Response(status_code=204)


@router.post("/{voice_id}/challenge", response_model=VoiceOut)
def renew_challenge(voice_id: str, services: Services = Depends(get_services),
                    client_id: str | None = ClientId) -> VoiceOut:
    return _render(services, _voices(services).renew_challenge(voice_id, client_id))


@router.post("/{voice_id}/consent")
async def submit_consent(voice_id: str, request: Request, file: UploadFile = File(...),
                         client_id: str | None = ClientId) -> JSONResponse:
    services: Services = get_services(request)
    enforce_limit(request, "upload")
    data = await _read_capped(file, MAX_TAKE_MB << 20)
    profile, check = await run_in_threadpool(
        _voices(services).submit_consent, voice_id, client_id, data,
        file.filename or "consent.webm")
    body = {"voice": _render(services, profile).model_dump(mode="json"), "check": check}
    # 200 either way: a failed match is an expected outcome the UI explains, not an error.
    return JSONResponse(body)


@router.post("/{voice_id}/samples")
async def add_sample(voice_id: str, request: Request, file: UploadFile = File(...),
                     client_id: str | None = ClientId) -> JSONResponse:
    services: Services = get_services(request)
    enforce_limit(request, "upload")
    data = await _read_capped(file, MAX_TAKE_MB << 20)
    # A rejected take raises VoiceQualityRejected: 422 with the full quality report attached.
    profile, report = await run_in_threadpool(
        _voices(services).add_sample, voice_id, client_id, data, file.filename or "take.webm")
    return JSONResponse({"voice": _render(services, profile).model_dump(mode="json"),
                         "quality": report.to_dict()}, status_code=201)


@router.get("/{voice_id}/insights")
def voice_insights(voice_id: str, services: Services = Depends(get_services),
                   client_id: str | None = ClientId) -> dict[str, Any]:
    """Quality trend, the settings the agent prefers for this voice, and what to do next."""
    assert services.agent is not None
    profile = _voices(services).get(voice_id, client_id)
    return services.agent.insights(
        profile, ready_seconds=services.settings.voice_ready_reference_s)


@router.get("/{voice_id}/reference")
def reference_audio(voice_id: str, services: Services = Depends(get_services),
                    client_id: str | None = ClientId) -> FileResponse:
    """The exact clip the converter clones from, so users can hear what the agent uses."""
    profile = _voices(services).get(voice_id, client_id)
    record = services.files.get(profile.reference_file_id or "")
    return FileResponse(services.files.local_path(record), media_type=record.mime,
                        filename=record.filename, headers={"Cache-Control": "private, no-store"})
