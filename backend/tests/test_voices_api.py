import numpy as np
import pytest

from automix.audio.io import Audio, encode
from automix.voice.consent import new_challenge, normalise, verify

SR = 44100
RNG = np.random.default_rng(3)
H = {"X-Client-Id": "singer-1"}


def take(seconds=12.0, f0=220.0, noise=0.0, fmt="wav"):
    t = np.arange(int(seconds * SR)) / SR
    f = f0 * 2 ** (0.3 * np.sin(2 * np.pi * 5 * t) / 12)
    phase = 2 * np.pi * np.cumsum(f) / SR
    x = 0.3 * sum((0.6 / k) * np.sin(k * phase) for k in range(1, 6))
    x = x + noise * RNG.standard_normal(x.size)
    pad = 1e-4 * RNG.standard_normal(SR // 2)
    return encode(Audio(np.concatenate([pad, x, pad]).astype(np.float32)[:, None], SR), fmt)


class ScriptedASR:
    name = "scripted"

    def __init__(self):
        self.text = ""
        self.calls = 0

    def transcribe(self, audio, filename):
        self.calls += 1
        return self.text


@pytest.fixture
def asr():
    return ScriptedASR()


@pytest.fixture
def vclient(make_client, asr):
    return make_client(transcriber=asr, voice_ready_reference_s=8.0)


def create(client, name="My voice", headers=H):
    res = client.post("/v1/voices", json={"name": name}, headers=headers)
    assert res.status_code == 201, res.text
    return res.json()


def consent(client, asr, voice, *, say=None, audio=None):
    asr.text = say if say is not None else voice["challenge"]["phrase"]
    return client.post(f"/v1/voices/{voice['voice_id']}/consent", headers=H,
                       files={"file": ("consent.wav", audio or take(6.0), "audio/wav")})


def add(client, voice_id, data, headers=H):
    return client.post(f"/v1/voices/{voice_id}/samples", headers=headers,
                       files={"file": ("take.wav", data, "audio/wav")})


# ── consent phrase logic ───────────────────────────────────────────────────
def test_challenge_has_random_codes():
    a, b = new_challenge(), new_challenge()
    assert len(a.codes) == 3 and all(c in normalise(a.phrase) for c in a.codes)
    assert a.codes != b.codes or a.phrase != b.phrase


def test_verify_tolerates_asr_noise_but_requires_codes():
    ch = new_challenge()
    sloppy = ch.phrase.replace("AutoMix AI", "auto mix A.I.").replace(",", "")
    assert verify(sloppy, ch.phrase, ch.codes).ok
    digit = ch.phrase.replace(ch.codes[-1], str(["two", "three", "four", "five", "six", "seven",
                                                  "eight", "nine"].index(ch.codes[-1]) + 2))
    assert verify(digit, ch.phrase, ch.codes).ok  # ASR wrote "7" for "seven"
    without_codes = ch.phrase.split("My code words")[0]
    check = verify(without_codes, ch.phrase, ch.codes)
    assert not check.ok and check.missing_codes == ch.codes


# ── enrolment flow ──────────────────────────────────────────────────────────
def test_full_enrolment_flow_reaches_ready(vclient, asr):
    voice = create(vclient)
    assert voice["status"] == "pending_consent" and voice["challenge"]["phrase"]

    res = consent(vclient, asr, voice)
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["check"]["verified"] is True
    assert body["voice"]["consent_verified"] is True and body["voice"]["challenge"] is None
    # the 6 s consent take alone is below the 8 s needed
    assert body["voice"]["status"] == "collecting"

    res = add(vclient, voice["voice_id"], take(12.0))
    assert res.status_code == 201, res.text
    ready = res.json()["voice"]
    assert res.json()["quality"]["verdict"] == "pass"
    assert ready["status"] == "ready" and ready["reference_seconds"] >= 8
    assert ready["stats"]["median_f0_hz"] == pytest.approx(220, rel=0.05)
    assert len(ready["samples"]) == 2

    ref = vclient.get(f"/v1/voices/{voice['voice_id']}/reference", headers=H)
    assert ref.status_code == 200 and ref.content[:4] == b"RIFF"


def test_wrong_phrase_is_rejected_and_counted(vclient, asr):
    voice = create(vclient)
    res = consent(vclient, asr, voice, say="hello this is somebody else talking")
    body = res.json()
    assert body["check"]["verified"] is False
    assert body["voice"]["status"] == "pending_consent"
    assert body["voice"]["challenge"]["attempts"] == 1


def test_attempts_are_limited(vclient, asr):
    voice = create(vclient)
    for _ in range(5):
        consent(vclient, asr, voice, say="nope")
    res = consent(vclient, asr, voice)
    assert res.status_code == 429 and res.json()["code"] == "CONSENT_LOCKED"
    renewed = vclient.post(f"/v1/voices/{voice['voice_id']}/challenge", headers=H).json()
    assert renewed["challenge"]["attempts"] == 0
    assert consent(vclient, asr, renewed).json()["check"]["verified"] is True


def test_samples_require_consent_first(vclient):
    voice = create(vclient)
    res = add(vclient, voice["voice_id"], take(12.0))
    assert res.status_code == 403 and res.json()["code"] == "CONSENT_REQUIRED"


def test_bad_take_is_rejected_with_quality_report(vclient, asr):
    voice = create(vclient)
    consent(vclient, asr, voice)
    res = add(vclient, voice["voice_id"], take(12.0, noise=0.4))
    assert res.status_code == 422
    body = res.json()
    assert body["code"] == "VOICE_QUALITY"
    assert body["quality"]["verdict"] == "fail" and body["quality"]["issues"]


def test_voices_are_private_to_their_creator(vclient, asr):
    voice = create(vclient)
    other = {"X-Client-Id": "someone-else"}
    assert vclient.get(f"/v1/voices/{voice['voice_id']}", headers=other).status_code == 404
    assert add(vclient, voice["voice_id"], take(12.0), headers=other).status_code == 404
    assert vclient.get("/v1/voices", headers=other).json() == []
    assert len(vclient.get("/v1/voices", headers=H).json()) == 1


def test_delete_erases_profile_and_audio(vclient, asr):
    voice = create(vclient)
    consent(vclient, asr, voice)
    add(vclient, voice["voice_id"], take(12.0))
    assert vclient.delete(f"/v1/voices/{voice['voice_id']}", headers=H).status_code == 204
    assert vclient.get(f"/v1/voices/{voice['voice_id']}", headers=H).status_code == 404
    assert vclient.get("/v1/files", headers=H, params={"kind": "voice"}).json() == []
    assert vclient.get("/v1/files", headers=H, params={"kind": "reference"}).json() == []


def test_consent_without_asr_is_503(make_client):
    client = make_client(transcriber=None)
    voice = create(client)
    res = client.post(f"/v1/voices/{voice['voice_id']}/consent", headers=H,
                      files={"file": ("c.wav", take(6.0), "audio/wav")})
    assert res.status_code == 503 and res.json()["code"] == "PROVIDER_NOT_CONFIGURED"


def test_code_words_tolerate_asr_spelling_slips_but_not_wrong_numbers():
    phrase = "My code words are falcon, willow, seven."
    assert verify("My code words are Falkon, Willow, 7.", phrase,
                  ["falcon", "willow", "seven"]).ok
    assert not verify("My code words are falcon, willow, 8.", phrase,
                      ["falcon", "willow", "seven"]).ok
    assert not verify("My code words are rocket, willow, seven.", phrase,
                      ["falcon", "willow", "seven"]).ok
