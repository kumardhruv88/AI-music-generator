import os

os.environ.setdefault("AUTOMIX_ENV", "test")

import pytest
from fastapi.testclient import TestClient

from automix.ai.providers import Completion
from automix.container import build_services
from automix.main import create_app
from automix.music.providers import MockMusicProvider
from automix.settings import Settings

SONG = (
    "Title: Paper Planes\n\n[Verse 1]\nfolded notes\nin the rain\nwe let go\nof the plane\n\n"
    "[Chorus]\nfly away\nfly away\nover town\nall day\n"
)
CAPTION = "lo-fi hip hop, mellow piano, dusty drums, vinyl crackle, warm and nostalgic"


class CannedLLM:
    """Quality tier answers with lyrics, fast tier with a caption, so every pipeline works."""

    name, model, fast_model = "fake", "fake-quality", "fake-fast"

    def __init__(self):
        self.calls = []

    def complete(self, system, user, *, model, temperature, max_tokens):
        self.calls.append({"model": model, "user": user})
        text = CAPTION if model == self.fast_model else SONG
        return Completion(text=text, provider=self.name, model=model,
                          prompt_tokens=100, completion_tokens=50, latency_ms=5)


def make_settings(tmp_path, **overrides) -> Settings:
    return Settings(
        _env_file=None,  # never pick up a developer's real keys in tests
        env="test",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        storage_dir=str(tmp_path / "files"),
        public_base_url="http://testserver",
        music_providers="mock",
        **{"recognition_space_url": "", **overrides},  # never call the real recognition Space
    )


@pytest.fixture
def llm():
    return CannedLLM()


@pytest.fixture
def make_client(tmp_path, llm):
    clients = []

    def factory(*, llm_providers=None, music_providers=None, transcriber=None, recognizers=None,
                tagger=None, restyler=None, splitter=None, **overrides):
        settings = make_settings(tmp_path, **overrides)
        services = build_services(
            settings,
            llm_providers=[llm] if llm_providers is None else llm_providers,
            music_providers=[MockMusicProvider()] if music_providers is None else music_providers,
            transcriber=transcriber,
            recognizers=recognizers,
            **({"tagger": tagger} if tagger is not None else {}),
            **({"restyler": restyler} if restyler is not None else {}),
            **({"splitter": splitter} if splitter is not None else {}),
        )
        client = TestClient(create_app(services=services))
        client.__enter__()
        clients.append(client)
        return client

    yield factory
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client):
    return make_client()


class ScriptedASR:
    """Fake speech-to-text: returns whatever the test sets as .text."""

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
