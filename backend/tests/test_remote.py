import httpx
import pytest

from automix.ai.providers import RetryableProviderError
from automix.errors import ProviderError
from automix.remote import data_uri, download_audio


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_reports_4xx_body_on_streamed_responses():
    # Regression: reading .text on an unread stream used to raise httpx.ResponseNotRead.
    with client(lambda r: httpx.Response(403, text="signature expired")) as c, \
            pytest.raises(ProviderError, match="403 signature expired"):
        download_audio(c, "fal", "https://cdn/x.wav")


def test_download_5xx_is_retryable():
    with client(lambda r: httpx.Response(502)) as c, pytest.raises(RetryableProviderError):
        download_audio(c, "fal", "https://cdn/x.wav")


def test_download_infers_extension_from_mime_then_path():
    with client(lambda r: httpx.Response(200, content=b"ID3", headers={
            "content-type": "audio/mpeg"})) as c:
        assert download_audio(c, "fal", "https://cdn/file")[1] == "mp3"
    with client(lambda r: httpx.Response(200, content=b"fLaC")) as c:
        assert download_audio(c, "fal", "https://cdn/a/b.flac?sig=1")[1] == "flac"


def test_data_uri():
    assert data_uri(b"\x00\x01", "wav") == "data:audio/wav;base64,AAE="
