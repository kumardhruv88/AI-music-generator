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


# ── Gradio file helpers ──────────────────────────────────────────────────────────────────

def _gradio_files(log):
    import httpx

    def handler(request: httpx.Request):
        log.append(request)
        if request.url.path.endswith("/gradio_api/upload"):
            return httpx.Response(200, json=["/tmp/gradio/abc/song.mp3"])
        return httpx.Response(200, content=b"RIFFout", headers={"content-type": "audio/wav"})
    return httpx.MockTransport(handler)


def test_gradio_upload_returns_filedata():
    import httpx

    from automix.remote import gradio_upload
    log = []
    with httpx.Client(transport=_gradio_files(log)) as c:
        fd = gradio_upload(c, "space", "https://x.hf.space", b"ID3", "song.mp3")
    assert fd == {"path": "/tmp/gradio/abc/song.mp3", "orig_name": "song.mp3",
                  "meta": {"_type": "gradio.FileData"}}
    assert b'name="files"' in log[0].content


def test_gradio_file_resolves_paths_urls_and_lists():
    import httpx

    from automix.remote import gradio_file
    log = []
    with httpx.Client(transport=_gradio_files(log)) as c:
        assert gradio_file(c, "space", "https://x.hf.space", [{"path": "/tmp/o.wav"}]) == (
            b"RIFFout", "wav")
        gradio_file(c, "space", "https://x.hf.space", {"url": "https://cdn/x.wav", "path": "p"})
        gradio_file(c, "space", "https://x.hf.space", "/tmp/y.wav")
    assert [str(r.url) for r in log] == ["https://x.hf.space/gradio_api/file=/tmp/o.wav",
                                         "https://cdn/x.wav",
                                         "https://x.hf.space/gradio_api/file=/tmp/y.wav"]


def test_gradio_file_rejects_empty_output():
    import httpx
    import pytest

    from automix.errors import ProviderError
    from automix.remote import gradio_file
    with httpx.Client() as c, pytest.raises(ProviderError):
        gradio_file(c, "space", "https://x.hf.space", None)
