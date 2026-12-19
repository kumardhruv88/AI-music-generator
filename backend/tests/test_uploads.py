import shutil
import subprocess

import numpy as np
import pytest

from automix.audio import io as aio
from automix.storage import clean_filename

SR = 44100


def wav_bytes(seconds=2.0, freq=440.0, fmt="wav"):
    t = np.arange(int(seconds * SR)) / SR
    mono = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return aio.encode(aio.Audio(np.stack([mono, mono], axis=1), SR), fmt)


def upload(client, data, name="song.wav", client_id="user-1", path="/v1/files"):
    return client.post(path, files={"file": (name, data, "audio/wav")},
                       headers={"X-Client-Id": client_id})


def test_upload_returns_metadata_and_is_downloadable(client):
    res = upload(client, wav_bytes(2.0))
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["filename"] == "song.wav" and body["deduplicated"] is False
    assert body["duration"] == pytest.approx(2.0, abs=0.01)
    assert (body["sample_rate"], body["channels"]) == (SR, 2)
    assert client.get(f"/v1/files/{body['file_id']}").json()["duration"] == body["duration"]
    assert client.get(body["url"].replace("http://testserver", "")).status_code == 200


def test_same_bytes_from_same_client_are_deduplicated(client):
    data = wav_bytes(1.0)
    first = upload(client, data).json()
    again = upload(client, data, name="copy.wav").json()
    assert again["deduplicated"] is True and again["file_id"] == first["file_id"]
    # another client gets its own copy (libraries are per client)
    assert upload(client, data, client_id="user-2").json()["file_id"] != first["file_id"]


def test_library_is_listed_per_client(client):
    upload(client, wav_bytes(1.0, 220))
    upload(client, wav_bytes(1.0, 330))
    upload(client, wav_bytes(1.0, 440), client_id="someone-else")
    mine = client.get("/v1/files", headers={"X-Client-Id": "user-1"}).json()
    assert len(mine) == 2


def test_legacy_upload_route_keeps_old_shape(client):
    res = upload(client, wav_bytes(1.0), path="/upload")
    assert res.status_code == 200
    assert {"file_id", "filename", "duration", "message"} <= res.json().keys()


def test_rejects_files_that_are_not_audio(client):
    res = upload(client, b"%PDF-1.7 not audio at all", name="doc.mp3")
    assert res.status_code == 415
    assert res.json()["code"] == "UNSUPPORTED_MEDIA"


def test_rejects_too_large(make_client):
    client = make_client(max_upload_mb=1)
    res = upload(client, wav_bytes(8.0))  # ~2.8 MB
    assert res.status_code == 413 and res.json()["code"] == "TOO_LARGE"


def test_rejects_too_long(make_client):
    client = make_client(max_upload_duration_s=1.0)
    res = upload(client, wav_bytes(2.0))
    assert res.status_code == 422 and res.json()["code"] == "TOO_LONG"


def test_upload_rate_limit(make_client):
    client = make_client(rate_limit_upload_per_hour=1)
    assert upload(client, wav_bytes(1.0)).status_code == 201
    assert upload(client, wav_bytes(1.0, 220)).status_code == 429


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_m4a_is_transcoded_to_flac(client, tmp_path):
    src, dst = tmp_path / "in.wav", tmp_path / "out.m4a"
    src.write_bytes(wav_bytes(1.5))
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(src), "-c:a", "aac", str(dst)],
                   check=True)
    res = upload(client, dst.read_bytes(), name="voice memo.m4a")
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["filename"] == "voice memo.flac" and body["mime"] == "audio/flac"
    assert body["duration"] == pytest.approx(1.5, abs=0.1)


@pytest.mark.parametrize(("raw", "clean"), [
    ("../../etc/passwd.wav", "passwd.wav"),
    ("C:\\Users\\me\\Music\\track.mp3", "track.mp3"),
    ("bad\x00name\x1f.wav", "badname.wav"),
    ("", "audio"),
    ("x" * 300 + ".flac", "x" * 115 + ".flac"),
])
def test_clean_filename(raw, clean):
    assert clean_filename(raw) == clean


def test_read_section_decodes_only_the_requested_range():
    data = wav_bytes(5.0)
    section = aio.read_section(data, 1.0, 3.5)
    assert section.duration == pytest.approx(2.5, abs=1e-3)
    assert aio.read_section(data, 4.0).duration == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(Exception, match="outside"):
        aio.read_section(data, 10.0, 12.0)
