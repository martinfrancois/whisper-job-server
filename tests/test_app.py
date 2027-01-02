import asyncio
import errno
import io
import json
import math
import os
import shutil
import struct
import sys
import threading
import time
import types
import wave
from contextlib import contextmanager
from pathlib import Path

import httpx2
import numpy as np
import pytest

from conftest import EXAMPLE_WAV, FAKE_PARAKEET_TRANSCRIPT, FAKE_TRANSCRIPT


def upload(client, filename="tone.wav", data=None, headers=None, mode="one", language="en", model=None):
    if data is None:
        data = EXAMPLE_WAV.read_bytes()
    return client.post(
        "/upload",
        files={"file": (filename, data, "application/octet-stream")},
        data={"mode": mode, "language": language, **({"model": model} if model else {})},
        headers=headers or {},
    )


class ManagerDict(dict):
    """Returns copies like the multiprocessing manager's dict the server uses."""

    def __getitem__(self, key):
        return dict(super().__getitem__(key))

    def get(self, key, default=None):
        return self[key] if key in self else default


def test_job_listing_on_empty_queue(client):
    response = client.get("/jobs")
    assert response.status_code == 200
    assert response.json() == {}


def test_upload_stores_file_under_generated_name(app, client):
    response = upload(client, filename="my recording.wav")
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    job = app.jobs[job_id]
    assert job["status"] == "pending"
    assert job["original_filename"] == "my recording.wav"
    stored = job["input_file"]
    assert os.path.dirname(stored) == os.path.join(app.JOB_BASE, job_id)
    assert os.path.basename(stored) != "my recording.wav"
    assert stored.endswith(".wav")
    assert os.path.getsize(stored) == EXAMPLE_WAV.stat().st_size
    assert app.job_queue.get_nowait()["job_id"] == job_id
    assert client.get("/jobs").json()[job_id]["mode"] == "one"


@pytest.mark.parametrize("filename", ["../../etc/passwd.wav", "..\\..\\evil.wav", "sub/dir.wav", "..", ""])
def test_traversal_filename_rejected(app, client, filename):
    response = upload(client, filename=filename)
    assert response.status_code in (400, 422), response.text
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []


@pytest.mark.parametrize("filename", ["notes.txt", "script.py", "archive.zip", "noextension"])
def test_extension_outside_allowlist_rejected(app, client, filename):
    response = upload(client, filename=filename)
    assert response.status_code == 400
    assert "not allowed" in response.json()["detail"]
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []


def test_oversize_upload_rejected(app, client, monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD_MB", 1)
    response = upload(client, data=b"\0" * (app.BYTES_PER_MB + 1))
    assert response.status_code == 413
    assert "1 MB" in response.json()["detail"]
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []
    assert app.job_queue.empty()


def test_upload_at_limit_accepted(app, client, monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD_MB", 1)
    response = upload(client, data=b"\0" * app.BYTES_PER_MB)
    assert response.status_code == 200, response.text


def test_empty_upload_rejected(app, client):
    response = upload(client, filename="empty.wav", data=b"")
    assert response.status_code == 400
    assert response.json()["detail"] == "Uploaded file is empty."
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []
    assert app.job_queue.empty()


def test_failed_write_leaves_no_job_folder(app, client, monkeypatch):
    class FullDisk:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def write(self, chunk):
            raise OSError(errno.ENOSPC, "No space left on device")

    # app.py looks up open() in its module globals before the builtins.
    monkeypatch.setattr(app, "open", lambda *args, **kwargs: FullDisk(), raising=False)
    with pytest.raises(OSError):
        upload(client)
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []
    assert app.job_queue.empty()


def test_job_metadata_is_replaced_from_a_closed_sibling_file(app, monkeypatch):
    job_dir = Path(app.JOB_BASE) / "job-atomic"
    job_dir.mkdir()
    destination = job_dir / "job_metadata.json"
    previous = {"status": "pending", "original_filename": "tone.wav"}
    destination.write_text(json.dumps(previous), encoding="utf-8")
    original_replace = os.replace
    replaces = []

    def replace(source, target):
        source, target = Path(source), Path(target)
        assert target == destination
        assert source.parent.resolve() == destination.parent.resolve()
        assert source != destination
        assert json.loads(target.read_text(encoding="utf-8")) == previous
        assert json.loads(source.read_text(encoding="utf-8")) == {"status": "done"}
        replaces.append(source)
        return original_replace(source, target)

    monkeypatch.setattr(app.os, "replace", replace)
    app.save_job_metadata("job-atomic", {"status": "done", "progress": 100, "eta": 0})
    assert len(replaces) == 1
    assert json.loads(destination.read_text(encoding="utf-8")) == {"status": "done"}
    assert list(job_dir.iterdir()) == [destination]


@pytest.mark.parametrize("must_succeed", [True, False])
@pytest.mark.parametrize("stage", ["partial-write", "replace"])
def test_failed_metadata_atomic_save_preserves_previous_bytes(app, monkeypatch, must_succeed, stage):
    job_dir = Path(app.JOB_BASE) / "job-atomic"
    job_dir.mkdir()
    destination = job_dir / "job_metadata.json"
    previous = b'{"status": "processing", "original_filename": "tone.wav"}'
    destination.write_bytes(previous)

    def fail(*args):
        raise OSError(errno.ENOSPC, "simulated disk failure")

    if stage == "partial-write":
        def partial_dump(value, file):
            file.write('{"status":')
            fail()
        monkeypatch.setattr(app.json, "dump", partial_dump)
    else:
        monkeypatch.setattr(app.os, "replace", fail)

    if must_succeed:
        with pytest.raises(OSError, match="simulated disk failure"):
            app.save_job_metadata("job-atomic", {"status": "done"}, must_succeed=True)
    else:
        app.save_job_metadata("job-atomic", {"status": "done"})
    assert destination.read_bytes() == previous
    assert list(job_dir.iterdir()) == [destination]


def test_concurrent_job_metadata_writes_use_separate_temporary_files(app, monkeypatch):
    job_dir = Path(app.JOB_BASE) / "job-atomic"
    job_dir.mkdir()
    destination = job_dir / "job_metadata.json"
    original_replace = os.replace
    barrier = threading.Barrier(2)
    sources = []
    failures = []

    def replace(source, target):
        sources.append(Path(source))
        barrier.wait(timeout=5)
        return original_replace(source, target)

    def save(status):
        try:
            app.save_job_metadata("job-atomic", {"status": status}, must_succeed=True)
        except Exception as exc:
            failures.append(exc)

    monkeypatch.setattr(app.os, "replace", replace)
    threads = [threading.Thread(target=save, args=(status,)) for status in ("pending", "done")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert failures == []
    assert len(set(sources)) == 2
    assert json.loads(destination.read_text(encoding="utf-8"))["status"] in ("pending", "done")
    assert list(job_dir.iterdir()) == [destination]


@pytest.mark.parametrize("has_upload", [True, False])
def test_abandoned_metadata_temp_is_not_recovered_as_audio(app, monkeypatch, has_upload):
    job_dir = Path(app.JOB_BASE) / "job-atomic"
    job_dir.mkdir()
    orphan = job_dir / ".job_metadata.json.abandoned.tmp"
    orphan.write_bytes(b'{"status":')
    audio = job_dir / "upload.wav"
    if has_upload:
        audio.write_bytes(b"synthetic audio")
    original_listdir = os.listdir

    def listdir(path):
        if Path(path) == job_dir:
            return [orphan.name] + ([audio.name] if has_upload else [])
        return original_listdir(path)

    monkeypatch.setattr(app.os, "listdir", listdir)
    recovered = app.load_jobs_from_disk()["job-atomic"]
    assert recovered["input_file"] == (str(audio) if has_upload else "")
    assert orphan.exists()  # Do not delete an unknown or still-in-use file at startup.


def test_failed_runtime_history_atomic_save_cleans_up_temporary_file(app, monkeypatch, tmp_path):
    destination = tmp_path / "runtime_history.json"
    previous = b'{"one::en": {"avg_ratio": 1.0, "count": 1}}'
    destination.write_bytes(previous)
    monkeypatch.setattr(app, "RUNTIME_HISTORY_FILE", str(destination))
    monkeypatch.setattr(app, "runtime_history", {"one::en": {"avg_ratio": 2.0, "count": 2}})

    def partial_dump(value, file):
        file.write('{"one::en":')
        raise OSError(errno.ENOSPC, "simulated disk failure")

    monkeypatch.setattr(app.json, "dump", partial_dump)
    app.save_runtime_history()
    assert destination.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [destination]


def test_failed_metadata_write_fails_the_upload(app, client, monkeypatch):
    real_replace = os.replace

    def failing_replace(source, target):
        if os.path.basename(str(target)) == "job_metadata.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_replace(source, target)

    monkeypatch.setattr(app.os, "replace", failing_replace)
    with pytest.raises(OSError) as excinfo:
        upload(client)
    assert excinfo.value.errno == errno.ENOSPC
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []
    assert app.job_queue.empty()

    # The same failure over HTTP is a 500, not a 200 with a job id.
    from fastapi.testclient import TestClient

    response = upload(TestClient(app.app, raise_server_exceptions=False))
    assert response.status_code == 500
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []
    assert app.job_queue.empty()


def test_failed_metadata_write_keeps_a_running_job_alive(app, monkeypatch):
    # Later writes stay best-effort: a job that is already running must not
    # die because one metadata update could not be saved.
    job_dir = Path(app.JOB_BASE) / "some-job"
    job_dir.mkdir()

    def failing_replace(source, target):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(app.os, "replace", failing_replace)
    app.save_job_metadata("some-job", {"status": "processing"})
    assert list(job_dir.iterdir()) == []


@pytest.mark.parametrize("stage", ["write", "probe", "metadata"])
@pytest.mark.parametrize("cancellations", [0, 1, 2])
def test_upload_keeps_jobs_responsive(app, monkeypatch, stage, cancellations):
    started = threading.Event()
    release = threading.Event()

    def block():
        started.set()
        assert release.wait(timeout=5), "upload blocked the event loop"

    if stage == "write":
        @contextmanager
        def slow_open(path, mode, **kwargs):
            with open(path, mode, **kwargs) as f:
                def slow_write(chunk):
                    block()
                    return f.write(chunk)

                yield types.SimpleNamespace(write=slow_write) if mode == "wb" else f

        monkeypatch.setattr(app, "open", slow_open, raising=False)
    else:
        name = "get_audio_duration" if stage == "probe" else "save_job_metadata"
        original = getattr(app, name)

        def slow_call(*args, **kwargs):
            block()
            return original(*args, **kwargs)

        monkeypatch.setattr(app, name, slow_call)

    async def run():
        # Both requests must share one loop. Separate TestClient calls can mask a stall.
        transport = httpx2.ASGITransport(app=app.app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            files = {"file": ("tone.wav", EXAMPLE_WAV.read_bytes())}
            task = asyncio.create_task(client.post("/upload", files=files, data={"mode": "one"}))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                response = await asyncio.wait_for(client.get("/jobs"), timeout=5)
                assert response.status_code == 200
                assert response.json() == {}
                assert not task.done()
                for _ in range(cancellations):
                    task.cancel()
                    # Let the upload start waiting for its worker before it is cancelled again.
                    await asyncio.sleep(0.05)
            finally:
                release.set()
            if cancellations:
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                result = await task
                assert result.status_code == 200
                assert app.job_queue.get_nowait()["job_id"] == result.json()["job_id"]

    # Returns only after the worker threads have finished.
    asyncio.run(run())
    if cancellations:
        assert app.jobs == {}
        assert os.listdir(app.JOB_BASE) == []
        assert app.job_queue.empty()


def test_removing_a_refused_upload_keeps_jobs_responsive(app, monkeypatch):
    monkeypatch.setattr(app, "MAX_UPLOAD_MB", 0)
    started = threading.Event()
    release = threading.Event()
    rmtree = shutil.rmtree

    def slow_rmtree(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5), "cleanup blocked the event loop"
        rmtree(*args, **kwargs)

    monkeypatch.setattr(app.shutil, "rmtree", slow_rmtree)

    async def run():
        transport = httpx2.ASGITransport(app=app.app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            files = {"file": ("tone.wav", EXAMPLE_WAV.read_bytes())}
            task = asyncio.create_task(client.post("/upload", files=files, data={"mode": "one"}))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                assert (await client.get("/jobs")).status_code == 200
                assert not task.done()
            finally:
                release.set()
            assert (await task).status_code == 413

    asyncio.run(run())
    assert os.listdir(app.JOB_BASE) == []


def test_token_required_when_configured(app, client, monkeypatch):
    monkeypatch.setattr(app, "API_TOKEN", "s3cret")
    assert upload(client).status_code == 401
    assert upload(client, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/restart/unknown").status_code == 401
    assert client.get("/remove/unknown").status_code == 401
    assert client.get("/jobs").status_code == 200
    ok = upload(client, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200, ok.text
    # Auth runs before the job lookup, so an unknown job answers 404 once the token is right.
    assert client.get("/restart/unknown", headers={"Authorization": "Bearer s3cret"}).status_code == 404


def test_token_not_required_when_unset(app, client):
    assert app.API_TOKEN is None
    assert upload(client).status_code == 200
    assert client.get("/restart/unknown").status_code == 404
    assert client.get("/remove/unknown").status_code == 404


def test_cors_headers_absent_by_default(client):
    response = client.get("/jobs", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize(
    ("language", "model", "expected"),
    [
        ("en", None, "parakeet"),
        ("EN", "Parakeet", "parakeet"),
        ("en", "whisper", "whisper"),
        ("de", None, "whisper"),
        ("de", "whisper", "whisper"),
    ],
)
def test_upload_selects_model(client, app, language, model, expected):
    response = upload(client, language=language, model=model)
    assert response.status_code == 200, response.text
    assert app.jobs[response.json()["job_id"]]["model"] == expected


@pytest.mark.parametrize(
    ("language", "model", "expected_language", "expected_model"),
    [
        (" en ", None, "en", "parakeet"),
        ("   ", None, "en", "parakeet"),
        ("en", " whisper ", "en", "whisper"),
        ("en", "   ", "en", "parakeet"),
        (" de ", " whisper ", "de", "whisper"),
        ("de", "   ", "de", "whisper"),
    ],
)
def test_upload_strips_language_and_model_whitespace(
    client, app, language, model, expected_language, expected_model
):
    response = upload(client, language=language, model=model)
    assert response.status_code == 200, response.text
    job = app.jobs[response.json()["job_id"]]
    assert job["language"] == expected_language
    assert job["model"] == expected_model


@pytest.mark.parametrize(("language", "model"), [("de", "parakeet"), ("en", "unknown")])
def test_upload_rejects_unusable_model(client, app, language, model):
    assert upload(client, language=language, model=model).status_code == 400
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []


@pytest.mark.parametrize(
    ("raw_mode", "expected"),
    [
        ("one", "one"),
        ("stereo", "stereo"),
        ("diarization", "diarization"),
        (" ONE ", "one"),
        ("Stereo", "stereo"),
        ("\tDiArIzAtIoN\n", "diarization"),
    ],
)
def test_upload_accepts_and_normalizes_valid_mode(client, app, raw_mode, expected):
    response = upload(client, mode=raw_mode)
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    assert app.jobs[job_id]["mode"] == expected
    assert app.job_queue.get_nowait()["mode"] == expected


def test_api_docs_show_the_upload_mode_as_required(client):
    for _ in range(2):
        body = client.get("/openapi.json").json()["components"]["schemas"]["Body_upload_file_upload_post"]
        assert body["required"] == ["file", "mode"]
        assert body["properties"]["mode"]["enum"] == ["one", "stereo", "diarization"]
        assert "default" not in body["properties"]["mode"]


@pytest.mark.parametrize("invalid_mode", ["invalid", "", "   ", "two"])
def test_upload_rejects_invalid_mode(client, app, invalid_mode):
    response = upload(client, mode=invalid_mode)
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    for accepted_mode in app.MODES:
        assert accepted_mode in detail
    assert app.jobs == {}
    assert os.listdir(app.JOB_BASE) == []
    assert app.job_queue.empty()


@pytest.mark.parametrize("transcripts", [(), ("output_without_timestamps.txt", "output_with_timestamps.txt")])
def test_load_jobs_from_disk_preserves_failed_error_and_marks_interrupted_jobs(app, transcripts):
    failed_dir = os.path.join(app.JOB_BASE, "failed-job")
    interrupted_dir = os.path.join(app.JOB_BASE, "interrupted-job")
    os.makedirs(failed_dir)
    os.makedirs(interrupted_dir)
    for name in transcripts:
        open(os.path.join(failed_dir, name), "w").close()
    with open(os.path.join(failed_dir, "job_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"status": "failed", "error": "FFmpeg command failed: invalid data", "mode": "one"}, f)
    with open(os.path.join(interrupted_dir, "job_metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"status": "processing", "mode": "one"}, f)

    loaded = app.load_jobs_from_disk()

    assert loaded["failed-job"]["status"] == "failed"
    assert loaded["failed-job"]["error"] == "FFmpeg command failed: invalid data"
    assert loaded["interrupted-job"]["status"] == "failed"
    assert loaded["interrupted-job"]["error"] == "Job did not complete before server restart."


def test_job_saved_without_model_stays_on_whisper(client, app):
    job_id = upload(client).json()["job_id"]
    metadata = os.path.join(app.JOB_BASE, job_id, "job_metadata.json")
    with open(metadata, encoding="utf-8") as f:
        saved = json.load(f)
    assert saved.pop("model") == "parakeet"
    with open(metadata, "w", encoding="utf-8") as f:
        json.dump(saved, f)
    assert app.load_jobs_from_disk()[job_id]["model"] == "whisper"


def test_whisper_estimate_uses_faster_than_realtime_history(app, monkeypatch):
    monkeypatch.setattr(app, "runtime_history", {"one::en": {"avg_ratio": 0.2, "count": 5}})
    assert app.estimate_runtime_seconds(100, "one", "en", "whisper") == 20


def test_whisper_estimate_defaults_without_history(app, monkeypatch):
    monkeypatch.setattr(app, "runtime_history", {})
    assert app.estimate_runtime_seconds(100, app.MODE_STEREO, "en", "whisper") == 120


def test_runtime_history_is_kept_per_model(app, monkeypatch):
    monkeypatch.setattr(app, "runtime_history", {"one::en": {"avg_ratio": 2.0, "count": 1}})
    monkeypatch.setattr(app, "save_runtime_history", lambda: None)
    app.record_runtime_sample("one", "en", "parakeet", 100, app.PARAKEET_STARTUP_SECONDS + 5)
    app.record_runtime_sample("one", "en", "parakeet", 1, 600)  # too short to say anything about speed
    assert app.estimate_runtime_seconds(100, "one", "en", "whisper") == 200
    assert app.estimate_runtime_seconds(1000, "one", "en", "parakeet") == app.PARAKEET_STARTUP_SECONDS + 50


def test_long_audio_is_cut_at_pauses_and_timestamps_continue(app, tmp_path):
    rate = 16000
    # 250 s of noise with a pause at 100-101 s and another at 200-201 s.
    samples = np.random.default_rng(0).integers(-8000, 8000, 250 * rate, dtype=np.int16)
    samples[100 * rate:101 * rate] = 0
    samples[200 * rate:201 * rate] = 0
    path = str(tmp_path / "long.wav")
    with wave.open(path, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(samples.tobytes())

    chunks = []

    class RecordingModel:
        def transcribe(self, audio, **kwargs):
            chunks.append(audio[0])
            word = {"word": f"chunk{len(chunks)}", "start": 1.0, "end": 2.0}
            return [types.SimpleNamespace(timestamp={"word": [word]})]

    result = app.ParakeetModel(RecordingModel()).transcribe(path)

    np.testing.assert_array_equal(np.concatenate(chunks) * 32768, samples)
    first, second, third = result["segments"]
    assert result["text"] == "chunk1 chunk2 chunk3"
    assert first["start"] == 1.0
    assert 101.0 < second["start"] < 102.0
    assert 201.0 < third["start"] < 202.0


def test_parakeet_lines_end_at_sentences_and_stay_short_in_run_on_speech(app):
    def spoken(text):
        return [{"word": word, "start": float(i), "end": i + 1.0} for i, word in enumerate(text.split())]

    def lines(text):
        return [segment["text"] for segment in app.parakeet_segments(spoken(text))]

    assert lines("") == []
    assert lines("Hello, there. How are you? Fine") == ["Hello, there.", "How are you?", "Fine"]
    pause = spoken("Well, okay.")
    pause[1].update(start=32.0, end=32.5)
    assert [(s["start"], s["end"]) for s in app.parakeet_segments(pause)] == [(0.0, 1.0), (32.0, 32.5)]
    run_on = lines("a, " * 25)
    assert [len(line.split()) for line in run_on] == [10, 10, 5]
    unpunctuated = lines("a " * 45)
    assert [len(line.split()) for line in unpunctuated] == [20, 20, 5]


@pytest.mark.parametrize(
    ("cuda", "mps", "device"),
    [(True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_parakeet_loads_on_the_fastest_available_device(fake_ml_stack, monkeypatch, cuda, mps, device):
    app = fake_ml_stack
    app.load_ml_runtime()
    monkeypatch.setattr(app.torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(app.torch.backends.mps, "is_available", lambda: mps)
    loaded_on = []

    class RecordingNemoModel:
        @staticmethod
        def from_pretrained(name, map_location):
            loaded_on.append(map_location)
            return types.SimpleNamespace(eval=lambda: None)

    monkeypatch.setattr(sys.modules["nemo.collections.asr.models"], "ASRModel", RecordingNemoModel)

    app.load_transcription_model("parakeet")

    assert loaded_on == [device]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_worker_uses_parakeet_by_default(fake_ml_stack, client):
    app = fake_ml_stack
    job_id = upload(client).json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    assert app.jobs[job_id]["status"] == "done", app.jobs[job_id].get("error")
    assert client.get(f"/download/{job_id}/without").text == FAKE_PARAKEET_TRANSCRIPT
    assert client.get(f"/download/{job_id}/with").text == f"[0.00s - 1.00s] {FAKE_PARAKEET_TRANSCRIPT}"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_worker_transcribes_example_wav_with_fake_model(fake_ml_stack, client):
    app = fake_ml_stack
    job_id = upload(client, filename="tone.wav", model="whisper").json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    job = app.jobs[job_id]
    assert job["status"] == "done", job.get("error")
    assert app.torch is not None and app.whisper is not None
    job_dir = os.path.join(app.JOB_BASE, job_id)
    # The upload and derived audio are deleted; transcripts and metadata stay.
    assert sorted(os.listdir(job_dir)) == [
        "job_metadata.json",
        "output_with_timestamps.txt",
        "output_without_timestamps.txt",
    ]
    assert job["input_file"] == queued["file_location"]
    with open(job["result_files"]["without"], encoding="utf-8") as f:
        assert f.read() == FAKE_TRANSCRIPT
    with open(job["result_files"]["with"], encoding="utf-8") as f:
        assert f.read() == f"[0.00s - 1.00s] {FAKE_TRANSCRIPT}"

    download = client.get(f"/download/{job_id}/without")
    assert download.status_code == 200
    assert download.text == FAKE_TRANSCRIPT
    assert 'filename="tone_transcription.txt"' in download.headers["content-disposition"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_stereo_worker_preserves_both_channel_signals(fake_ml_stack, client, monkeypatch):
    app = fake_ml_stack
    channels = [
        [int(12000 * math.sin(2 * math.pi * frequency * i / 16000)) for i in range(16000)]
        for frequency in (440, 880)
    ]
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"".join(struct.pack("<hh", left, right) for left, right in zip(*channels)))

    transcribed = []
    loaded_models = []

    class ChannelCheckingModel:
        def transcribe(self, audio_path, language="en", fp16=False):
            assert self is loaded_models[0]
            assert language == "en"
            assert fp16 is False
            channel = len(transcribed)
            with wave.open(audio_path, "rb") as wav:
                assert wav.getnchannels() == 1
                assert wav.getframerate() == 16000
                assert wav.getsampwidth() == 2
                samples = struct.unpack("<16000h", wav.readframes(wav.getnframes()))
            assert list(samples) == channels[channel]
            transcribed.append(channel)
            return {"segments": [{"start": 0.0, "end": 1.0, "text": f"channel {channel}"}]}

    def load_model(name):
        assert name == "large-v2"
        model = ChannelCheckingModel()
        loaded_models.append(model)
        return model

    monkeypatch.setattr(sys.modules["whisper"], "load_model", load_model)
    response = upload(client, filename="stereo.wav", data=audio.getvalue(), mode="stereo", model="whisper")
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    job = app.jobs[job_id]
    assert len(loaded_models) == 1
    assert job["status"] == "done", job.get("error")
    assert transcribed == [0, 1]
    assert sorted(os.listdir(os.path.join(app.JOB_BASE, job_id))) == [
        "job_metadata.json",
        "output_with_timestamps.txt",
        "output_without_timestamps.txt",
    ]
    download = client.get(f"/download/{job_id}/without")
    assert download.status_code == 200
    assert download.text == "Speaker 1: channel 0\nSpeaker 2: channel 1"


def test_delete_job_audio_files_removes_segments_and_keeps_transcripts(app, tmp_path):
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    for name in (
        "upload.mp4",
        "input.wav",
        "left_speaker.wav",
        "right_speaker.wav",
        "segment_0.wav",
        "segment_10.wav",
        "output_without_timestamps.txt",
        "output_with_timestamps.txt",
        "job_metadata.json",
    ):
        (job_dir / name).write_bytes(b"x")
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"x")

    app.delete_job_audio_files(str(job_dir), str(job_dir / "upload.mp4"))
    # A path outside the job folder is never deleted.
    app.delete_job_audio_files(str(job_dir), str(outside))

    assert sorted(os.listdir(job_dir)) == [
        "job_metadata.json",
        "output_with_timestamps.txt",
        "output_without_timestamps.txt",
    ]
    assert outside.exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_failed_job_keeps_upload_for_restart(fake_ml_stack, client, monkeypatch):
    app = fake_ml_stack

    monkeypatch.setattr(app, "jobs", ManagerDict())

    def fail_to_load(name):
        raise RuntimeError("model unavailable")

    job_id = upload(client).json()["job_id"]
    queued = app.job_queue.get_nowait()
    with monkeypatch.context() as patch:
        patch.setattr(app, "load_transcription_model", fail_to_load)
        app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    assert app.jobs[job_id]["status"] == "failed"
    assert os.path.exists(queued["file_location"])

    assert client.get(f"/restart/{job_id}").status_code == 200
    assert client.get(f"/restart/{job_id}").status_code == 400
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())
    assert app.jobs[job_id]["status"] == "done", app.jobs[job_id].get("error")
    assert not os.path.exists(queued["file_location"])

    # A second run of the same job, for example after two restarts at the same moment.
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())
    assert app.jobs[job_id]["status"] == "done"
    assert client.get(f"/download/{job_id}/without").status_code == 200


def _failed_restart_job(app, job_id, input_file, mode="one", audio_duration=1.0):
    app.jobs[job_id] = {
        "status": "failed",
        "input_file": input_file,
        "mode": mode,
        "language": "en",
        "model": "whisper",
        "progress": 0,
        "error": "previous failure",
        "audio_duration": audio_duration,
        "estimated_time": 1.0,
    }


def test_restart_rejects_missing_upload_without_queueing(app, client):
    job_id = "missing-upload"
    input_file = os.path.join(app.JOB_BASE, job_id, "gone.wav")
    os.makedirs(os.path.dirname(input_file), exist_ok=True)
    _failed_restart_job(app, job_id, input_file)

    response = client.get(f"/restart/{job_id}")

    assert response.status_code == 400
    assert "missing" in response.json()["detail"].lower()
    assert app.jobs[job_id]["status"] == "failed"
    assert app.jobs[job_id]["error"] == "previous failure"
    assert app.job_queue.empty()


def test_restart_rejects_unknown_mode_without_queueing(app, client):
    job_id = "unknown-mode"
    input_file = os.path.join(app.JOB_BASE, job_id, "clip.wav")
    os.makedirs(os.path.dirname(input_file), exist_ok=True)
    with open(input_file, "wb") as handle:
        handle.write(EXAMPLE_WAV.read_bytes())
    _failed_restart_job(app, job_id, input_file, mode="unknown")

    response = client.get(f"/restart/{job_id}")

    assert response.status_code == 400
    assert "mode" in response.json()["detail"].lower()
    assert app.jobs[job_id]["status"] == "failed"
    assert app.jobs[job_id]["error"] == "previous failure"
    assert app.job_queue.empty()


@pytest.mark.skipif(shutil.which("ffprobe") is None, reason="ffprobe not installed")
def test_restart_saves_reprobed_audio_duration(app, client, monkeypatch):
    monkeypatch.setattr(app, "jobs", ManagerDict())
    job_id = "reprobe-duration"
    input_file = os.path.join(app.JOB_BASE, job_id, "clip.wav")
    os.makedirs(os.path.dirname(input_file), exist_ok=True)
    with open(input_file, "wb") as handle:
        handle.write(EXAMPLE_WAV.read_bytes())
    probed = app.get_audio_duration(input_file)
    assert probed > 0
    _failed_restart_job(app, job_id, input_file, audio_duration=0.0)

    response = client.get(f"/restart/{job_id}")

    assert response.status_code == 200, response.text
    assert app.jobs[job_id]["status"] == "pending"
    assert app.jobs[job_id]["audio_duration"] == probed
    assert app.jobs[job_id]["queued_at"] > app.jobs[job_id].get("created_at", 0)
    with open(os.path.join(app.JOB_BASE, job_id, "job_metadata.json"), encoding="utf-8") as handle:
        assert json.load(handle)["audio_duration"] == probed
    assert app.job_queue.get_nowait()["job_id"] == job_id


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_undeletable_audio_does_not_fail_finished_job(fake_ml_stack, client, monkeypatch):
    app = fake_ml_stack
    real_remove = os.remove

    def refuse_input_wav(path):
        if os.path.basename(path) == "input.wav":
            raise PermissionError("file in use")
        return real_remove(path)

    monkeypatch.setattr(os, "remove", refuse_input_wav)
    job_id = upload(client, model="whisper").json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    assert app.jobs[job_id]["status"] == "done", app.jobs[job_id].get("error")
    job_dir = os.path.join(app.JOB_BASE, job_id)
    assert os.path.exists(os.path.join(job_dir, "input.wav"))
    assert not os.path.exists(queued["file_location"])
    assert client.get(f"/download/{job_id}/without").text == FAKE_TRANSCRIPT


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_speaker_detection_keeps_only_transcripts_that_survive_a_server_restart(fake_ml_stack, client, monkeypatch):
    app = fake_ml_stack
    turns = [(0.0, 0.4, "SPEAKER_01"), (0.4, 1.0, "SPEAKER_00")]
    annotation = types.SimpleNamespace(
        itertracks=lambda yield_label: [
            (types.SimpleNamespace(start=start, end=end), None, speaker) for start, end, speaker in turns
        ]
    )
    monkeypatch.setattr(app, "load_diarization_pipeline", lambda: (lambda path: annotation, "fake-pyannote"))
    monkeypatch.setattr(app, "get_embedding_classifier", lambda: None)

    job_id = upload(client, mode="diarization", model="whisper").json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    assert app.jobs[job_id]["status"] == "done", app.jobs[job_id].get("error")
    assert sorted(os.listdir(os.path.join(app.JOB_BASE, job_id))) == [
        "job_metadata.json",
        "output_with_timestamps.txt",
        "output_without_timestamps.txt",
    ]

    monkeypatch.setattr(app, "jobs", app.load_jobs_from_disk())
    download = client.get(f"/download/{job_id}/without")
    assert download.status_code == 200
    assert download.text.count(FAKE_TRANSCRIPT.strip()) == len(turns)
    assert "tone_transcription.txt" in download.headers["content-disposition"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_diarization_ignores_micro_segments_and_silent_turns(fake_ml_stack, client, monkeypatch):
    app = fake_ml_stack
    turns = [(0.0, 0.02, "SPEAKER_00"), (0.02, 0.50, "SPEAKER_01"), (0.50, 1.0, "SPEAKER_00")]
    annotation = types.SimpleNamespace(
        itertracks=lambda yield_label: [
            (types.SimpleNamespace(start=start, end=end), None, speaker) for start, end, speaker in turns
        ]
    )
    monkeypatch.setattr(app, "load_diarization_pipeline", lambda: (lambda path: annotation, "fake-pyannote"))
    monkeypatch.setattr(app, "get_embedding_classifier", lambda: None)

    from conftest import FakeWhisperModel

    calls = {"count": 0}

    def transcribe(self, audio_path, language="en", fp16=False):
        calls["count"] += 1
        if calls["count"] == 1:
            return {"segments": [], "text": "   "}
        return {
            "segments": [
                {"start": 0.0, "end": 0.1, "text": " "},
                {"start": 0.1, "end": 0.4, "text": FAKE_TRANSCRIPT},
            ]
        }

    monkeypatch.setattr(FakeWhisperModel, "transcribe", transcribe)

    finalized = []
    real_finalize = app.finalize_diarization_segments

    def record_finalize(global_segments, segment_infos):
        finalized.append(([dict(seg) for seg in global_segments], [dict(info) for info in segment_infos]))
        return real_finalize(global_segments, segment_infos)

    monkeypatch.setattr(app, "finalize_diarization_segments", record_finalize)

    job_id = upload(client, mode="diarization", model="whisper").json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    job = app.jobs[job_id]
    assert job["status"] == "done", job.get("error")
    assert job["segments_total"] == 2
    assert job["segments_completed"] == 2
    assert calls["count"] == 2
    assert len(finalized) == 1
    global_segments, segment_infos = finalized[0]
    assert [seg["text"] for seg in global_segments] == [FAKE_TRANSCRIPT]
    assert [info["speaker_key"] for info in segment_infos] == ["SPEAKER_00"]
    assert global_segments[0]["segment_index"] == segment_infos[0]["index"] == 0


@pytest.mark.parametrize("raw", [None, "", "   "])
def test_env_str_falls_back_when_unset_or_blank(app, monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv("WHISPER_JOB_SERVER_HOST", raising=False)
    else:
        monkeypatch.setenv("WHISPER_JOB_SERVER_HOST", raw)
    assert app._env_str("WHISPER_JOB_SERVER_HOST", "127.0.0.1") == "127.0.0.1"


def test_env_str_strips_surrounding_whitespace(app, monkeypatch):
    monkeypatch.setenv("WHISPER_JOB_SERVER_HOST", " 0.0.0.0 ")
    assert app._env_str("WHISPER_JOB_SERVER_HOST", "127.0.0.1") == "0.0.0.0"


@pytest.mark.parametrize("raw", [None, "", "  \t "])
def test_env_int_falls_back_when_unset_or_blank(app, monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv("WHISPER_JOB_SERVER_PORT", raising=False)
    else:
        monkeypatch.setenv("WHISPER_JOB_SERVER_PORT", raw)
    assert app._env_int("WHISPER_JOB_SERVER_PORT", 8000, minimum=1, maximum=65535) == 8000


def test_env_int_parses_valid_value(app, monkeypatch):
    monkeypatch.setenv("WHISPER_JOB_SERVER_PORT", " 9000 ")
    assert app._env_int("WHISPER_JOB_SERVER_PORT", 8000, minimum=1, maximum=65535) == 9000
    monkeypatch.setenv("WHISPER_JOB_SERVER_MAX_UPLOAD_MB", "512")
    assert app._env_int("WHISPER_JOB_SERVER_MAX_UPLOAD_MB", 2048, minimum=1) == 512


@pytest.mark.parametrize(
    ("name", "raw", "kwargs"),
    [
        ("WHISPER_JOB_SERVER_PORT", "abc", {"minimum": 1, "maximum": 65535}),
        ("WHISPER_JOB_SERVER_PORT", "80.5", {"minimum": 1, "maximum": 65535}),
        ("WHISPER_JOB_SERVER_PORT", "0", {"minimum": 1, "maximum": 65535}),
        ("WHISPER_JOB_SERVER_PORT", "99999", {"minimum": 1, "maximum": 65535}),
        ("WHISPER_JOB_SERVER_MAX_UPLOAD_MB", "lots", {"minimum": 1}),
        ("WHISPER_JOB_SERVER_MAX_UPLOAD_MB", "0", {"minimum": 1}),
        ("WHISPER_JOB_SERVER_MAX_UPLOAD_MB", "-1", {"minimum": 1}),
    ],
)
def test_env_int_rejects_invalid_values_naming_the_variable(app, monkeypatch, name, raw, kwargs):
    monkeypatch.setenv(name, raw)
    with pytest.raises(ValueError, match=name):
        app._env_int(name, 8000, **kwargs)


def test_download_rejects_unknown_incomplete_and_invalid_requests(app, client):
    assert client.get("/download/missing/without").status_code == 404

    pending_id = upload(client).json()["job_id"]
    pending = client.get(f"/download/{pending_id}/without")
    assert pending.status_code == 400
    assert "not completed" in pending.json()["detail"].lower()

    failed_id = "failed-job"
    app.jobs[failed_id] = {"status": "failed", "input_file": "clip.wav"}
    failed = client.get(f"/download/{failed_id}/without")
    assert failed.status_code == 400
    assert "not completed" in failed.json()["detail"].lower()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_download_reports_invalid_type_missing_file_and_timestamp_filename(fake_ml_stack, client):
    app = fake_ml_stack
    job_id = upload(client, model="whisper").json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())
    assert app.jobs[job_id]["status"] == "done", app.jobs[job_id].get("error")

    invalid = client.get(f"/download/{job_id}/other")
    assert invalid.status_code == 400
    assert "invalid file type" in invalid.json()["detail"].lower()

    timestamps = client.get(f"/download/{job_id}/with")
    assert timestamps.status_code == 200
    assert 'filename="tone_transcription_timestamps.txt"' in timestamps.headers["content-disposition"]

    os.remove(app.jobs[job_id]["result_files"]["without"])
    missing = client.get(f"/download/{job_id}/without")
    assert missing.status_code == 404
    assert "not found" in missing.json()["detail"].lower()


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("2026.12.30_" + "a" * 95 + ".wav", "2026.12.30_" + "a" * 85 + ".wav"),
        ("a" * 95 + ". . ." + "b" * 10 + ".wav", "a" * 95 + ".wav"),
        ("a" * 95 + "   " + "b" * 10 + ".wav", "a" * 95 + ".wav"),
        ("a" * 120, "a" * 100),
        ("a." + "b" * 105, "a." + "b" * 105),
        ("2026.12.30_clip.wav", "2026.12.30_clip.wav"),
        (None, "upload"),
        ("...", "upload"),
    ],
)
def test_safe_display_name_preserves_extension_on_long_names(app, raw_name, expected):
    assert app.safe_display_name(raw_name) == expected


def test_download_preserves_full_stem_for_long_dotted_filename(app, client):
    long_name = "2026.12.30_" + "a" * 95 + ".wav"
    expected_stem = "2026.12.30_" + "a" * 85
    job_id = upload(client, filename=long_name).json()["job_id"]
    job = dict(app.jobs[job_id])
    assert job["original_filename"] == f"{expected_stem}.wav"
    assert len(job["original_filename"]) == 100

    job_dir = os.path.join(app.JOB_BASE, job_id)
    without_path = os.path.join(job_dir, "output_without_timestamps.txt")
    with_path = os.path.join(job_dir, "output_with_timestamps.txt")
    with open(without_path, "w", encoding="utf-8") as f:
        f.write("transcript")
    with open(with_path, "w", encoding="utf-8") as f:
        f.write("[00:00] transcript")

    job["status"] = "done"
    job["result_files"] = {"without": without_path, "with": with_path}
    app.jobs[job_id] = job

    without = client.get(f"/download/{job_id}/without")
    assert without.status_code == 200
    assert f'filename="{expected_stem}_transcription.txt"' in without.headers["content-disposition"]

    with_ts = client.get(f"/download/{job_id}/with")
    assert with_ts.status_code == 200
    assert f'filename="{expected_stem}_transcription_timestamps.txt"' in with_ts.headers["content-disposition"]


def test_download_falls_back_to_job_id_when_filenames_are_empty(app, client):
    job_id = "orphan-done-job"
    job_dir = os.path.join(app.JOB_BASE, job_id)
    os.makedirs(job_dir)
    without_path = os.path.join(job_dir, "output_without_timestamps.txt")
    with_path = os.path.join(job_dir, "output_with_timestamps.txt")
    with open(without_path, "w", encoding="utf-8") as f:
        f.write("transcript")
    with open(with_path, "w", encoding="utf-8") as f:
        f.write("[00:00] transcript")

    loaded = app.load_jobs_from_disk()
    assert loaded[job_id]["status"] == "done"
    assert loaded[job_id]["input_file"] == ""
    assert "original_filename" not in loaded[job_id]
    app.jobs[job_id] = loaded[job_id]

    without = client.get(f"/download/{job_id}/without")
    assert without.status_code == 200
    assert f'filename="{job_id}_transcription.txt"' in without.headers["content-disposition"]

    with_ts = client.get(f"/download/{job_id}/with")
    assert with_ts.status_code == 200
    assert f'filename="{job_id}_transcription_timestamps.txt"' in with_ts.headers["content-disposition"]

    app.jobs[job_id] = {
        **loaded[job_id],
        "original_filename": "",
        "input_file": "",
    }
    empty_without = client.get(f"/download/{job_id}/without")
    assert empty_without.status_code == 200
    assert f'filename="{job_id}_transcription.txt"' in empty_without.headers["content-disposition"]


def test_remove_deletes_a_real_job_and_its_folder(app, client):
    job_id = upload(client).json()["job_id"]
    job_dir = os.path.join(app.JOB_BASE, job_id)
    assert os.path.isdir(job_dir)

    response = client.get(f"/remove/{job_id}")
    assert response.status_code == 200

    deadline = time.time() + 2
    while time.time() < deadline and (job_id in app.jobs or os.path.exists(job_dir)):
        time.sleep(0.05)
    assert job_id not in app.jobs
    assert not os.path.exists(job_dir)


def test_remove_shows_deleting_and_tolerates_a_second_request(app, client, monkeypatch, caplog):
    monkeypatch.setattr(app, "jobs", ManagerDict())
    crashes = []
    monkeypatch.setattr(threading, "excepthook", crashes.append)
    release = threading.Event()
    real_rmtree = shutil.rmtree

    def paused_rmtree(*args, **kwargs):
        assert release.wait(5)
        real_rmtree(*args, **kwargs)

    monkeypatch.setattr(app.shutil, "rmtree", paused_rmtree)
    job_id = upload(client).json()["job_id"]
    job_dir = os.path.join(app.JOB_BASE, job_id)
    before = set(threading.enumerate())

    for _ in range(2):
        assert client.get(f"/remove/{job_id}").status_code == 200
        assert app.jobs[job_id]["status"] == "deleting"
    removals = [thread for thread in set(threading.enumerate()) - before if "delete_job" in thread.name]
    assert len(removals) == 2
    release.set()
    for thread in removals:
        thread.join(5)

    assert job_id not in app.jobs
    assert not os.path.exists(job_dir)
    assert crashes == []
    assert "Error deleting job folder" not in caplog.text
    assert client.get(f"/remove/{job_id}").status_code == 404


def test_websocket_sends_the_current_job_table(app, client):
    job_id = upload(client).json()["job_id"]
    with client.websocket_connect("/ws") as websocket:
        snapshot = websocket.receive_json()
    assert snapshot == json.loads(json.dumps(dict(app.jobs)))
    assert job_id in snapshot


def test_parakeet_transcribe_returns_empty_result_for_zero_frame_wav(app, tmp_path):
    path = tmp_path / "empty.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"")

    class UnusedModel:
        def transcribe(self, *args, **kwargs):
            raise AssertionError("empty audio should not reach the model")

    result = app.ParakeetModel(UnusedModel()).transcribe(str(path))
    assert result == {"text": "", "segments": []}


def _stereo_wav_bytes():
    channels = [
        [int(12000 * math.sin(2 * math.pi * frequency * i / 16000)) for i in range(16000)]
        for frequency in (440, 880)
    ]
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((2, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"".join(struct.pack("<hh", left, right) for left, right in zip(*channels)))
    return audio.getvalue()


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_parakeet_worker_runs_in_stereo_mode(fake_ml_stack, client):
    app = fake_ml_stack
    response = upload(client, filename="stereo.wav", data=_stereo_wav_bytes(), mode="stereo")
    assert response.status_code == 200, response.text
    job_id = response.json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    job = app.jobs[job_id]
    assert job["status"] == "done", job.get("error")
    assert job["model"] == "parakeet"
    download = client.get(f"/download/{job_id}/without")
    assert download.status_code == 200
    assert download.text == (
        f"Speaker 1: {FAKE_PARAKEET_TRANSCRIPT}\nSpeaker 2: {FAKE_PARAKEET_TRANSCRIPT}"
    )


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed")
def test_parakeet_worker_runs_in_diarization_mode(fake_ml_stack, client, monkeypatch):
    app = fake_ml_stack
    turns = [(0.0, 0.4, "SPEAKER_01"), (0.4, 1.0, "SPEAKER_00")]
    annotation = types.SimpleNamespace(
        itertracks=lambda yield_label: [
            (types.SimpleNamespace(start=start, end=end), None, speaker) for start, end, speaker in turns
        ]
    )
    monkeypatch.setattr(app, "load_diarization_pipeline", lambda: (lambda path: annotation, "fake-pyannote"))
    monkeypatch.setattr(app, "get_embedding_classifier", lambda: None)

    job_id = upload(client, mode="diarization").json()["job_id"]
    queued = app.job_queue.get_nowait()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())

    job = app.jobs[job_id]
    assert job["status"] == "done", job.get("error")
    assert job["model"] == "parakeet"
    download = client.get(f"/download/{job_id}/without")
    assert download.status_code == 200
    assert download.text.count(FAKE_PARAKEET_TRANSCRIPT) == len(turns)


@pytest.mark.parametrize("should_fail", [False, True])
def test_background_progress_updater_does_not_overwrite_terminal_state(
    fake_ml_stack, client, monkeypatch, should_fail
):
    app = fake_ml_stack
    job_id = upload(client, mode="one", model="whisper").json()["job_id"]
    queued = app.job_queue.get_nowait()

    job_info = dict(app.jobs[job_id])
    job_info["estimated_time"] = 60.0
    app.jobs[job_id] = job_info

    main_thread = threading.current_thread()
    updater_in_critical_section = threading.Event()
    real_time = app.time.time

    def delayed_updater_time():
        if threading.current_thread() is not main_thread and not updater_in_critical_section.is_set():
            updater_in_critical_section.set()
            time.sleep(0.08)
        return real_time()

    monkeypatch.setattr(app.time, "time", delayed_updater_time)
    monkeypatch.setattr(app, "run_ffmpeg_command", lambda args: None)

    class RacingModel:
        def transcribe(self, audio_path, language="en", fp16=False):
            assert updater_in_critical_section.wait(timeout=2.0)
            if should_fail:
                raise RuntimeError("simulated transcription failure")
            return {"segments": [{"start": 0.0, "end": 1.0, "text": "hello"}]}

    monkeypatch.setattr(app, "load_transcription_model", lambda model_name: RacingModel())

    started = time.monotonic()
    app.process_job(app.jobs, job_id, queued["file_location"], queued["mode"], queued["language"], threading.Event())
    elapsed = time.monotonic() - started

    final_job = app.jobs[job_id]
    if should_fail:
        assert final_job["status"] == "failed"
        assert "simulated transcription failure" in final_job["error"]
    else:
        assert final_job["status"] == "done"
        assert final_job["progress"] == 100
        assert final_job["eta"] == 0
        assert "result_files" in final_job
    assert elapsed < 0.8


def test_merge_transcripts_sorts_structured_segments_by_start(app):
    left = [
        {"start": 2.0, "end": 3.5, "text": " left ] later", "speaker": "Speaker 1"},
        {"start": 0.0, "end": 1.0, "text": " left first", "speaker": "Speaker 1"},
    ]
    right = [
        {"start": 2.0, "end": 3.0, "text": " right same start", "speaker": "Speaker 2"},
        {"start": 1.0, "end": 2.0, "text": " right ] middle", "speaker": "Speaker 2"},
    ]
    plain, timestamped = app.merge_transcripts(left, right)
    assert plain == [
        "Speaker 1:  left first",
        "Speaker 2:  right ] middle",
        "Speaker 1:  left ] later",
        "Speaker 2:  right same start",
    ]
    assert timestamped == [
        "[0.00s - 1.00s] Speaker 1:  left first",
        "[1.00s - 2.00s] Speaker 2:  right ] middle",
        "[2.00s - 3.50s] Speaker 1:  left ] later",
        "[2.00s - 3.00s] Speaker 2:  right same start",
    ]


def test_format_transcript_lines_without_speaker_preserves_text(app):
    plain, timestamped = app.format_transcript_lines(
        [{"start": 0.0, "end": 1.25, "text": " hello ] world"}]
    )
    assert plain == [" hello ] world"]
    assert timestamped == ["[0.00s - 1.25s]  hello ] world"]
