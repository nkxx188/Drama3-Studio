"""Diagnostics export remains bounded and excludes model/audio/request data."""

import io
import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
import zipfile

import pytest
import torch

from drama_low_vram import diagnostics
from drama_low_vram.studio_logging import SUPPORT_LOG, console_session, detail, support_event


def test_export_contains_snapshot_and_bounded_logs_not_user_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "snapshot", lambda _: {
        "test": "hardware", "executable": r"E:\Private Folder\runtime\python.exe"})
    folder = tmp_path / ".cache/gguf-sessions/session"
    folder.mkdir(parents=True)
    (folder / "native.log").write_text("[TIMING] test 1\n" * 50000 +
                                       "[TRACE] runtime.model.root /home/private/model\n")
    (folder / "stderr.log").write_text("Worker could not open \\\\private-server\\model\n")
    (folder / "config.json").write_text('{"secret":"request configuration"}')
    (folder / "request.wav").write_bytes(b"user-audio")
    logs = tmp_path / "diagnostics"
    logs.mkdir()
    (logs / "studio.log").write_text("Private transcript and reference filenames")
    (logs / "launcher-error.log").write_text("Launch failed: E:\\Private Folder\\runtime\\python.exe\n")
    output = diagnostics.export(tmp_path, tmp_path / "diagnostics/support.zip")
    with zipfile.ZipFile(output) as archive:
        assert json.loads(archive.read("diagnostics.json")) == {"test": "hardware", "executable": "python.exe"}
        native = archive.read("sessions/session/native.log")
        assert b"[TIMING] test 1" in native and b"runtime.model.root <local path>" in native
        assert archive.getinfo("sessions/session/native.log").file_size <= 256 * 1024
        assert b"Launch failed: <local path>" in archive.read("launcher-error.log")
        assert b"private-server" not in archive.read("sessions/session/stderr.log")
        assert not any("config" in name or name.endswith((".wav", "studio.log")) for name in archive.namelist())


def test_export_keeps_recent_support_events_across_rotation(tmp_path):
    console = io.StringIO()
    with console_session(tmp_path, console=console, max_bytes=512) as log:
        detail("A local debug line containing a private script.")
        for index in range(40):
            support_event("model_not_ready", index=index)
        output = diagnostics.export(tmp_path, tmp_path / "support.zip", report={})
    assert (log.path.parent / (SUPPORT_LOG + ".1")).is_file()
    assert console.getvalue() == ""
    with zipfile.ZipFile(output) as archive:
        rows = [json.loads(line) for line in archive.read(SUPPORT_LOG).splitlines()]
        indices = [row["index"] for row in rows]
        assert indices == list(range(indices[0], 40))
        assert 1 < len(indices) < 40 and "studio.log" not in archive.namelist()


def test_web_export_keeps_initial_model_failure_after_switch_and_retry(tmp_path, monkeypatch):
    import ui.server as server
    from test_ui_server import defer_workers

    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setattr(server, "load_native_runtime", lambda _: {"protocol": 5})
    monkeypatch.setattr(diagnostics, "snapshot", lambda _: {"gpus": [], "errors": []})
    state = server.AppState()
    executor = defer_workers(state)
    monkeypatch.setattr(server, "STATE", state)
    model_name = "drama3-q4.gguf"
    state.checkpoint = tmp_path / "Old Private Location" / model_name
    replacement = tmp_path / "checkpoints" / model_name
    replacement.parent.mkdir()
    replacement.touch()
    original_inspect = server.inspect_gguf

    def inspect(path):
        if path == replacement:
            return {"directory": str(path), "ready": True, "runtime": "gguf"}
        return original_inspect(path)

    monkeypatch.setattr(server, "inspect_gguf", inspect)
    monkeypatch.setattr(server, "GGUFEngine", lambda *_args, **_kw: pytest.fail("must not load weights"))
    httpd = server.StudioHTTPServer(("127.0.0.1", 0), server.Handler)
    worker = Thread(target=httpd.serve_forever, daemon=True)
    base = f"http://127.0.0.1:{httpd.server_port}"
    opener = build_opener(ProxyHandler({}))

    def post_job(payload):
        request = Request(base + "/api/jobs", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        with opener.open(request, timeout=5) as response:
            assert response.status == 202
            return json.load(response)["id"]

    with console_session(tmp_path, console=io.StringIO()):
        worker.start()
        try:
            job_id = post_job({"text": "Private script for the support test."})
            function, args = executor.calls.pop(0)
            function(*args)
            assert state.job(job_id)["status"] == "error"
            with opener.open(base + "/api/model", timeout=5) as response:
                assert json.load(response)["selected_ready"] is True
            with pytest.raises(HTTPError) as rejected:
                post_job({"source_version": {"job_id": job_id}, "operation": "retry"})
            with rejected.value as response:
                assert response.code == 400 and "different model" in json.load(response)["error"]
            with opener.open(base + "/api/diagnostics/export", timeout=5) as response:
                assert response.headers.get_content_type() == "application/zip"
                bundle = response.read()
        finally:
            httpd.shutdown()
            httpd.server_close()
            worker.join(timeout=5)
            state.shutdown()

    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        current = json.loads(archive.read("diagnostics.json"))["selected_model"]
        events = [json.loads(line) for line in archive.read(SUPPORT_LOG).splitlines()]
        assert [row["event"] for row in events] == [
            "model_not_ready", "job_failed", "model_selected", "model_mismatch"]
        failed, job, selection, mismatch = events
        assert failed["job"] == job["job"] == mismatch["source_job"] == job_id
        assert failed["model"]["inspection_error"]["reason"] == "GGUF model file does not exist"
        assert job["stage"] == "engine_initialization" and job["timing"]["generation_seconds"] == 0
        assert selection["source"] == "recovery" and mismatch["source"] == "retry"
        assert current["name"] == failed["model"]["name"] == model_name
        assert failed["model"]["path_id"] == mismatch["requested_model"]["path_id"] != current["path_id"]
        assert mismatch["selected_model"]["path_id"] == current["path_id"] and current["ready"] is True
        for name in archive.namelist():
            exported = archive.read(name)
            assert b"Private script" not in exported and b"Old Private Location" not in exported


def test_python_auto_device_uses_supported_gpu_with_most_free_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: [(6, 1), (7, 5), (12, 0)][i])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: [(24, 24), (8, 11), (12, 16)][i])
    assert diagnostics.select_python_device() == "cuda:2"
