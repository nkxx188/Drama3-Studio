"""Local startup diagnostics and a bounded, user-exportable support archive."""

from collections import deque
from contextlib import suppress
import hashlib
import io
import json
import os
from pathlib import Path, PureWindowsPath
import platform
import re
import sys
from tempfile import NamedTemporaryFile
import zipfile

import psutil

from .nvidia_policy import policy_for
from .runtime_files import load_native_runtime
from .studio_logging import SUPPORT_LOG, SUPPORT_LOG_BYTES


_LOCAL_PATH = re.compile(r"(?<![\w:/\\])(?:[A-Za-z]:[\\/]|\\\\|/{1,2}(?![/\s]))[^\r\n]*")
_MODEL_ERROR = re.compile(
    r"GGUF model file does not exist|Choose one GGUF file; this folder has zero or multiple GGUF files|"
    r"Expected GGUF v3|Truncated GGUF(?: string| tensor data)?|GGUF metadata exceeds file|"
    r"(?:Unknown GGUF value type|Unsupported input GGUF tensor type) \d+|GGUF block geometry mismatch|"
    r"Expected complete audio\.cpp logical tensor names|Duplicate logical tensor name|"
    r"Not a supported Drama3 expert layout|This runtime supports the Drama3 40-layer, 256-expert layout|"
    r"Drama3 head or embedding tensor missing")


def error_summary(error):
    # Exception messages can contain input text or absolute paths.
    report = {"type": type(error).__name__}
    for key in ("errno", "winerror"):
        if isinstance(value := getattr(error, key, None), int):
            report[key] = value
    return report


def model_inspection_error(error):
    report = error_summary(error)
    reason = str(error)
    if _MODEL_ERROR.fullmatch(reason):
        report["reason"] = reason
    return report


def model_summary(path, inspection=None):
    """Distinguish identical filenames at different locations without exporting paths."""
    path = Path(path)
    identity = os.path.normcase(os.path.abspath(path))
    value = {"name": path.name[:160], "path_id": hashlib.sha256(os.fsencode(identity)).hexdigest()[:16]}
    if inspection is not None:
        native = path.suffix.lower() == ".gguf" or inspection.get("runtime") == "gguf"
        value.update(ready=inspection["ready"], runtime="gguf" if native else "python")
        for field in ("total_bytes", "present_bytes", "partial_logical_bytes"):
            if field in inspection:
                value[field] = inspection[field]
        if types := inspection.get("layout", {}).get("expert_types"):
            value["expert_types"] = list(types)
        for field, files in (("missing", inspection.get("missing", [])),
                             ("invalid", [row["name"] for row in inspection.get("invalid", [])])):
            if files:
                value[field] = [PureWindowsPath(name).name[:160] for name in files[:16]]
        if "inspection_error" in inspection:
            value["inspection_error"] = inspection["inspection_error"]
    return value


def snapshot(root, *, native=True, deep=False):
    root = Path(root).resolve()
    report = {
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "executable": sys.executable,
        "ram_total_bytes": psutil.virtual_memory().total,
        "ram_available_bytes": psutil.virtual_memory().available,
        "drive_free_bytes": psutil.disk_usage(str(root)).free, "errors": [],
    }
    try:
        import torch
        report["torch"] = torch.__version__
        report["torch_cuda"] = torch.version.cuda
        report["torch_architectures"] = torch.cuda.get_arch_list()
        report["cpu_capability"] = torch.backends.cpu.get_cpu_capability()
        report["gpus"] = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            free, total = torch.cuda.mem_get_info(index)
            report["gpus"].append({"index": index, "name": properties.name, "free_bytes": free,
                                   "total_bytes": total,
                                   "policy": policy_for((properties.major, properties.minor)).report()})
    except Exception as error:
        report["errors"].append("Python CUDA: " + str(error))
    if "gpus" in report and not any(gpu["policy"]["supported"] for gpu in report["gpus"]):
        report["errors"].append("No RTX20/SM75 or newer CUDA GPU was found for the Python engine.")
    if native:
        try:
            from .gguf_runtime import native_memory
            build = load_native_runtime(root)
            report["native_build"] = {key: build.get(key) for key in
                                      ("sha256", "architectures", "protocol", "portable")}
            report["native_probe"] = native_memory(build, root)
            if deep:
                from .gguf_runtime import build_environment, PREFIX
                import subprocess
                result = subprocess.run(
                    [build["executable"], "--self-test",
                     str(report["native_probe"].get("selected_device", 0))],
                    cwd=str(root), env=build_environment(build, root), capture_output=True,
                    text=True, encoding="utf-8", errors="replace", timeout=60,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                report["native_self_test"] = [
                    json.loads(line[len(PREFIX):]) for line in result.stdout.splitlines()
                    if line.startswith(PREFIX)]
                if result.returncode:
                    report["errors"].append("Native GPU self-test failed: " + result.stderr[-2000:])
                elif not report["native_self_test"] or not report["native_self_test"][-1].get("passed"):
                    report["errors"].append("Native GPU self-test returned no valid success result.")
        except Exception as error:
            report["errors"].append("Native CUDA: " + str(error))
    return report


def _log_tail(file, limit):
    with suppress(OSError):
        with file.open("rb") as stream:
            start = max(0, stream.seek(0, os.SEEK_END) - limit)
            stream.seek(max(0, start - 1))
            # A partial first line may have lost the prefix of a local path.
            if start and stream.read(1) != b"\n":
                stream.readline(limit)
            return stream.read(max(0, start + limit - stream.tell())).decode("utf-8", errors="replace")
    return ""


def _studio_events(directory):
    recent = deque(maxlen=100)
    for name in (SUPPORT_LOG + ".2", SUPPORT_LOG + ".1", SUPPORT_LOG):
        for line in _log_tail(directory / name, SUPPORT_LOG_BYTES).splitlines():
            with suppress(ValueError):
                if isinstance(row := json.loads(line), dict):
                    recent.append(json.dumps(_without_local_paths(row), separators=(",", ":")))
    return "\n".join(recent) + "\n" if recent else ""


def _without_local_paths(value):
    if isinstance(value, str):
        return _LOCAL_PATH.sub("<local path>", value)
    if isinstance(value, dict):
        return {key: _without_local_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_local_paths(item) for item in value]
    return value


def archive_bytes(root, *, report=None, model=None):
    """Build a shareable ZIP of hardware data and bounded troubleshooting logs."""
    root = Path(root).resolve()
    folder = root / "diagnostics"
    report = dict(snapshot(root) if report is None else report)
    if "executable" in report:
        report["executable"] = PureWindowsPath(report["executable"]).name
    if model is not None:
        report["selected_model"] = model
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("diagnostics.json", json.dumps(_without_local_paths(report), ensure_ascii=False, indent=2))
        try:
            manifest = json.loads((root / "runtime/native/manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        else:
            archive.writestr("native-manifest.json", json.dumps(_without_local_paths(manifest), indent=2))
        if events := _studio_events(folder):
            archive.writestr(SUPPORT_LOG, events)
        if launch_error := _log_tail(folder / "launcher-error.log", 64 * 1024):
            archive.writestr("launcher-error.log", _without_local_paths(launch_error))
        sessions = []
        for session in (root / ".cache/gguf-sessions").glob("*"):
            with suppress(OSError):
                if session.is_dir():
                    sessions.append((session.stat().st_mtime, session))
        for _, session in sorted(sessions, reverse=True)[:3]:
            for name in ("native.log", "stderr.log"):
                if tail := _log_tail(session / name, 256 * 1024):
                    archive.writestr(f"sessions/{session.name}/{name}", _without_local_paths(tail))
    return output.getvalue()


def export(root, destination, *, report=None):
    data = archive_bytes(root, report=report)
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=destination.parent, delete=False)
    try:
        with temporary:
            temporary.write(data)
        os.replace(temporary.name, destination)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
    return destination


def select_python_device():
    import torch
    choices = []
    for index in range(torch.cuda.device_count()):
        cc = torch.cuda.get_device_capability(index)
        if policy_for(cc).supported:
            free, _ = torch.cuda.mem_get_info(index)
            choices.append((free, index))
    if not choices:
        raise RuntimeError("No supported NVIDIA CUDA GPU found. RTX20/SM75 or newer and a compatible driver are required.")
    return "cuda:" + str(max(choices)[1])
