"""Invoke the installed EasyEDA Pro or JLCEDA Pro CLI through subprocess."""

import base64
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


class LcedaCliError(RuntimeError):
    """The desktop CLI failed or returned a malformed response."""


class LcedaCli:
    def __init__(self, executable: str | Path | None = None, *, timeout: float = 90.0):
        self.executable = str(executable) if executable is not None else self._find_executable()
        self.timeout = timeout

    @staticmethod
    def _find_executable() -> str | None:
        for name in ("lceda-pro", "easyeda-pro"):
            if executable := shutil.which(name):
                return executable
        locations = [Path(r"G:\lceda-pro\lceda-pro.exe")]
        if local := os.environ.get("LOCALAPPDATA"):
            locations.append(Path(local) / "Programs/lceda-pro/lceda-pro.exe")
        locations.append(Path(r"C:\Program Files\lceda-pro\lceda-pro.exe"))
        return next((str(path) for path in locations if path.is_file()), None)

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        if not self.executable:
            raise LcedaCliError("Could not find lceda-pro or easyeda-pro")
        cmd = [self.executable, *args]
        action = " ".join(args[:2])
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise LcedaCliError(f"{action} timed out after {self.timeout:g}s") from exc
        except (OSError, UnicodeError) as exc:
            raise LcedaCliError(f"Could not run {action}: {exc}") from exc

    def _value(self, *args: str, validation: bool = False) -> Any:
        result = self._run(*args)
        action = " ".join(args[:2])
        try:
            envelope = json.loads(result.stdout.lstrip("\ufeff"))
        except ValueError as exc:
            detail = (result.stderr.strip() or result.stdout.strip())[:1000]
            raise LcedaCliError(f"{action} returned no JSON (exit {result.returncode}): {detail}") from exc
        if not isinstance(envelope, dict):
            raise LcedaCliError(f"{action} returned an invalid JSON response")
        value = envelope.get("value")
        if validation and isinstance(value, dict) and isinstance(value.get("summary"), dict):
            return value
        if envelope.get("ok") is not True or result.returncode:
            detail = envelope.get("error") or result.stderr.strip() or f"exit {result.returncode}"
            if isinstance(detail, dict):
                detail = detail.get("message") or detail
            raise LcedaCliError(f"{action} failed: {detail}")
        return value

    def detect(self) -> dict[str, Any]:
        info = {"executable": self.executable, "available": False, "version": None}
        if not self.executable:
            return info
        try:
            result = self._run("--help")
        except LcedaCliError as exc:
            return info | {"error": str(exc)}
        if result.returncode:
            return info | {"error": result.stderr.strip() or f"exit {result.returncode}"}
        match = re.search(r"\b(?:JLCEDA|LCEDA|EasyEDA)\s+Pro\s+v?([\w.\-]+)", result.stdout, re.I)
        return info | {"available": True, "version": match[1] if match else None}

    def doctor(self) -> dict[str, Any]:
        info = self.detect()
        if not info["available"]:
            return info
        return info | {"doctor": self._value("doctor"), "mode": self._value("mode", "query")}

    def validate_file(self, file_path: str | Path, lenient: bool = True, max_problems: int = 20) -> dict:
        path = Path(file_path).resolve(strict=True)
        args = ["format", "validate", "--file", str(path), "--max-problems", str(max_problems)]
        if lenient:
            args.append("--lenient")
        report = self._value(*args, validation=True)
        if not isinstance(report, dict) or "error" not in report.get("summary", {}):
            raise LcedaCliError("Validator response is missing the error count")
        return report

    def import_epro2(self, epro2_path: str | Path, out_dir: str | Path) -> dict:
        archive = Path(epro2_path).resolve(strict=True)
        if not archive.is_file() or archive.suffix.lower() != ".epro2":
            raise ValueError(f"Expected an .epro2 file: {archive}")
        destination = Path(out_dir).resolve()
        content = base64.b64encode(archive.read_bytes()).decode("ascii")
        destination.mkdir(parents=True, exist_ok=True)
        existing = {
            path: path.stat().st_mtime_ns for path in destination.rglob("*.eprj3")
        }
        script = f"""
const bin = atob({json.dumps(content)});
const bytes = Uint8Array.from(bin, char => char.charCodeAt(0));
const file = new File([bytes], {json.dumps(archive.name)}, {{type: 'application/octet-stream'}});
const result = await eda.sys_FileManager.importProjectByProjectFile(
    file, 'JLCEDA Pro', undefined,
    {{operation: 'Offline Client Local Path',
      folderPath: {json.dumps(destination.as_posix())}, fileFormat: 'eprj3'}}
);
if (!result) throw new Error('EasyEDA could not import the project archive');
return result;
"""
        with TemporaryDirectory(prefix="cpco-import-") as directory:
            code_file = Path(directory) / "import.js"
            code_file.write_text(script, encoding="utf-8")
            opened = self._value("open", "--headless", "true")
            session_id = opened.get("sessionId") if isinstance(opened, dict) else opened
            if not session_id:
                raise LcedaCliError("Headless open did not return a session ID")
            error = None
            try:
                result = self._value("invoke", "--session", str(session_id), "--code-file", str(code_file))
            except BaseException as exc:
                error = exc
                raise
            finally:
                try:
                    self._value("session", "close", "--session", str(session_id), "--destroy")
                except LcedaCliError as exc:
                    if error is None:
                        raise
                    error.add_note(f"Could not close headless session {session_id}: {exc}")
        projects = sorted(
            str(path) for path in destination.rglob("*.eprj3")
            if path not in existing or path.stat().st_mtime_ns != existing[path]
        )
        if not projects:
            raise LcedaCliError(f"The import reported no new or updated .eprj3 index in {destination}")
        return {"out_dir": str(destination), "project_paths": projects, "result": result}
