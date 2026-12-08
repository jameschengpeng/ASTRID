"""Builds the app's download, ``dist/ASTRID-<version>-app.zip``: the folder ``ASTRID-<version>/`` with the two
launchers, ``README.txt`` and ``support/`` (the launch scripts, the pins, the lock file and the package as a wheel,
which the launchers install instead of building the package from a copy of the repository).

    python app/build_zip.py            # from the repository's root; needs uv (or the "build" package)

The Mac scripts are stored with LF line endings and as executable, the Windows batch file with CRLF, whatever the
checkout's settings, so the zip works when made on any system.

Maintenance:
- New package versions: edit ``support/constraints.txt`` if needed, then remake the lock file with the command in
  its first lines (``uv pip compile ...``) and check that every pinned package has wheels for macOS arm64 and
  Windows x86-64 (a pinned version without them would need a compiler on the user's computer).
- A new uv or Python: edit ``support/pins.txt``; take the SHA-256 from uv's release page and check it against the
  file downloaded.
- Any change to the pins, the lock, a launch script or the package makes the users' next start set up a fresh
  environment (from uv's cache, so mostly offline).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

APP = Path(__file__).resolve().parent
REPO = APP.parent
FILES = [  # (source in app/, name in the zip, executable, line ending)
    ("Start ASTRID (Windows).bat", "Start ASTRID (Windows).bat", False, "\r\n"),
    ("Start ASTRID (Mac).command", "Start ASTRID (Mac).command", True, "\n"),
    ("README.txt", "README.txt", False, None),
    ("support/launch.ps1", "support/launch.ps1", False, None),
    ("support/launch.sh", "support/launch.sh", True, "\n"),
    ("support/open_window.py", "support/open_window.py", False, None),
    ("support/pins.txt", "support/pins.txt", False, None),
    ("support/requirements-lock.txt", "support/requirements-lock.txt", False, None),
]


def build_wheel(out: Path) -> Path:
    if shutil.which("uv"):
        cmd = ["uv", "build", "--wheel", "--out-dir", str(out), str(REPO)]
    else:
        cmd = [sys.executable, "-m", "build", "--wheel", "--outdir", str(out), str(REPO)]
    subprocess.run(cmd, check=True)  # noqa: S603
    wheels = sorted(out.glob("astrid_demix-*.whl"))
    if len(wheels) != 1:
        raise SystemExit(f"expected one wheel in {out}, found {wheels}")
    return wheels[0]


def text(path: Path, eol: str | None) -> bytes:
    data = path.read_bytes()
    if eol is None:
        return data
    return data.replace(b"\r\n", b"\n").replace(b"\n", eol.encode())


def add(z: zipfile.ZipFile, name: str, data: bytes, executable: bool) -> None:
    info = zipfile.ZipInfo(name, date_time=time.localtime()[:6])
    info.create_system = 3                                   # Unix, so that the modes below are honoured
    info.external_attr = (0o100755 if executable else 0o100644) << 16
    info.compress_type = zipfile.ZIP_DEFLATED
    z.writestr(info, data)


def main() -> int:
    lock = (APP / "support" / "requirements-lock.txt").read_text(encoding="utf-8")
    if "astrid-demix==" in lock:
        raise SystemExit("the lock file must not pin astrid-demix itself (the launchers install the wheel)")
    with tempfile.TemporaryDirectory() as tmp:
        wheel = build_wheel(Path(tmp))
        version = wheel.name.split("-")[1]
        top = f"ASTRID-{version}"
        dist = REPO / "dist"
        dist.mkdir(exist_ok=True)
        target = dist / f"{top}-app.zip"
        with zipfile.ZipFile(target, "w") as z:
            for src, name, executable, eol in FILES:
                add(z, f"{top}/{name}", text(APP / src, eol), executable)
            add(z, f"{top}/support/{wheel.name}", wheel.read_bytes(), False)
    print(f"{target} ({target.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
