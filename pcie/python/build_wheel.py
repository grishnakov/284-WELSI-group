#!/usr/bin/env python3
"""Build the welsi wheel (standard library only, reproducible: fixed timestamps, sorted entries).

    python3 build_wheel.py --out DIR [--lib libwelsidev.so]

Pure wheel (default): welsi-<ver>-py3-none-any.whl with
  welsi/*.py                            this package
  welsi/_vendor/software/compiler/      software/compiler/*.py + checkpoints/*.pt  (copied unchanged)
  welsi/_vendor/software/qvgg/          software/qvgg/*.py                          (copied unchanged)
  welsi/_vendor/tools/*.py              tools/assemble_prog.py and every tools/ module it or the
                                        compiler imports, transitively (static_sched.py today)
                                        (copied unchanged)
  welsi/_vendor/hardware/rtl/core_defs.vh
  welsi/_vendor/VENDORED.txt            source commit and sha256 of every vendored file
With --lib: a platform wheel (py3-none-linux_<machine>) that also ships the device model as
welsi/_lib/libwelsidev.so, so `pip install` alone gives SimTransport.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import platform
import re
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EPOCH = (1980, 1, 1, 0, 0, 0)

VENDOR = [  # (repo glob, destination dir inside welsi/_vendor)
    ("software/compiler/*.py", "software/compiler"),
    ("software/compiler/checkpoints/*.pt", "software/compiler/checkpoints"),
    ("software/compiler/README.md", "software/compiler"),
    ("software/qvgg/*.py", "software/qvgg"),
    ("hardware/rtl/core_defs.vh", "hardware/rtl"),
]
TOOLS_ROOTS = ("tools/assemble_prog.py", "software/compiler/*.py")   # tools/ modules: their imports
_IMPORT = re.compile(r"^\s*(?:import\s+([\w, ]+)|from\s+(\w+)\s+import\b)", re.M)


def tools_modules() -> list[str]:
    """tools/assemble_prog.py plus every tools/<name>.py that it, the compiler or one of these
    imports (any `import name` / `from name import`, also inside functions), transitively."""
    tools = REPO / "tools"
    todo = [p for g in TOOLS_ROOTS for p in sorted(REPO.glob(g))]
    seen, out = set(), []
    while todo:
        p = todo.pop(0)
        if p in seen:
            continue
        seen.add(p)
        if p.parent == tools:
            out.append("tools/" + p.name)
        for a, b in _IMPORT.findall(p.read_text()):
            for name in ([x.strip().split(" ")[0] for x in a.split(",")] if a else [b]):
                cand = tools / (name + ".py")
                if name and cand.is_file() and cand not in seen:
                    todo.append(cand)
    return sorted(out)
CHECKPOINTS = ("lenet16", "lenet32", "mlp", "bottleneck")


def version() -> str:
    m = re.search(r'^__version__ = "([^"]+)"', (HERE / "welsi" / "__init__.py").read_text(), re.M)
    return m.group(1)


def files(lib: Path | None) -> list[tuple[str, bytes]]:
    out = []
    for p in sorted((HERE / "welsi").glob("*.py")):
        out.append(("welsi/" + p.name, p.read_bytes()))
    vend = []
    for pattern, dest in VENDOR + [(t, "tools") for t in tools_modules()]:
        found = sorted(REPO.glob(pattern))
        if not found:
            sys.exit("build_wheel: nothing matches %s" % pattern)
        for p in found:
            vend.append(("welsi/_vendor/%s/%s" % (dest, p.name), p.read_bytes()))
    names = {n.rsplit("/", 1)[1] for n, _ in vend}
    missing = [c for c in CHECKPOINTS if c + ".pt" not in names]
    if missing:
        sys.exit("build_wheel: checkpoints missing: %s" % missing)
    try:
        rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "software/compiler",
                                "software/qvgg", *tools_modules(), "hardware/rtl/core_defs.vh"],
                               capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev, dirty = "unknown", ""
    manifest = ["# copied unchanged from the w284 repository by pcie/python/build_wheel.py",
                "commit %s%s" % (rev, " (vendored files modified in the work tree)" if dirty else "")]
    manifest += ["%s  %s" % (hashlib.sha256(b).hexdigest(), n[len("welsi/_vendor/"):]) for n, b in vend]
    out += vend
    out.append(("welsi/_vendor/VENDORED.txt", ("\n".join(manifest) + "\n").encode()))
    if lib is not None:
        out.append(("welsi/_lib/libwelsidev.so", lib.read_bytes()))
    return out


def record_hash(b: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(b).digest()).rstrip(b"=").decode()


def build(out_dir: Path, lib: Path | None) -> Path:
    ver = version()
    tag = "py3-none-any" if lib is None else "py3-none-linux_%s" % platform.machine()
    dist = "welsi-%s.dist-info" % ver
    meta = "\n".join([
        "Metadata-Version: 2.1", "Name: welsi", "Version: %s" % ver,
        "Summary: Run 4-bit PyTorch models on the WELSI 8x8 systolic-array PCIe device (QEMU / Verilator)",
        "Requires-Python: >=3.10", "Requires-Dist: numpy", "Requires-Dist: torch", "",
        (HERE / "README.md").read_text() if (HERE / "README.md").is_file() else "",
    ])
    wheel = "\n".join(["Wheel-Version: 1.0", "Generator: welsi build_wheel.py",
                       "Root-Is-Purelib: %s" % ("true" if lib is None else "false"), "Tag: %s" % tag, ""])
    entry = "\n".join(["[console_scripts]", "welsi-info = welsi.info:main", "welsi-demo = welsi.demo:main",
                       "welsi-pyplay = welsi.play:main", ""])
    content = files(lib) + [(dist + "/METADATA", meta.encode()), (dist + "/WHEEL", wheel.encode()),
                            (dist + "/entry_points.txt", entry.encode())]
    record = "".join("%s,%s,%d\n" % (n, record_hash(b), len(b)) for n, b in content) + dist + "/RECORD,,\n"
    content.append((dist + "/RECORD", record.encode()))
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / ("welsi-%s-%s.whl" % (ver, tag))
    for old in out_dir.glob("welsi-*-%s.whl" % tag):     # one version per directory: the
        if old != path:                                  # Makefile and guest_demo.sh glob it
            old.unlink()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in content:
            info = zipfile.ZipInfo(name, EPOCH)
            info.external_attr = (0o755 if name.endswith(".so") else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    path.write_bytes(buf.getvalue())
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--lib", help="libwelsidev.so to bundle (platform wheel)")
    a = ap.parse_args()
    lib = Path(a.lib) if a.lib else None
    if lib is not None and not lib.is_file():
        sys.exit("build_wheel: %s not found (make -C pcie/sim lib)" % lib)
    p = build(Path(a.out), lib)
    with zipfile.ZipFile(p) as z:
        n = len(z.namelist())
    print("%s (%d files, %d bytes)" % (p, n, p.stat().st_size))


if __name__ == "__main__":
    main()
