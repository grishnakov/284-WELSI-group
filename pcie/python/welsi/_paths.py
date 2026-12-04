"""Where the compiler, the assembler, core_defs.vh, the checkpoints and libwelsidev live.

Two layouts, the same relative paths in both:

  wheel  welsi/_vendor/{software/compiler, software/qvgg, tools/assemble_prog.py and the tools/
         modules it imports (static_sched.py), hardware/rtl/core_defs.vh}, copied from the
         repository at build time (unchanged)
  repo   the repository this checkout of pcie/python sits in (development, tests)

$WELSI_ROOT overrides both (a directory with the same layout). The vendored tree mirrors the
repository so that the vendored modules find each other with their own relative paths
(compiler/cycles.py: parents[2]/tools; tools/assemble_prog.py: ../hardware/rtl/core_defs.vh).
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

PKG = Path(__file__).resolve().parent
VENDOR = PKG / "_vendor"


def _has_tree(d: Path) -> bool:
    return ((d / "software" / "compiler" / "backend.py").is_file()
            and (d / "tools" / "assemble_prog.py").is_file()
            and (d / "hardware" / "rtl" / "core_defs.vh").is_file())


@lru_cache(maxsize=1)
def repo_root() -> Path | None:
    """The repository that contains this source tree (None when installed from the wheel)."""
    for d in PKG.parents:
        if _has_tree(d) and (d / "pcie").is_dir():
            return d
    return None


@lru_cache(maxsize=1)
def base() -> Path:
    """The directory whose software/, tools/ and hardware/ the runtime uses."""
    env = os.environ.get("WELSI_ROOT")
    if env:
        if not _has_tree(Path(env)):
            raise FileNotFoundError(f"$WELSI_ROOT={env} has no software/compiler, tools/assemble_prog.py "
                                    "and hardware/rtl/core_defs.vh")
        return Path(env).resolve()
    if _has_tree(VENDOR):
        return VENDOR
    r = repo_root()
    if r is None:
        raise FileNotFoundError("welsi: no vendored compiler (welsi/_vendor) and not inside the repository")
    return r


def vendored() -> bool:
    return base() == VENDOR


def setup_sys_path() -> Path:
    """Put <base>/software (packages `compiler`, `qvgg`) and <base>/tools (`assemble_prog`,
    `static_sched`) on sys.path, in front, once."""
    b = base()
    for p in (b / "tools", b / "software"):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    return b


def checkpoints_dir() -> Path:
    return base() / "software" / "compiler" / "checkpoints"


def core_defs() -> Path:
    return base() / "hardware" / "rtl" / "core_defs.vh"


def bundled_lib() -> Path:
    """libwelsidev.so shipped inside a platform wheel (welsi/_lib/)."""
    return PKG / "_lib" / "libwelsidev.so"


def repo_lib() -> Path | None:
    r = repo_root()
    return r / "pcie" / "build" / "sim" / "libwelsidev.so" if r else None


def repo_include() -> Path | None:
    r = repo_root()
    return r / "pcie" / "include" if r else None


def cifar_root(data=None) -> Path:
    """Directory holding cifar-10-batches-py: `data`, else $W284_CIFAR_ROOT, else the
    repository's software/data, else ./data."""
    if data is None:
        data = os.environ.get("W284_CIFAR_ROOT")
    if data is None:
        r = repo_root()
        data = r / "software" / "data" if r else Path("data")
    return Path(data)
