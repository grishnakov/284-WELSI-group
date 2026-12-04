"""Import the w284 compiler (software/compiler, software/qvgg) and the assembler
(tools/assemble_prog.py), vendored or from the repository, unchanged.

qvgg/data.py imports torchvision and PIL at module level for its training pipeline, which the
runtime never uses (the guest has torch and numpy only). If they are not installed, they are
replaced by stub modules while qvgg loads; any use of the stubs raises ImportError. The stubs
are removed from sys.modules again afterwards, so other code still sees them as missing.
"""
from __future__ import annotations

import importlib
import sys
import threading
import types
from functools import lru_cache

from . import _paths

_lock = threading.RLock()


class _Missing(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise ImportError(f"{self.__name__} is not installed (welsi loaded qvgg without it); "
                          f"{self.__name__}.{name} is not available")


def _stub_missing(names):
    added = []
    for name in names:
        try:
            importlib.import_module(name)
        except ImportError:
            mod = _Missing(name)
            sys.modules[name] = mod
            added.append(name)
            parent, _, child = name.rpartition(".")
            if parent and parent in sys.modules:
                object.__setattr__(sys.modules[parent], child, mod)
    return added


@lru_cache(maxsize=1)
def modules() -> types.SimpleNamespace:
    """The compiler modules: backend, frontend, reference, models, ir, cycles, and the
    assembler module (asm)."""
    with _lock:
        _paths.setup_sys_path()
        added = _stub_missing(["torchvision", "torchvision.transforms", "PIL", "PIL.Image"])
        try:
            import qvgg.data  # noqa: F401  (pulls the optional imports while the stubs are in place)
            from compiler import backend, cycles, frontend, ir, models, reference
        finally:
            for name in added:
                sys.modules.pop(name, None)
        import assemble_prog
        return types.SimpleNamespace(backend=backend, cycles=cycles, frontend=frontend, ir=ir,
                                     models=models, reference=reference, asm=assemble_prog,
                                     stubbed=tuple(added))


def asm_module():
    """tools/assemble_prog.py as a module (the same one compiler.cycles uses)."""
    return modules().asm


@lru_cache(maxsize=1)
def inst_bits() -> dict:
    """core_defs.vh control-word fields: name -> (hi, lo), as the assembler reads them."""
    return dict(asm_module().load_defs())
