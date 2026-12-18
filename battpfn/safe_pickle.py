"""Load BatteryLife .pkl files with a strict allowlist: plain containers plus numpy's own scalar / array reconstruction
helpers. Any other global is refused, so a pickle cannot run code."""
import pickle
import numpy as np

_ALLOWED = {
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "dtype"), ("numpy", "ndarray"),
}


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in _ALLOWED:
            mod = module.replace("numpy.core.", "numpy._core.") if hasattr(np, "_core") else module
            return super().find_class(mod, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load(path):
    with open(path, "rb") as f:
        return _Restricted(f).load()
