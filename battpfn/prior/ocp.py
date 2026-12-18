"""Half-cell open-circuit-potential (OCP) library of the physics-informed prior.

The library (``battpfn/resources/ocp_library.npz``, shipped with the package) holds 19 literature OCP curves from
PyBaMM parameter sets: nine positive electrodes (NMC, LCO, NCA, LFP and a sodium-ion polyanion cathode) and ten
negative electrodes (graphite, a graphite / SiOx composite, hard carbon). Each curve is resampled onto a normalised
lithiation coordinate s in [0, 1] spanning the valid window of its parameter set and made monotone decreasing.

Optional rebuild (needs ``pybamm``)::

    python -m battpfn.prior.ocp --out_dir outputs/ocp

``extract_raw`` evaluates the OCP functions at 298.15 K; ``build_library`` applies the windows in ``ENTRIES``.
"""
import argparse
import json
import os

import numpy as np

from ..paths import RESOURCES

LIBRARY_PATH = os.path.join(RESOURCES, "ocp_library.npz")
N_S = 256                                       # points of the normalised lithiation grid
STO = np.linspace(0.001, 0.999, 999)            # stoichiometry grid of the raw curves
PARAMETER_SETS = ["Ai2020", "Chayambuka2022", "Chen2020", "Chen2020_composite", "Ecker2015", "Marquis2019",
                  "Mohtat2020", "NCA_Kim2011", "OKane2022", "ORegan2022", "Prada2013", "Ramadass2004", "Xu2019"]

# (raw curve, electrode, family, window lo, window hi, hysteresis-prone): windows = the parameter set's own
# stoichiometry window widened by ~0.03-0.05 and clipped where the curve is physical
ENTRIES = [
    ("Chen2020|pos",        "pos", "NMC", 0.24, 0.90, False),   # NMC811 (LG M50)
    ("Ecker2015|pos",       "pos", "NMC", 0.21, 0.95, False),   # Kokam NMC
    ("Mohtat2020|pos",      "pos", "NMC", 0.03, 0.92, False),   # NMC532
    ("Ai2020|pos",          "pos", "LCO", 0.41, 0.98, False),
    ("Ramadass2004|pos",    "pos", "LCO", 0.41, 0.885, False),
    ("Marquis2019|pos",     "pos", "LCO", 0.49, 0.97, False),
    ("NCA_Kim2011|pos",     "pos", "NCA", 0.32, 0.985, False),
    ("Prada2013|pos",       "pos", "LFP", 0.003, 0.98, True),
    ("Chayambuka2022|pos",  "pos", "NaPE", 0.225, 0.97, False),  # sodium-ion positive (Na3V2(PO4)2F3)
    ("Chen2020|neg",        "neg", "graphite", 0.003, 0.94, False),
    ("Ai2020|neg",          "neg", "graphite", 0.003, 0.90, False),
    ("Ecker2015|neg",       "neg", "graphite", 0.003, 0.90, False),
    ("Marquis2019|neg",     "neg", "graphite", 0.15, 0.97, False),
    ("Mohtat2020|neg",      "neg", "graphite", 0.001, 0.88, False),
    ("NCA_Kim2011|neg",     "neg", "graphite", 0.05, 0.80, False),
    ("OKane2022|neg",       "neg", "graphite", 0.003, 0.94, False),
    ("Ramadass2004|neg",    "neg", "graphite", 0.02, 0.91, False),
    ("Chen2020_composite|neg2", "neg", "SiOx", 0.003, 0.97, True),
    ("Chayambuka2022|neg",  "neg", "hardcarbon", 0.001, 0.97, False),
]

_LIB = None


def load_library(path=LIBRARY_PATH):
    """OCP library as a dict of arrays: s (N,), U (M, N), names, electrode ('pos' | 'neg'), family, hyst."""
    global _LIB
    if _LIB is None:
        with np.load(path) as d:
            _LIB = {k: d[k] for k in d.files}
    return _LIB


def blend(uA, uB, w):
    """Capacity-weighted blend of two electrode materials (mixed in potential, not in s): share w of material A."""
    s = np.linspace(0, 1, len(uA))
    vg = np.linspace(min(uA.min(), uB.min()), max(uA.max(), uB.max()), 2048)
    sA = np.interp(vg, uA[::-1], s[::-1])       # U decreasing in s -> invert on reversed arrays
    sB = np.interp(vg, uB[::-1], s[::-1])
    st = w * sA + (1 - w) * sB                  # decreasing in vg
    return np.interp(s, st[::-1], vg[::-1])


# ----------------------------------------------------------------------------------------- optional rebuild
def _eval_ocp(fn, sto, T=298.15):
    import inspect
    import pybamm
    if isinstance(fn, (int, float)):
        return np.full_like(sto, float(fn))
    nargs = len(inspect.signature(fn).parameters)
    x = pybamm.Vector(sto)
    args = [x] if nargs == 1 else [x, pybamm.Scalar(T)] if nargs == 2 else [x, pybamm.Scalar(T), pybamm.Scalar(1.0)][:nargs]
    out = fn(*args)
    if isinstance(out, pybamm.Symbol):
        out = out.evaluate()
    return np.asarray(out, dtype=float).reshape(-1)


def extract_raw():
    """Raw half-cell OCP curves U(sto) of the PyBaMM parameter sets at 298.15 K: {'<set>|<pos|neg|neg2>': U}."""
    import pybamm
    out = {}
    for name in PARAMETER_SETS:
        p = pybamm.ParameterValues(name)
        for el, keys in [("pos", ["Positive electrode OCP [V]"]),
                         ("neg", ["Negative electrode OCP [V]", "Primary: Negative electrode OCP [V]"]),
                         ("neg2", ["Secondary: Negative electrode OCP [V]"])]:
            key = next((k for k in keys if k in p.keys()), None)
            if key is None:
                continue
            try:
                out[f"{name}|{el}"] = _eval_ocp(p[key], STO)
            except Exception as e:                       # some sets lack an evaluable OCP: skipped
                print(f"{name}/{el}: skipped ({e})")
    return out


def _monotone_decreasing(u):
    """Running minimum from the left, then a tiny slope so the curve is strictly decreasing."""
    u = np.minimum.accumulate(u)
    return u - 1e-4 * np.linspace(0, 1, len(u))


def build_library(raw):
    """Library arrays from raw curves (dict as returned by extract_raw, or an npz with 'sto' and the curves)."""
    S = np.linspace(0.0, 1.0, N_S)
    sto = raw["sto"] if "sto" in raw else STO
    names, elec, fam, hyst, U = [], [], [], [], []
    for key, el, family, lo, hi, hy in ENTRIES:
        u = _monotone_decreasing(np.interp(lo + (hi - lo) * S, sto, raw[key]))
        names.append(key.split("|")[0] + ("_Si" if key.endswith("neg2") else ""))
        elec.append(el); fam.append(family); hyst.append(hy); U.append(u)
    return dict(s=S, U=np.stack(U), names=np.array(names), electrode=np.array(elec), family=np.array(fam),
                hyst=np.array(hyst))


def write_library(lib, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    np.savez(os.path.join(out_dir, "ocp_library.npz"), **lib)
    with open(os.path.join(out_dir, "ocp_library.json"), "w") as f:
        json.dump([dict(name=str(n), electrode=str(e), family=str(fm), hyst=bool(h), U0=float(u[0]), U1=float(u[-1]))
                   for n, e, fm, h, u in zip(lib["names"], lib["electrode"], lib["family"], lib["hyst"], lib["U"])],
                  f, indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild the OCP library from PyBaMM parameter sets (optional).")
    ap.add_argument("--out_dir", default="outputs/ocp", help="output folder for ocp_library.npz / .json")
    ap.add_argument("--raw", default=None, help="use saved raw curves (npz with 'sto' and '<set>|<electrode>') instead of PyBaMM")
    a = ap.parse_args(argv)
    if a.raw:
        with np.load(a.raw) as d:
            raw = {k: d[k] for k in d.files}
    else:
        raw = extract_raw()
        os.makedirs(a.out_dir, exist_ok=True)
        np.savez(os.path.join(a.out_dir, "ocp_raw.npz"), sto=STO, **raw)
    lib = build_library(raw)
    write_library(lib, a.out_dir)
    ref = load_library()
    dmax = float(np.abs(lib["U"] - ref["U"]).max())
    print(f"{len(lib['names'])} curves -> {a.out_dir}/ocp_library.npz; max |U - shipped U| = {dmax:.2e} V")


if __name__ == "__main__":
    main()
