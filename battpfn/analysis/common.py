"""Shared helpers of the figure-input producers: model loading, dense predictive SOH bands, record I/O."""
import argparse, json, os
from pathlib import Path

import numpy as np
import torch

from .. import paths
from ..features import soh_anchor
from ..model import NL
from ..evaluation.decode import crossing_cdf_grid, soh_quantiles
from ..evaluation.evaluator import default_device

ORDER = ["NMC", "NCA", "LFP", "LCO", "LCO-NMC", "NMC-NCA", "Na"]       # chemistry order of the figures
USE_CASES = ("manufacturing", "formation", "current", "temperature")  # pooled use cases (equal weight)


def r4(a, d=4):
    """Round an array to d decimals for JSON; non-finite values become None."""
    return [None if x is None or not np.isfinite(x) else round(float(x), d) for x in np.asarray(a, float)]


def down(e, s, n=150):
    """At most n evenly spaced points of a measured trajectory (EFC, SOH)."""
    e, s = np.asarray(e, float), np.asarray(s, float)
    ok = np.isfinite(e) & np.isfinite(s); e, s = e[ok], s[ok]
    if len(e) > n:
        k = np.unique(np.linspace(0, len(e) - 1, n).astype(int)); e, s = e[k], s[k]
    return r4(e, 1), r4(s)


def predictive_band(ev, model, qi, ctx, h, jh, tmax, n=110, alphas=(0.1, 0.5, 0.9)):
    """Predicted SOH quantiles on a dense EFC grid h..tmax and the EOL (EFC at SOH 0.8) quantiles; same model call and
    decoding as Evaluator.episode. tmax None: EOL quantiles only. Returns (band or None, EOL quantiles)."""
    bank, dev = ev.bank, ev.device
    cy = ev.cells[qi]["cyc"]; anchor = soh_anchor(cy["soh"], jh)
    lg = ev.predict_logits(qi, ctx, h, model)
    with torch.no_grad():
        T_obs = bank.T[qi]; seen = np.isfinite(T_obs) & (T_obs <= h)
        qy = model.quantiles(lg[-1:], alphas)[0].cpu().numpy()
        T80q = h * np.exp(qy) if not seen[-1] else np.array([T_obs[-1]] * len(alphas))
        if tmax is None:
            return None, T80q
        tg = np.linspace(h, tmax, n)[1:]
        tt = torch.as_tensor(np.log(tg / h), device=dev, dtype=torch.float32)
        Pk = model.cdf(lg[None, :, :].expand(len(tg), -1, -1), tt[:, None].expand(-1, NL)).cpu().numpy()
        Pk[:, seen] = 1.0; Pk = np.minimum.accumulate(Pk, axis=1)
        tgr, Fg = crossing_cdf_grid(model, lg, h, seen)
        Q = soh_quantiles(Pk, tg, h, anchor, tgr, Fg, alphas)
    keys = {0.1: "q10", 0.5: "q50", 0.9: "q90"}
    band = dict(t=r4(np.r_[h, tg], 1), **{keys[a]: r4(np.r_[anchor, Q[:, i]]) for i, a in enumerate(alphas)})
    return band, T80q


def weights(name):
    """Checkpoint path of a released model, e.g. 'battpfn_s0' -> data/weights/battpfn_s0.pt."""
    p = paths.WEIGHTS / (name if name.endswith(".pt") else name + ".pt")
    if not p.exists():
        raise FileNotFoundError(f"{p} not found (scripts/download_weights.py, or train it with scripts/03 / 04)")
    return p


def records_dir(arg=None):
    return Path(arg) if arg else paths.RECORDS


def load_record(records, method, use_case, seed=0, kind="eval"):
    """Rows of one record file <records>/<kind>/<method>_s<seed>/<use_case>.json (list of dicts)."""
    p = Path(records) / kind / f"{method}_s{seed}" / f"{use_case}.json"
    return json.loads(p.read_text())["rec"]


def load_summary(run, records=None):
    """Summary of scripts/06 (outputs/summary/<run>/summary.json, else the bundled <records>/summary/<run>/summary.json)."""
    for p in (paths.OUTPUTS / "summary" / run / "summary.json", records_dir(records) / "summary" / run / "summary.json"):
        if p.exists():
            return json.loads(p.read_text())
    raise FileNotFoundError(f"summary run '{run}' not found (python scripts/06_summarise_tables.py)")


def write_json(obj, path, compact=True):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":") if compact else None, indent=None if compact else 1,
                               default=float, ensure_ascii=False))
    return path


def cli(doc, default_out):
    """Common command line: --records (bundle root), --out (output file), --device."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", default=None, help="records bundle (default data/records)")
    ap.add_argument("--out", default=None, help=f"output file (default <records>/analysis/{default_out})")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    return ap


def out_path(a, default_out):
    return Path(a.out) if a.out else records_dir(a.records) / "analysis" / default_out


def setup_device(a):
    if a.device:
        os.environ["BATTPFN_DEVICE"] = a.device
    return default_device()
