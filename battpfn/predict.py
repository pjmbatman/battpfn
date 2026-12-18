"""Predict the SOH trajectory and the end of life (EOL, SOH 0.8) of a cell from its first cycles and k reference cells.

Python:
    from battpfn import BattPFN, load_cells
    cells = load_cells("Tongji")                               # processed cells of one dataset (data/real/Tongji)
    model = BattPFN.from_pretrained("data/weights/battpfn_s0.pt")
    pred = model.predict(cells[0], h=10, references=cells[1:3])  # first 10 EFC of the query cell, two reference cells
    pred.soh_quantiles[0.5]       # median SOH at pred.efc
    pred.eol_quantiles            # {0.1: ..., 0.5: ..., 0.9: ...} in EFC
    pred.eol_cdf(500.0)           # P(EOL <= 500 EFC)

Command line:
    battpfn-predict --dataset Tongji --cell <name> --h 10 --references <name>,<name> --plot prediction.png
"""
import argparse, json, os
from dataclasses import dataclass, field
import numpy as np
import torch

from . import paths
from .cells import real_cells
from .data.registry import load_meta_fixes
from .evaluation.decode import crossing_cdf_grid, soh_quantiles, eol
from .evaluation.evaluator import load_model, default_device
from .features import soh_anchor
from .model import Bank, Sampler2, NL
from .tokens import cell_table

RELATION = {"same_design": 1, "other_design": 2}     # relation of the reference cells to the query cell


def load_cells(dataset, names=None, root=None, qc=True):
    """Processed cells of one dataset (full-depth cycling; quality rules applied as in the paper). names: keep these."""
    root = str(root or paths.REAL)
    fixes = load_meta_fixes(os.path.join(root, "meta_fixes.json")) if os.path.exists(os.path.join(root, "meta_fixes.json")) else None
    cells = real_cells(root, [dataset], meta_fixes=fixes, qc=qc)
    if names is not None:
        by = {c["meta"]["name"]: c for c in cells}
        missing = [n for n in names if n not in by]
        if missing: raise KeyError(f"cells not found in {dataset}: {missing}")
        cells = [by[n] for n in names]
    return cells


@dataclass
class Prediction:
    """Predictive distribution of one query cell observed up to h EFC."""
    h: float
    efc: np.ndarray                      # future EFC grid
    soh_quantiles: dict                  # quantile level -> SOH at efc
    eol_quantiles: dict                  # quantile level -> EOL (EFC); NaN if the cell already passed SOH 0.8
    observed: tuple = field(repr=False)  # (efc, soh) of the record up to h
    _logits: torch.Tensor = field(repr=False, default=None)
    _model: object = field(repr=False, default=None)

    def eol_cdf(self, t):
        """P(EOL <= t) for EFC values t > h."""
        t = np.atleast_1d(np.asarray(t, float))
        y = torch.as_tensor(np.log(np.maximum(t, self.h * 1.0001) / self.h), dtype=torch.float32, device=self._logits.device)
        with torch.no_grad():
            F = self._model.cdf(self._logits[-1:].expand(len(t), -1), y).cpu().numpy()
        return F if F.size > 1 else float(F[0])


class BattPFN:
    """Trained BattPFN (or general PFN) network with an in-context prediction interface."""

    def __init__(self, model, device=None):
        self.model, self.device = model, device or default_device()

    @classmethod
    def from_pretrained(cls, path, device=None):
        device = device or default_device()
        return cls(load_model(path, device)[0], device)

    def predict(self, query, h, references=(), relation="same_design", efc=None, quantiles=(0.1, 0.5, 0.9)):
        """Prediction for `query` observed up to h EFC with the reference cells in context.
        relation: 'same_design' (same material and design) or 'other_design' (same material, another design).
        efc: future EFC grid (default: 200 log-spaced points from h to the 95 % quantile of the EOL).
        SOH quantiles are given down to SOH 0.8 (below it the value is the EOL threshold)."""
        cells = [query] + list(references)
        bank = Bank([cell_table(c) for c in cells]); smp = Sampler2(bank)
        dev = self.device
        tq = smp.row(0, bank.end[0], float(h))[0]
        C = len(cells)
        tok = np.zeros((1, C, *tq.shape), np.float32); stat = np.zeros((1, C, bank.S.shape[1]), np.float32)
        role = np.zeros((1, C), np.int64)
        tok[0, 0], stat[0, 0], role[0, 0] = tq, bank.S[0], 2
        for i in range(1, C):
            tok[0, i] = smp.row(i, bank.end[i], None)[0]; stat[0, i] = bank.S[i]; role[0, i] = 1
        T = lambda a: torch.as_tensor(a, device=dev)
        rel = None
        if getattr(self.model, "rel", None) is not None:
            rel = torch.where(T(role) == 1, RELATION.get(relation, relation), 0)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg = self.model(T(tok), T(stat), T(role), rel)[0].float()
        cy = query["cyc"]
        jh = int(np.searchsorted(cy["efc"], h * 1.0001, side="right") - 1)
        anchor = soh_anchor(cy["soh"], jh)
        T_obs = bank.T[0]; seen = np.isfinite(T_obs) & (T_obs <= h)
        with torch.no_grad():
            qy = self.model.quantiles(lg[-1:], tuple(quantiles))[0].cpu().numpy()
            q95 = float(h * np.exp(self.model.quantiles(lg[-1:], (0.95,))[0, 0].item()))
        if efc is None:                                   # up to the 95 % quantile of the EOL
            efc = np.geomspace(h * 1.01, max(5 * h, q95 if np.isfinite(q95) and not seen[-1] else 30 * h), 200)
        efc = np.asarray(efc, float)
        with torch.no_grad():
            tt = T(np.log(np.maximum(efc, h * 1.0001) / h).astype(np.float32))
            Pk = self.model.cdf(lg[None].expand(len(efc), -1, -1), tt[:, None].expand(-1, NL)).cpu().numpy()
            Pk[:, seen] = 1.0
            Pk = np.minimum.accumulate(Pk, axis=1)
            tg, Fg = crossing_cdf_grid(self.model, lg, h, seen)
            Q = soh_quantiles(Pk, efc, h, anchor, tg, Fg, tuple(quantiles))
        eq = h * np.exp(qy) if not seen[-1] else np.full(len(quantiles), np.nan)
        obs = cy["efc"] <= h * 1.0001
        return Prediction(h=float(h), efc=efc, soh_quantiles={q: Q[:, i] for i, q in enumerate(quantiles)},
                          eol_quantiles={q: float(eq[i]) for i, q in enumerate(quantiles)},
                          observed=(cy["efc"][obs], cy["soh"][obs]), _logits=lg, _model=self.model)


def plot(pred, query=None, path="prediction.png"):
    """SOH fan (10-90 % band and median) and EOL distribution; the measured future is drawn when `query` is given."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw=dict(width_ratios=(1.6, 1)))
    lo, md, hi = (np.where(pred.soh_quantiles[q] >= 0.8, pred.soh_quantiles[q], np.nan) for q in (0.1, 0.5, 0.9))
    lo = np.where(np.isfinite(hi) & ~np.isfinite(lo), 0.8, lo)
    a.fill_between(pred.efc, lo, hi, color="#9ecae1", label="80 % interval")
    a.plot(pred.efc, md, color="#08519c", label="median")
    a.plot(*pred.observed, "k.", ms=3, label=f"observed (first {pred.h:g} EFC)")
    if query is not None:
        e, s = query["cyc"]["efc"], query["cyc"]["soh"]; f = e > pred.h
        a.plot(e[f], s[f], ".", color="0.6", ms=2, label="measured future")
    a.axhline(0.8, color="0.5", lw=0.8, ls="--")
    a.set(xlabel="EFC", ylabel="SOH", ylim=(0.75, 1.02)); a.legend(frameon=False, fontsize=7)
    t = np.geomspace(pred.h * 1.01, pred.efc[-1], 41); F = pred.eol_cdf(t)    # probability per log-EFC bin
    b.stairs(np.diff(F), t, fill=True, color="#9ecae1"); b.set_xscale("log")
    for q, v in pred.eol_quantiles.items():
        b.axvline(v, color="#08519c", lw=0.8, ls="-" if q == 0.5 else ":")
    if query is not None:
        true = eol(query["cyc"]["efc_all"], query["cyc"]["soh_all"])
        if np.isfinite(true): b.axvline(true, color="k", lw=0.8, label="measured EOL"); b.legend(frameon=False, fontsize=7)
    b.set(xlabel="EOL (EFC, log scale)", ylabel="probability", yticks=[])
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description="BattPFN prediction for one cell (SOH trajectory and EOL).")
    ap.add_argument("--dataset", required=True, help="dataset folder under data/real, e.g. Tongji")
    ap.add_argument("--cell", required=True, help="query cell name")
    ap.add_argument("--h", type=float, default=10.0, help="prediction start: EFC observed of the query cell")
    ap.add_argument("--references", default="", help="comma-separated reference cell names (same dataset)")
    ap.add_argument("--relation", default="same_design", choices=sorted(RELATION))
    ap.add_argument("--weights", default=str(paths.WEIGHTS / "battpfn_s0.pt"))
    ap.add_argument("--plot", default=None, help="write a figure (PNG/PDF)")
    ap.add_argument("--json", default=None, help="write the quantiles as JSON")
    a = ap.parse_args(argv)
    refs = [r for r in a.references.split(",") if r]
    cells = load_cells(a.dataset, [a.cell] + refs)
    pred = BattPFN.from_pretrained(a.weights).predict(cells[0], a.h, cells[1:], relation=a.relation)
    true = eol(cells[0]["cyc"]["efc_all"], cells[0]["cyc"]["soh_all"])
    print(f"query {a.cell}, first {a.h:g} EFC, {len(refs)} reference cell(s)")
    print("EOL (EFC at SOH 0.8): " + ", ".join(f"q{int(q * 100)} {v:.0f}" for q, v in pred.eol_quantiles.items())
          + (f"; measured {true:.0f}" if np.isfinite(true) else "; not reached in the record"))
    if a.json:
        json.dump(dict(h=pred.h, efc=pred.efc.tolist(), soh_quantiles={str(q): v.tolist() for q, v in pred.soh_quantiles.items()},
                       eol_quantiles={str(q): v for q, v in pred.eol_quantiles.items()}), open(a.json, "w"))
    if a.plot:
        print("figure:", plot(pred, cells[0], a.plot))


if __name__ == "__main__":
    main()
