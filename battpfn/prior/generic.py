"""Generic prior of the General PFN: random structural causal models with no battery knowledge.

One random MLP structural causal model (SCM) per task (TabPFN style); every column of the cell tables is read out of
random SCM nodes:

  - static vector S, level features FL, snapshot features FT and current-state features FC: random node readouts plus
    small observation noise (no curves, no level coordinate, no snapshot times);
  - 20 target columns T: independent random node readouts on independent wide log scales (no ordering between the
    columns, no lifetime range), censored at a generic per-cell end of record;
  - 10 % of the feature columns missing per task.

The tables have exactly the format of the physics-informed prior tables (T, end, FL, FT, S, lens, FC, EC, group,
family), so the General PFN uses the same network, tokens and training code as BattPFN; it learns relations between
columns only in context.

Files: <out_dir>/val.npz (n_val tasks) and <out_dir>/tab<c>.npz (chunks of `chunk` tasks, seeds [seed, c]).
"""
import os
import time

import numpy as np

from ..tokens import NF, NS

NL = 20                    # target columns (as the SOH levels of the physics tables)
NT = 3                     # snapshot rows
ACT = [
    np.tanh,
    lambda x: np.maximum(x, 0.0),
    np.sin,
    lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0))),
    lambda x: x,
    np.abs,
    lambda x: np.sign(x) * np.sqrt(np.abs(x)),
]


def run_scm(rng, m):
    """Sample one random MLP SCM and draw m i.i.d. rows; returns all node activations (m, N_nodes), standardised."""
    d0 = int(rng.integers(4, 13))
    L = int(rng.integers(2, 6))
    w = int(rng.integers(32, 97))
    w_scale = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    drop_p = float(rng.uniform(0.0, 0.6))          # random edge sparsity -> random DAG structure
    x = rng.normal(0.0, float(rng.uniform(0.5, 1.5)), (m, d0))
    nodes = [x]
    d = d0
    for _ in range(L):
        W = rng.normal(0.0, w_scale / np.sqrt(d), (d, w))
        if drop_p > 0.0:
            mask = rng.random((d, w)) >= drop_p
            W *= mask / max(1.0 - drop_p, 0.2)
        b = rng.normal(0.0, 0.5, w)
        act = ACT[int(rng.integers(len(ACT)))]
        nz = float(np.exp(rng.uniform(np.log(1e-3), np.log(0.3))))
        x = act(x @ W + b) + rng.normal(0.0, nz, (m, w))
        x = np.clip(x, -50.0, 50.0)
        nodes.append(x)
        d = w
    H = np.concatenate(nodes, axis=1)
    mu = H.mean(axis=0, keepdims=True)
    sd = H.std(axis=0, keepdims=True)
    return (H - mu) / np.where(sd > 1e-4, sd, 1.0)


def task(rng, tid):
    """One task (13-18 cells) in the cell-table format."""
    m = int(rng.integers(13, 19))
    H = run_scm(rng, m)
    nn = H.shape[1]
    S = (H[:, rng.integers(0, nn, NS)] + rng.normal(0.0, 0.05, (m, NS))).astype(np.float32)
    fl_idx = rng.integers(0, nn, (NL, NF))
    FL = (H[:, fl_idx] + rng.normal(0.0, 0.05, (m, NL, NF))).astype(np.float32)
    ft_idx = rng.integers(0, nn, (NT, NF))
    FT = (H[:, ft_idx] + rng.normal(0.0, 0.05, (m, NT, NF))).astype(np.float32)
    # targets: independent random node readouts, independent wide log-location / log-dispersion per column
    t_idx = rng.integers(0, nn, NL)
    Zt = H[:, t_idx] + rng.normal(0.0, 0.05, (m, NL))
    col_mu = rng.uniform(2.0, 10.0, (1, NL))
    col_sd = rng.uniform(0.2, 1.2, (1, NL))
    col_mu[0, -1] = rng.uniform(2.5, 10.0)         # last column: the training sampler needs a usable query window
    T_raw = np.exp(np.clip(col_mu + col_sd * Zt, 0.0, 12.0))
    # generic censoring (end of record)
    t_scale = np.maximum(np.median(T_raw, axis=1), T_raw[:, -1])
    end = np.maximum(t_scale * rng.uniform(0.5, 2.0, m), 6.0).astype(np.float32)
    T = np.where(T_raw <= end[:, None], T_raw, np.nan).astype(np.float32)
    FL[np.isnan(T)] = np.nan
    miss = rng.random(NF) < 0.1
    FL[..., miss] = np.nan
    fc_idx = rng.integers(0, nn, NF)
    FC = (H[:, fc_idx] + rng.normal(0.0, 0.05, (m, NF))).astype(np.float32)
    return dict(T=T, end=end, FL=FL, FT=FT, S=S, lens=np.ones(m, dtype=np.int64), FC=FC, EC=np.ones(m, dtype=np.float32),
                group=np.array([f"pscm{tid}"] * m), family=np.array(["PURE_SCM"] * m))


def write(path, tasks):
    cat = lambda k: np.concatenate([t[k] for t in tasks])
    np.savez(path, **{k: cat(k) for k in ("T", "end", "FL", "FT", "S", "lens", "FC", "EC", "group", "family")})


def generate_generic(out_dir, n_tasks, seed=0, chunk=10000, n_val=300, log=print):
    """Write val.npz and tab<c>.npz (resumable: existing chunks are skipped)."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    write(os.path.join(out_dir, "val.npz"), [task(rng, -1 - i) for i in range(n_val)])
    for c in range((n_tasks + chunk - 1) // chunk):
        path = os.path.join(out_dir, f"tab{c}.npz")
        if os.path.exists(path):
            log(f"skip {path}")
            continue
        crng = np.random.default_rng([seed, c])
        write(path, [task(crng, c * chunk + i) for i in range(min(chunk, n_tasks - c * chunk))])
        log(f"wrote {path} ({time.time() - t0:.0f}s)")
