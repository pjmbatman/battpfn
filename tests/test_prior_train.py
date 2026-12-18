"""Fast smoke tests of the priors, the simulator, table generation and training (CPU where possible).

    pytest tests/test_prior_train.py -q
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from battpfn import paths  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_configs_parse():
    for p in ("prior/battpfn", "prior/general_pfn", "train/battpfn", "train/general_pfn", "train/foundation_model"):
        cfg = yaml.safe_load(open(paths.CONFIGS / f"{p}.yaml"))
        assert isinstance(cfg, dict) and cfg
    tr = yaml.safe_load(open(paths.CONFIGS / "train/battpfn.yaml"))
    assert tr["steps"] == 40000 and tr["batch"] == 1024 and len(tr["episodes"]) == 7
    assert yaml.safe_load(open(paths.CONFIGS / "train/foundation_model.yaml"))["qc"] is False


def test_ocp_library():
    from battpfn.prior.ocp import load_library, blend
    lib = load_library()
    assert lib["U"].shape == (19, 256)
    assert set(lib["family"]) >= {"NMC", "LCO", "NCA", "LFP", "NaPE", "graphite", "SiOx", "hardcarbon"}
    assert np.all(np.diff(lib["U"], axis=1) < 0)                       # monotone decreasing in lithiation
    u = blend(lib["U"][0], lib["U"][1], 0.5)
    assert u.shape == (256,) and np.all(np.isfinite(u))


def test_sampler_deterministic():
    from battpfn.prior.sampler import sample_batch
    a = sample_batch(4, 3, seed=5)
    b = sample_batch(4, 3, seed=5)
    assert len(a["task_id"]) >= 12 and a["U_pe"].shape[1] == 256
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    assert set(np.unique(a["pe_family"])) <= {"NMC", "LCO", "NCA", "LFP", "NaPE"}
    assert np.all((a["T_amb"] >= 253.15) & (a["T_amb"] <= 328.15))


def test_simulator_cpu():
    from battpfn.prior.sampler import sample_batch
    from battpfn.prior.simulator import simulate
    P = sample_batch(2, 2, seed=1)
    out = simulate(P, J=3, device="cpu", seed=1)
    B = len(P["task_id"])
    assert out["Q_label"].shape == (B, 3) and out["Qdis_v"].shape == (B, 3, 64)
    ok = out["valid_init"]
    assert np.isfinite(out["Q_label"][ok, 0]).all()


def test_generic_prior_and_sampler(tmp_path):
    from battpfn.prior.generic import generate_generic
    from battpfn.model import Bank
    from battpfn.training.train import WorldSampler, sampler_options
    generate_generic(str(tmp_path), 40, seed=0, chunk=20, n_val=10, log=lambda s: None)
    files = sorted(str(p) for p in tmp_path.glob("tab*.npz"))
    assert len(files) == 2
    bank = Bank.from_files(files)
    cfg = yaml.safe_load(open(paths.CONFIGS / "train/general_pfn.yaml"))
    opts, _ = sampler_options(cfg["sampler"], cfg["loss"], bank, log=lambda s: None)
    smp = WorldSampler(bank, device="cpu", seed=1, C_max=5, relations=False, **opts)
    tok, stat, role, y, kind = smp.sample(8)
    assert tok.shape[:2] == (8, 5) and stat.shape == (8, 5, 21) and y.shape == (8, 20)


def test_train_few_steps_cpu(tmp_path):
    """Two training steps of the General PFN recipe on a tiny generic table set; the checkpoint loads for evaluation."""
    from battpfn.prior.generic import generate_generic
    from battpfn.training.train import train
    from battpfn.evaluation.evaluator import load_model
    generate_generic(str(tmp_path / "set0"), 30, seed=0, chunk=30, n_val=10, log=lambda s: None)
    cfg = yaml.safe_load(open(paths.CONFIGS / "train/general_pfn.yaml"))
    cfg.update(seed=0, steps=2, stop_after=None, batch=8, cmax=5, val_every=1, val_batches=1, d=48, L=1,
               tables=dict(train=["set0"], val="set0/val.npz"))
    out = tmp_path / "ck.pt"
    best = train(cfg, str(out), device="cpu", prior_root=tmp_path, log=lambda s: None)
    assert np.isfinite(best[0]) and out.exists()
    model, ck_cfg = load_model(str(out), device="cpu")
    assert ck_cfg["sampler"]["q_strict"] is True and ck_cfg["tables"]["val"] == "set0/val.npz"


@cuda
def test_generate_tiny_part(tmp_path):
    """End to end on one GPU: sample, simulate and build one small table through the worker processes."""
    from battpfn.prior.generate import generate, job
    jobs = [job(tmp_path, 0, 8, 11000, keep_raw=True, cycles=30)]          # short records keep the test fast
    assert generate(jobs, 18, gpus=["0"], n_workers=1)                     # first visible GPU
    z = np.load(tmp_path / "tab0.npz")
    assert z["S"].shape[1] == 21 and len(z["group"]) == len(z["end"])
    assert all(g.startswith("p0:") for g in z["group"].astype(str))
