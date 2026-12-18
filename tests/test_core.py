"""Unit tests that need no data: scores, estimator, use-case rules, network, record conversion."""
import json, os, sys
import numpy as np
import pandas as pd
import pytest
import torch

from battpfn.evaluation.decode import crps_bar, crps_bar_cens, eol
from battpfn.evaluation.usecases import grng
from battpfn.data.registry import change_class, name_nominal, apply_rate_fixes
from battpfn.summary.estimator import boot, gb_mean, panel_rows, boot_median_draws
from battpfn.model import PFN, P_TOK, NL, make_borders
from battpfn.tokens import NF, NS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _numeric_crps(borders, p, y, n=200001):
    z = np.linspace(min(borders[0], y) - 1, max(borders[-1], y) + 1, n)
    F = np.interp(z, borders, np.r_[0, np.cumsum(p)] / np.sum(p))
    trap = getattr(np, "trapezoid", None) or np.trapz
    return trap((F - (z >= y)) ** 2, z)


def test_crps_bar_matches_numerical_integral():
    rng = np.random.default_rng(0)
    b = np.sort(rng.uniform(-2, 4, 17)); p = rng.random(16)
    for y in (-3.0, 0.3, 1.7, 5.0):
        assert abs(crps_bar(b, p, y) - _numeric_crps(b, p, y)) < 1e-4


def test_censored_crps_is_part_of_crps():
    rng = np.random.default_rng(1)
    b = np.sort(rng.uniform(0, 3, 9)); p = rng.random(8)
    assert 0 <= crps_bar_cens(b, p, 1.0) <= crps_bar(b, p, 1.0)


def test_eol_interpolates_first_crossing():
    efc = np.arange(10.0); soh = 1 - 0.03 * efc
    assert abs(eol(efc, soh) - 20 / 3) < 1e-9
    assert np.isnan(eol(efc, np.ones(10)))


def test_protocol_difference_classes():
    assert change_class(["charge_rate", "rest"]) == "current"
    assert change_class(["temperature"]) == "temperature"
    assert change_class(["temperature", "charge_rate"]) == "mixed"
    assert change_class([]) == "same"


def test_nominal_names_and_rate_correction():
    a = name_nominal("SNL_18650_NMC_25C_0-100_0.5-1C_a"); b = name_nominal("SNL_18650_NMC_35C_0-100_0.5-1C_a")
    assert a is not None and b is not None and a != b
    cells = [dict(meta=dict(name="SNL_18650_NMC_15C_0-100_0.5-3C_a", c_dis=3.0, c_ch=0.5)),
             dict(meta=dict(name="SNL_18650_NCA_35C_0-100_0.5-1C_b", c_dis=0.5, c_ch=0.5)),
             dict(meta=dict(name="SNL_18650_NMC_25C_0-100_0.5-1C_a", c_dis=1.0, c_ch=0.5))]
    F = apply_rate_fixes(cells)
    assert set(F) == {cells[0]["meta"]["name"], cells[1]["meta"]["name"]}
    assert cells[0]["meta"]["c_dis"] == pytest.approx(2.7) and cells[0]["meta"]["c_ch"] == pytest.approx(0.45)
    assert cells[1]["meta"]["c_dis"] == 1.0 and cells[2]["meta"]["c_dis"] == 1.0


def test_random_streams_are_per_design():
    assert grng(1, "A").random() == grng(1, "A").random() != grng(1, "B").random()


def _toy_rows():
    rows = []
    for g, n in (("d1", 2), ("d2", 5)):
        for c in range(n):
            for jh in (1, 2):
                rows.append(dict(case="manufacturing", group=g, q=f"{g}c{c}", rep=0, k=0, kmax=4, jh=jh,
                                 x=float(c + (g == "d2"))))
    return pd.DataFrame(rows)


def test_design_balanced_mean_and_bootstrap():
    d = _toy_rows()
    # cell means: d1 -> 0, 1 (mean 0.5); d2 -> 1..5 (mean 3); design-balanced mean 1.75
    assert gb_mean(d, "x") == pytest.approx(1.75)
    b1, b2 = boot(d, "x", B=500), boot(d, "x", B=500)
    assert b1 == b2 and b1["est"] == pytest.approx(1.75) and b1["lo"] <= 1.75 <= b1["hi"]
    est, _ = boot_median_draws(d, "x", 0)
    assert np.isfinite(est)


def test_panel_rows_keep_k0_once():
    d = _toy_rows()
    d = pd.concat([d, d.assign(rep=1), d.assign(k=1)], ignore_index=True)
    p = panel_rows(d, "manufacturing", (0, 1))
    assert (p.k == 0).sum() == len(_toy_rows())


def test_network_output_shape():
    borders = make_borders(torch.linspace(-1, 3, 1000))
    norm = {k: torch.zeros(n) if k.endswith("med") else torch.ones(n)
            for k, n in (("f_med", NF), ("f_iqr", NF), ("s_med", NS), ("s_iqr", NS), ("e_med", 1), ("e_iqr", 1))}
    m = PFN(borders, norm, d=32, L=2, H=2, n_rel=4).eval()
    B, C = 2, 3
    tok = torch.randn(B, C, P_TOK - 1, NF + 5); stat = torch.randn(B, C, NS)
    role = torch.tensor([[2, 1, 1], [2, 1, 0]])
    with torch.no_grad():
        lg = m(tok, stat, role)
    assert lg.shape == (B, NL, len(borders) - 1)
    q = m.quantiles(lg[0], (0.1, 0.5, 0.9))
    assert torch.all(q[:, 0] <= q[:, 1]) and torch.all(q[:, 1] <= q[:, 2])


def test_record_conversion(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import pack_release_assets as P
    P.CONV.update(use_cases={"a1": "manufacturing", "a2": "current", "a3": "temperature"}, require_field={"a2": "p2"},
                  row_drop=r"^(split|.*_old)$")
    rec = [dict(part="a1", case="a1", split="X", k=0, rep=0, jh=0, h=10.0, mae_old=1.0, q="a"),
           dict(part="a1", case="a1", split="X", k=0, rep=1, jh=0, h=10.0, mae_old=1.0, q="a"),   # repeated k = 0: dropped
           dict(part="a2", case="a2", k=1, rep=0, jh=0, h=10.0, q="b"),          # required field missing: dropped
           dict(part="a3", case="a3", p2="t", k=1, rep=0, jh=0, h=10.0, q="c"),
           dict(part="a4", case="a4", k=1, rep=0, jh=0, h=10.0, q="d")]          # not released
    src = tmp_path / "in.json"; json.dump(dict(meta=dict(ckpt="x/y.pt", groups={"g": dict(split="X", lab="L", family="F")}),
                                               rec=rec), open(src, "w"))
    n = P.convert_records([str(src)], str(tmp_path / "out.json"))
    J = json.load(open(tmp_path / "out.json"))
    assert n == 2 and [r["case"] for r in J["rec"]] == ["manufacturing", "temperature"]
    assert all("split" not in r and "mae_old" not in r for r in J["rec"])
    assert "ckpt" not in J["meta"] and J["meta"]["groups"] == {"g": dict(lab="L", family="F")}
