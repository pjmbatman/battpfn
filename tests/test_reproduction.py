"""Reproduction checks against the released files; skipped when data/weights, data/records or data/real are absent."""
import json
import pytest

from battpfn import paths

W0 = paths.WEIGHTS / "battpfn_s0.pt"
REC = paths.RECORDS / "eval" / "battpfn_s0" / "manufacturing.json"
need_weights = pytest.mark.skipif(not (W0.exists() and (paths.REAL / "Tongji").exists() and REC.exists()),
                                  reason="released weights, records and processed cells not installed")
need_records = pytest.mark.skipif(not REC.exists(), reason="released records not installed")

# main results table (Table 4), all use cases weighted equally, h = 10 EFC: SOH CRPS and log-EOL CRPS at k = 0, 2, 4
POOLED = {"battpfn": {0: (0.0166, 0.460), 2: (0.0100, 0.233), 4: (0.0090, 0.215)},
          "foundation_model": {0: (0.0270, 0.584), 2: (0.0108, 0.298), 4: (0.0104, 0.282)}}


@need_weights
def test_predict_reproduces_record():
    from battpfn import BattPFN, load_cells
    rec = json.load(open(REC))["rec"]
    r = next(x for x in rec if x["lab"] == "Tongji" and x["k"] == 2 and x["h"] == 10.0 and x["eol_pred"])
    cells = load_cells("Tongji", [r["q"]] + r["ctx"])
    pred = BattPFN.from_pretrained(W0).predict(cells[0], 10.0, cells[1:])
    assert pred.eol_quantiles[0.5] == pytest.approx(r["eol_pred"], rel=1e-4)


@need_weights
def test_evaluation_reproduces_record(tmp_path):
    from battpfn.data.registry import build_registry
    from battpfn.evaluation.run import evaluate
    rows = evaluate(W0, tmp_path / "m.json", use_cases=("manufacturing",), labs=["CALB"], registry=build_registry(),
                    log=lambda s: None)
    ref = {(r["q"], r["rep"], r["k"], r["jh"]): r for r in json.load(open(REC))["rec"] if r["lab"] == "CALB"}
    assert len(rows) == len(ref) > 0
    for r in rows:
        s = ref[(r["q"], r["rep"], r["k"], r["jh"])]
        for f in ("env_crps_soh", "crps_soh", "pfn_mae", "cov80"):
            assert r[f] == pytest.approx(s[f], abs=1e-5)


@need_records
def test_pooled_table_numbers():
    from battpfn.summary.build import load_runs, build_summary
    runs = load_runs(paths.RECORDS / "eval", ["battpfn", "general_pfn", "foundation_model"], [0], h=10.0, log=lambda s: None)
    S = build_summary(runs, B=200, log=lambda s: None)
    for m, P in POOLED.items():
        for k, (crps, ecrps) in P.items():
            r = S["panels"]["pooled|k<=4"]["methods"][m][k]
            assert round(r["crps_soh"]["est"], 4) == crps and round(r["crps_eol"]["est"], 3) == ecrps


@need_weights
def test_identifiable_reference_sets(tmp_path):
    """Current profile change (bracketing references), one institution, h = 10 EFC: the same episodes and scores as the
    released record."""
    from battpfn.data.registry import build_registry
    from battpfn.evaluation.run import evaluate
    rec = json.load(open(paths.RECORDS / "eval" / "battpfn_s0" / "current.json"))["rec"]
    lab = min({r["lab"] for r in rec}, key=lambda l: sum(r["lab"] == l for r in rec))
    rows = evaluate(W0, tmp_path / "c.json", use_cases=("current",), labs=[lab], h_keep=(10.0,), registry=build_registry(),
                    log=lambda s: None)
    ref = {(r["q"], r["rep"], r["k"], r["jh"]): r for r in rec if r["lab"] == lab and r["h"] == 10.0}
    assert len(rows) == len(ref) > 0
    for r in rows:
        s = ref[(r["q"], r["rep"], r["k"], r["jh"])]
        assert r["ctx"] == s["ctx"]
        for f in ("env_crps_soh", "crps_eol", "eol_w80"):
            assert r[f] == pytest.approx(s[f], abs=1e-5, nan_ok=True)
