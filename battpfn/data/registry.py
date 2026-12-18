"""Evaluation registry of the real cells: institution, design, protocol and the protocol comparison rules.

  institution  MICH + MICH_EXP = UMich, MATR + Stanford + Stanford_2 = Stanford, ...
  design       cell type, production lot or deliberate process variant of one institution (XJTU 2C, 3C lot a, 3C lot b;
               UMich baseline vs fast formation; CALCE CS2 vs CX2; Na-ion test campaigns)
  protocol     full extracted cycling protocol (CC stages and switch points, discharge stages, CV cut-off, rests, voltage
               window, temperature, DoD); ISU_ILCC: the G index of the cell name
"""
import collections, glob, json, os, re
import numpy as np

from .. import paths

# BatteryLife subsets used for evaluation (ZN-coin is not used)
DATASETS = ["CALB", "CALCE", "HNEI", "HUST", "ISU_ILCC", "MATR", "MICH", "MICH_EXP", "NA-ion", "RWTH", "SDU", "SNL",
            "Stanford", "Stanford_2", "Tongji", "UL_PUR", "XJTU"]
LAB = {"CALB": "CALB", "CALCE": "UMD-CALCE", "HNEI": "HNEI", "HUST": "HUST", "ISU_ILCC": "IowaState", "MATR": "Stanford",
       "MICH": "UMich", "MICH_EXP": "UMich", "NA-ion": "BatteryLife-Na", "RWTH": "RWTH", "SDU": "SDU", "SNL": "SNL",
       "Stanford": "Stanford", "Stanford_2": "Stanford", "Tongji": "Tongji", "UL_PUR": "UL-Purdue", "XJTU": "XJTU"}
INSTITUTIONS = sorted(set(LAB.values()))


def design_of(ds, name, family):
    """(design id, formation_known). Designs separate cell types, production lots and deliberate process variants."""
    if ds == "XJTU":
        m = re.match(r"XJTU_(\d)C_battery-(\d+)", name); b, n = m.group(1), int(m.group(2))
        return ("XJTU-2C" if b == "2" else ("XJTU-3C-lot-a" if n <= 8 else "XJTU-3C-lot-b")), True
    if ds == "MICH":
        return ("MICH-2.36Ah-BLform" if "BLForm" in name else "MICH-2.36Ah-MCform"), True
    if ds == "MICH_EXP":
        return "MICH-5Ah", True
    if ds == "CALCE":
        return ("CALCE-CS2" if "_CS2_" in name else "CALCE-CX2"), True
    if ds == "NA-ion":
        return ("Na-270040" if "270040" in name else "Na-DefaultGroup"), True
    if ds == "Tongji":
        return name.split("_")[0], True                       # Tongji1 (NCA) / Tongji2 (NMC) / Tongji3 (NMC-NCA)
    if ds == "SNL":
        return f"SNL-{family}", True
    if ds in ("Stanford", "Stanford_2"):
        return "Stanford-NMC532-0.24Ah", False                # every cell had its own formation protocol (not in data)
    if ds == "SDU":
        return "SDU-NMC532-2.4Ah", False                      # formation / prior history differs per cell, not in data
    return ds, True


def load_meta_fixes(path=None):
    path = path or paths.REAL / "meta_fixes.json"
    if not os.path.exists(path):
        return {}, {}
    J = json.load(open(path))
    return ({n: v["set"] for n, v in J["cells"].items() if v.get("set")},
            {n: v.get("protocol", {}) for n, v in J["cells"].items()})


def load_protocols(path=None):
    """Extracted protocol of every cell (scripts/01_prepare_real_cells.py), {cell name: protocol dict or None}."""
    return dict(json.load(open(path or paths.REAL / "protocols.json")))


def proto_record(meta, P, proto_fix):
    """Full protocol of one cell (dict) incl. temperature, DoD and its source."""
    name, ds = meta["name"], meta["dataset"]
    T = meta["T_amb_K"] - 273.15
    if ds == "ISU_ILCC":
        g = int(re.match(r"ISU-ILCC_G(\d+)C", name).group(1))
        return dict(kind="isu", G=g, T=T, dod=meta["dod"], c_ch_eff=meta["c_ch"], c_dis_eff=meta["c_dis"], source="ISU G index")
    p = P.get(name)
    src = "extracted"
    if p is None and ds == "Stanford":                        # Stanford Ref_* cells: raw not available; README: same
        p = P.get("Stanford_Nova_Regular_100"); src = "README (identical cycling protocol to Stanford_2)"
    if p is None:
        return None
    r = dict(p); r.update(proto_fix.get(name, {}))
    r.update(kind="full", T=T, dod=meta["dod"], source=src)
    if ds == "HUST":                                          # README: 77 cells, 77 protocols (unique multi-stage discharge)
        r["uid"] = name
    return r


def _close(a, b, rel=0.08, ab=0.03):
    return abs(a - b) <= rel * max(abs(a), abs(b)) + ab


def proto_diff(a, b):
    """List of protocol factors that differ between two protocol records ([] = identical protocol; None = unknown)."""
    if a is None or b is None:
        return None
    f = []
    if abs(a["T"] - b["T"]) > 0.5: f.append("temperature")
    if abs(a["dod"] - b["dod"]) > 0.05: f.append("DoD")
    if a["kind"] == "isu" or b["kind"] == "isu":
        if a["kind"] != b["kind"]: return None
        if a["G"] == b["G"]: return f
        if abs(np.log(a["c_ch_eff"] / b["c_ch_eff"])) > 0.08: f.append("charge_rate")
        if abs(np.log(a["c_dis_eff"] / b["c_dis_eff"])) > 0.08: f.append("discharge_rate")
        return f or ["ISU protocol group (G)"]
    if any(not _close(x, y) for x, y in zip(a["c_ch"], b["c_ch"])): f.append("charge_rate")
    if any((x == 9.0) != (y == 9.0) or (x != 9.0 and abs(x - y) > 0.06) for x, y in zip(a["e_ch"], b["e_ch"])):
        f.append("charge_switch_point")
    ca, cb = a["c_cut"] < 50, b["c_cut"] < 50
    if ca != cb or (ca and not _close(a["c_cut"], b["c_cut"], 0.35, 0.02)): f.append("CV_cutoff")
    if any(not _close(x, y) for x, y in zip(a["c_dis_st"], b["c_dis_st"])) or not _close(a["c_dis"], b["c_dis"]):
        f.append("discharge_rate")
    if any((x == 9.0) != (y == 9.0) or (x != 9.0 and abs(x - y) > 0.06) for x, y in zip(a["e_dis"], b["e_dis"])):
        f.append("discharge_switch_point")
    if (a["c_cut_d"] < 50) != (b["c_cut_d"] < 50): f.append("discharge_CV")
    if a.get("uid", 0) != b.get("uid", 0) and "discharge_rate" not in f: f.append("discharge_profile(README: unique per cell)")
    if abs(a["V_max"] - b["V_max"]) > 0.03: f.append("V_max")
    if abs(a["V_min"] - b["V_min"]) > 0.06: f.append("V_min")
    if any(abs(a[k] - b[k]) > max(0.034, 0.3 * max(a[k], b[k])) for k in ("t_rest1", "t_rest2")): f.append("rest")
    return f


# Nominal-control pairing rule of the condition-change use cases. Two cells of one design are compared on the controls the
# tester programmes, not on values that follow from the cell's response:
#  - datasets whose file names encode the test condition (SNL, HNEI, UMich, UL-Purdue, Tongji): ambient temperature, SOC
#    window, charge and discharge C-rate of the file name (C-rate on the rated capacity); the voltage window, CV
#    termination and rests are one documented programme per design and are not compared;
#  - all other datasets: proto_diff on the extracted set points without the response-type fields: the CV end current
#    (CV_cutoff) everywhere, the extracted rests everywhere except MATR (programmed rest per batch), HUST V_min (observed
#    undershoot of 1.91-2.00 V, no documented variation).
_NAME_RE = re.compile(r"_(-?\d+)C_(\d+)-(\d+)_([\d.]+)-([\d.]+)C(?:_|$)")
_TONGJI_RE = re.compile(r"CY(\d+)-(\d+)_(\d+)--")
_TONGJI_CH = {"025": 0.25, "05": 0.5, "1": 1.0}


def name_nominal(name):
    """Nominal test condition encoded in the cell name (T in degC, DoD, charge and discharge C-rate), else None."""
    if name.startswith(("SNL_", "HNEI_", "MICH_", "UL-PUR_")):
        m = _NAME_RE.search(name)
        return dict(T=float(m[1]), dod=(float(m[3]) - float(m[2])) / 100, c_ch=float(m[4]), c_dis=float(m[5]))
    if name.startswith("Tongji"):
        m = _TONGJI_RE.search(name)
        return dict(T=float(m[1]), dod=1.0, c_ch=_TONGJI_CH[m[2]], c_dis=float(m[3]))
    return None


def nominal_diff(a, b):
    """Differing nominal controls of two cells (info rows); [] = same nominal protocol, None = unknown."""
    na, nb = name_nominal(a["name"]), name_nominal(b["name"])
    if na is not None and nb is not None:
        f = []
        if abs(na["T"] - nb["T"]) > 0.5: f.append("temperature")
        if abs(na["dod"] - nb["dod"]) > 0.05: f.append("DoD")
        if not _close(na["c_ch"], nb["c_ch"]): f.append("charge_rate")
        if not _close(na["c_dis"], nb["c_dis"]): f.append("discharge_rate")
        return f
    f = proto_diff(a["proto"], b["proto"])
    if f is None: return None
    ds = a["name"].split("_")[0]
    drop = {"CV_cutoff"}
    if ds != "MATR": drop.add("rest")
    if ds == "HUST": drop.add("V_min")
    return [x for x in f if x not in drop]


# Single-factor protocol change: the protocols differ ONLY in the current profile (current) or ONLY in ambient
# temperature (temperature); voltage window and DoD identical.
CURRENT_FACTORS = {"charge_rate", "discharge_rate", "charge_switch_point", "discharge_switch_point", "CV_cutoff",
                   "discharge_CV", "rest", "ISU protocol group (G)"}


def change_class(f):
    """Type of a protocol difference f: 'same', 'current', 'temperature', 'window' (V_max / V_min / DoD), 'mixed' or
    'unknown'."""
    if f is None: return "unknown"
    if not f: return "same"
    f = {"discharge_rate" if x.startswith("discharge_profile") else x for x in f}
    if f <= CURRENT_FACTORS: return "current"
    if f <= {"temperature"}: return "temperature"
    if f <= {"V_max", "V_min", "DoD"}: return "window"
    return "mixed"


def proto_vec(p, meta):
    """Numeric protocol summary for distances: [log charge C (capacity-weighted CC), log discharge C, (T-25)/10, V window]."""
    if p is not None and p["kind"] == "full":
        e = [x for x in p["e_ch"] if x != 9.0]; c = p["c_ch"]
        w = np.diff(np.r_[0.0, e, 1.0])[:len(c)] if e else np.r_[1.0]
        cch = float(np.sum(np.asarray(c[:len(w)]) * w) / max(np.sum(w), 1e-9))
        return np.array([np.log(max(cch, 1e-3)), np.log(max(p["c_dis"], 1e-3)), (p["T"] - 25) / 10, p["V_max"] - p["V_min"]])
    return np.array([np.log(max(meta["c_ch"], 1e-3)), np.log(max(meta["c_dis"], 1e-3)),
                     (meta["T_amb_K"] - 298.15) / 10, meta["V_max"] - meta["V_min"]])


# C-rate input correction. The static C-rate inputs of a cell (meta c_ch, c_dis: median charge and discharge rate of the
# first cycles, computed by battpfn.cells.real_cells from the processed cycle arrays) are wrong for 13 cells:
#  - SNL NMC and NCA cells at 15 degC: the processed records carry a nominal capacity of 0.9 x the rated capacity (2.70 of
#    3.0 Ah, 2.88 of 3.2 Ah), so every rate is 1 / 0.9 too high. Rated capacities: LG 18650HG2 3.0 Ah and Panasonic
#    NCR18650B 3.2 Ah (Preger et al., J. Electrochem. Soc. 167, 120532, 2020, which uses them to define the C-rates).
#  - three SNL NCA 35 degC cells and two UL-Purdue cells: the first cycles are capacity checks or a slower initial phase,
#    so the discharge rate read from them is not the cycling rate; the nominal rate of the file name / README is used.
# The processed files are not changed; the correction is applied to the loaded cells (build_registry(rate_fix=True)).
RATE_SCALE = {"SNL_18650_NMC_15C_": (2.70, 3.0), "SNL_18650_NCA_15C_": (2.88, 3.2)}   # name prefix -> (Qnom used, rated)
RATE_SET_DISCHARGE = {"SNL_18650_NCA_35C_0-100_0.5-1C_b": 1.0, "SNL_18650_NCA_35C_0-100_0.5-1C_d": 1.0,
                      "SNL_18650_NCA_35C_0-100_0.5-2C_a": 2.0,
                      "UL-PUR_N10-EX9_18650_NCA_23C_0-100_0.5-0.5C_i": 0.5,
                      "UL-PUR_N10-OV8_18650_NCA_23C_0-100_0.5-0.5C_h": 0.5}


def rate_fixes(cells):
    """{cell name: {input: (old, new)}} of the C-rate input correction for the cells present."""
    out = {}
    for c in cells:
        m = c["meta"]; n = m["name"]; ch = {}
        for p, (qn, qr) in RATE_SCALE.items():
            if n.startswith(p):
                ch["c_ch"] = (m["c_ch"], m["c_ch"] * qn / qr); ch["c_dis"] = (m["c_dis"], m["c_dis"] * qn / qr)
        if n in RATE_SET_DISCHARGE:
            ch["c_dis"] = (m["c_dis"], RATE_SET_DISCHARGE[n])
        if ch: out[n] = ch
    return out


def apply_rate_fixes(cells):
    """Apply the C-rate input correction in place; returns the changes."""
    F = rate_fixes(cells)
    for c in cells:
        for k, (_, new) in F.get(c["meta"]["name"], {}).items():
            c["meta"][k] = float(new)
    return F


def build_registry(root=None, qc=True, rate_fix=True):
    """Load the evaluation cells. Returns cells, info (one dict per cell), excluded (name -> reason).
    qc: physical-plausibility cleaning (battpfn.cells); on for every evaluation.
    rate_fix: C-rate input correction (RATE_SCALE, RATE_SET_DISCHARGE); on for every evaluation of the paper."""
    from .. import cells as C
    root = str(root or paths.REAL)
    fixes, proto_fix = load_meta_fixes(os.path.join(root, "meta_fixes.json"))
    ds_use = [d for d in DATASETS if glob.glob(f"{root}/{d}/*.npz")]
    excluded = {}
    for d in ds_use:                                         # partial-DoD exclusions (stored and corrected meta)
        for f in glob.glob(f"{root}/{d}/*.npz"):
            m = json.loads(str(np.load(f)["meta"])); m.update(fixes.get(m["name"], {}))
            if m["dod"] < 0.999:
                excluded[m["name"]] = "partial DoD" + (" (corrected meta)" if m["name"] in fixes else "")
    C.QC_EXCLUDED.clear()
    cells = C.real_cells(root, ds_use, meta_fixes=fixes, qc=qc)
    excluded.update(C.QC_EXCLUDED)
    s2 = {os.path.basename(f)[:-4] for f in glob.glob(f"{root}/Stanford_2/*.npz")}
    keep = []
    for c in cells:
        m = c["meta"]
        if m["dataset"] == "Stanford" and m["name"] in s2:
            excluded[m["name"] + "@Stanford"] = "duplicate of the Stanford_2 cell (identical records)"
            continue
        keep.append(c)
    cells = keep
    if rate_fix:
        apply_rate_fixes(cells)
    P = load_protocols(os.path.join(root, "protocols.json"))
    info = []
    for i, c in enumerate(cells):
        m = c["meta"]; ds = m["dataset"]
        des, form_ok = design_of(ds, m["name"], m["family"])
        lab = LAB[ds]
        pr = proto_record(m, P, proto_fix)
        info.append(dict(i=i, name=m["name"], dataset=ds, lab=lab, design=des, family=m["family"], formation_known=form_ok,
                         group=f"{lab}|{des}|{m['family']}", proto=pr, pvec=proto_vec(pr, m).tolist()))
    return cells, info, excluded


def proto_classes(info, members):
    """Greedy identical-protocol classes inside one design (formation-change units and counts)."""
    cls = []
    for i in members:
        for c in cls:
            if proto_diff(info[i]["proto"], info[c[0]]["proto"]) == []:
                c.append(i); break
        else:
            cls.append([i])
    return cls


def write_meta_fixes(root=None, out=None):
    """Write <root>/meta_fixes.json. Rule for partial DoD: the early-cycle discharge does not reach V_min (the lowest
    v* = (V - V_min)/(V_max - V_min) reached in cycles 1-8 is > 0.06). DoD estimate = q_ref / median q_ref of the
    full-DoD cells of the same dataset."""
    from ..constants import VGRID
    root = str(root or paths.REAL)
    cells = {}
    for ds in DATASETS:
        rows = []
        for f in sorted(glob.glob(f"{root}/{ds}/*.npz")):
            z = np.load(f); m = json.loads(str(z["meta"]))
            lo = [VGRID[np.where(np.isfinite(r))[0][0]] for r in z["Qdis_v"][1:9] if np.isfinite(r).any()]
            hi = [VGRID[np.where(np.isfinite(r))[0][-1]] for r in z["Qch_v"][1:9] if np.isfinite(r).any()]
            rows.append((m, float(np.median(lo)) if lo else np.nan, float(np.median(hi)) if hi else np.nan))
        full = [m["q_ref"] for m, lo, hi in rows if lo <= 0.06]
        qfull = float(np.median(full)) if full else np.nan
        for m, lo, hi in rows:
            if m["dod"] >= 0.999 and lo > 0.06 and m["q_ref"] / qfull < 0.97:   # (CALB 45 degC: 2.75 V cut-off, full)
                cells[m["name"]] = dict(set=dict(dod=round(float(min(m["q_ref"] / qfull, 0.99)), 3)),
                                        reason=f"discharge stops at v*={lo:.2f} of the {m['V_min']}-{m['V_max']} V window "
                                               f"(q_ref/Qnom={m['q_ref'] / m['Qnom']:.2f}); stored dod=1.0 is wrong; "
                                               f"DoD = q_ref / median q_ref of full-DoD {ds} cells ({qfull:.4f} Ah)")
    # Na-ion: README gives 30 degC for the *-30_* files (stored meta says 25)
    for f in glob.glob(f"{root}/NA-ion/*-30_*.npz"):
        m = json.loads(str(np.load(f)["meta"]))
        cells.setdefault(m["name"], {}).setdefault("set", {})["T_amb_C"] = 30.0
        cells[m["name"]]["reason"] = "README: test temperature 30 degC (file name *-30_*), stored meta 25 degC"
    # CALB 45 degC: discharge cut-off 2.75 V (extracted) vs 2.2 V in meta; protocol identity only (model input unchanged,
    # because the stored Q(v*) curves were computed on the 2.2-4.35 V window)
    for f in glob.glob(f"{root}/CALB/CALB_45_*.npz"):
        m = json.loads(str(np.load(f)["meta"]))
        cells.setdefault(m["name"], {})["protocol"] = dict(V_min_note="extracted 2.75 V; meta 2.2 V")
        cells[m["name"]].setdefault("reason", "CALB 45 degC discharge cut-off 2.75 V (protocol identity uses the extracted value)")
    doc = ("Metadata corrections (battpfn.data.registry.write_meta_fixes). 'set' = applied to the cell meta by "
           "battpfn.cells.real_cells(meta_fixes=...) before the DoD filter; 'protocol' = notes for protocol identity only.")
    json.dump(dict(_doc=doc, cells=cells), open(out or os.path.join(root, "meta_fixes.json"), "w"), indent=1)
    print("fixes:", len(cells), collections.Counter(n.split("_")[0] for n in cells))


def registry_summary(info, excluded):
    """Per design: cells, institution, formation known, identical-protocol classes."""
    G = collections.defaultdict(list)
    for r in info: G[r["group"]].append(r["i"])
    out = dict(n_cells=len(info), excluded=excluded, groups={})
    for g, ms in sorted(G.items()):
        cls = proto_classes(info, ms)
        out["groups"][g] = dict(n=len(ms), lab=info[ms[0]]["lab"], formation_known=info[ms[0]]["formation_known"],
                                n_protocols=len(cls), protocol_class_sizes=sorted([len(c) for c in cls], reverse=True))
    return out
