"""Convert BatteryLife processed cells into the per-cycle summary format of the prior generator.

Per cell output (npz):
  cycle_all, Qd_all          label per cycle for ALL cycles (instrument discharge capacity, Ah)
  sel                        indices (into cycle_all) of the cycles summarised with cycle_summary
  <feature keys>[sel], Qdis_v[sel], Qch_v[sel]   (capacities in Ah; normalised downstream by Q_ref)
  meta: nominal capacity, V_min, V_max, T_amb, DoD, chemistry, dataset
"""
import glob, os, re, json
import numpy as np
import torch

from ..safe_pickle import load
from ..features import cycle_summary

DATASET_T = {"MATR": 30, "HUST": 30, "CALCE": 25, "HNEI": 25, "RWTH": 25, "XJTU": 20, "UL_PUR": 23, "NA-ion": 25,
             "ZN-coin": 25, "MICH": 25, "MICH_EXP": 25, "SNL": 25, "Tongji": 25, "CALB": 25, "Stanford": 30,
             "Stanford_2": 30, "ISU_ILCC": 30, "SDU": 25}
E_GRID = np.concatenate([[0.0], np.geomspace(1.0, 30000.0, 239)])


def chem_family(cathode, dataset):
    c = (cathode or "").upper().replace(" ", "")
    if dataset == "NA-ion":
        return "Na"
    if dataset == "ZN-coin":
        return "Zn"
    if "FEPO" in c or "LFP" in c:
        return "LFP"
    if "LICOO2" in c and "NI" in c:
        return "LCO-NMC"
    if "LICOO2" in c or c == "LCO":
        return "LCO"
    if "AL" in c or "NCA" in c:
        return "NCA" if "MN" not in c else "NMC-NCA"
    if "NI" in c or "NMC" in c or "NCM" in c:
        return "NMC"
    return "unknown"


def ambient_T(name, dataset):
    m = re.search(r"_(-?\d{1,2})C_\d{1,3}-\d{1,3}_", name)      # temperature token sits before the SOC window
    if m:
        return float(m.group(1))
    if dataset == "Tongji":
        m = re.search(r"_CY(\d{2})-", name)                       # Tongji: CY25 / CY35 / CY45 = ambient
        if m:
            return float(m.group(1))
    if dataset == "CALB":
        m = re.match(r"CALB_(-?\d+)_", name)
        if m:
            return float(m.group(1))
    return float(DATASET_T.get(dataset, 25))


def _pad(cycles, Qnom, device):
    S = max(len(c["voltage_in_V"]) for c in cycles)
    B = len(cycles)
    t = np.zeros((B, S)); I = np.zeros((B, S)); V = np.zeros((B, S)); T = np.full((B, S), np.nan); m = np.zeros((B, S), bool)
    for i, c in enumerate(cycles):
        n = len(c["voltage_in_V"])
        tt = np.asarray(c["time_in_s"], float); tt = tt - tt[0]
        t[i, :n] = tt / 3600; t[i, n:] = t[i, n - 1] if n else 0
        I[i, :n] = np.asarray(c["current_in_A"], float) / Qnom
        V[i, :n] = np.asarray(c["voltage_in_V"], float)
        if c.get("temperature_in_C") is not None:
            T[i, :n] = np.asarray(c["temperature_in_C"], float)
        m[i, :n] = True
    tt = lambda x: torch.as_tensor(x, device=device, dtype=torch.float64)
    return tt(t), tt(I), tt(V), tt(np.nan_to_num(T)), torch.as_tensor(m, device=device), np.isfinite(T).any(1)


def _dod_from_name(name, d):
    """Some datasets encode the SOC window in the file name (e.g. SNL ..._20-80_...); metadata says 1.0."""
    m = re.search(r"_(\d{1,3})-(\d{1,3})_", name)
    if m and 0 <= int(m.group(1)) < int(m.group(2)) <= 100:
        return (int(m.group(2)) - int(m.group(1))) / 100.0
    return float(d.get("depth_of_discharge") or 1.0)


def process_cell(path, dataset, device="cuda"):
    d = load(path)
    name = os.path.basename(path)[:-4]
    cyc = [c for c in d["cycle_data"] if c.get("voltage_in_V") is not None and len(c["voltage_in_V"]) > 5]
    if len(cyc) < 10:
        return None
    Qnom = float(d["nominal_capacity_in_Ah"])
    Qd_all = np.array([np.nanmax(c["discharge_capacity_in_Ah"]) if c["discharge_capacity_in_Ah"] else np.nan for c in cyc])
    # cumulative discharge throughput -> EFC (Q_ref from the median of early labels, skipping cycle 1)
    q_ref = float(np.nanmedian(Qd_all[1:6])) if len(Qd_all) > 6 else float(np.nanmedian(Qd_all))
    efc_all = np.concatenate([[0.0], np.nancumsum(Qd_all)[:-1]]) / q_ref
    # cycles nearest to the shared EFC grid (+ first 6 cycles)
    sel = sorted(set(list(range(min(6, len(cyc)))) +
                     [int(np.argmin(np.abs(efc_all - e))) for e in E_GRID if e <= efc_all[-1] * 1.0001]))
    sel = np.array(sel)
    Vmin, Vmax = float(d["min_voltage_limit_in_V"]), float(d["max_voltage_limit_in_V"])
    out = {}
    for a in range(0, len(sel), 64):
        chunk = [cyc[i] for i in sel[a:a + 64]]
        t, c, V, T, m, hasT = _pad(chunk, Qnom, device)
        B = len(chunk)
        fs = cycle_summary(t, c, V, T, m, torch.full((B,), Vmin, device=device, dtype=torch.float64),
                           torch.full((B,), Vmax, device=device, dtype=torch.float64))
        constT = (T.max(1).values - torch.where(m, T, torch.full_like(T, 1e9)).min(1).values) < 0.05
        for k, v in fs.items():
            v = v.cpu().numpy()
            if k in ("dT_max", "T_mean_rel"):
                v = np.where(hasT & ~constT.cpu().numpy(), v, np.nan)
            out.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in out.items()}
    # instrument capacity is the label and overrides the integrated Qd (same definition, better accuracy)
    out["Qd"] = Qd_all[sel]
    # Q curves: integrated with nominal-capacity C-rate units -> convert to Ah
    out["Qdis_v"] = out["Qdis_v"] * Qnom; out["Qch_v"] = out["Qch_v"] * Qnom; out["Qc"] = out["Qc"] * Qnom
    meta = dict(name=name, dataset=dataset, Qnom=Qnom, q_ref=q_ref, V_min=Vmin, V_max=Vmax,
                T_amb_C=ambient_T(name, dataset), dod=_dod_from_name(name, d),
                cathode=d.get("cathode_material"), anode=d.get("anode_material"),
                family=chem_family(d.get("cathode_material"), dataset), n_cycles=len(cyc))
    return dict(meta=meta, sel=sel, cycle_all=np.array([c["cycle_number"] for c in cyc]), Qd_all=Qd_all, **out)


def process_dataset(dataset, unz_root, out_root, device="cuda"):
    files = sorted(glob.glob(os.path.join(unz_root, dataset, "**", "*.pkl"), recursive=True))
    os.makedirs(os.path.join(out_root, dataset), exist_ok=True)
    metas = []
    for f in files:
        try:
            r = process_cell(f, dataset, device)
        except Exception as e:
            print(f"  skip {os.path.basename(f)}: {type(e).__name__} {str(e)[:100]}")
            continue
        if r is None:
            continue
        meta = r.pop("meta")
        np.savez_compressed(os.path.join(out_root, dataset, meta["name"] + ".npz"), meta=json.dumps(meta), **r)
        metas.append(meta)
    json.dump(metas, open(os.path.join(out_root, dataset, "_index.json"), "w"), indent=1)
    return metas
