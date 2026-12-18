#!/usr/bin/env python
"""Bundle the files of the data record (weights, evaluation records, summaries, processed cell data) into a staging folder.

This is a maintainer script: it runs in the authors' workspace, reads a private manifest that maps workspace files to
their place in the bundle, converts them to the released format and writes checksums. The staging folder is what is
uploaded to the data record; users never need this script (they use scripts/download_weights.py and
scripts/download_records.py, or --from-dir with a copy of the bundle).

  python scripts/pack_release_assets.py --workspace WORKSPACE --manifest MANIFEST --out STAGE [--only weights,records]

MANIFEST is a JSON list (or a Markdown file containing one fenced ```json release-manifest``` block) of entries
  {"kind": "conversion", ...}: workspace-specific names (see CONV below), and file entries
  {"dst": path in the bundle, "src": path relative to WORKSPACE (records: a path or a list of paths whose rows are
   concatenated), "kind": "copy" | "checkpoint" | "records", "group": "weights" | "records" | "data",
   records only: "use_cases": released use cases to keep, "method": method id written into the record meta,
   "case_map": {workspace use-case tag: released name} for this entry (overrides the conversion entry),
   "meta": settings added to the record meta (e.g. the fine-tuning seed)}
kinds:
  copy        copied unchanged (directories are copied recursively)
  json_merge  JSON objects of the sources merged into one (later sources override earlier ones, empty values skipped)
  checkpoint  torch checkpoint {'state', 'cfg', ...}; the training configuration keeps the hyper-parameters only
              (file lists, command lines and workspace paths are removed)
  records     evaluation record {'meta', 'rec'}; use-case names are set to the released names, rows of use cases that
              are not part of the release are dropped, internal fields are removed, repeated k = 0 rows are removed (one
              per use case, query cell and prediction start, as scripts/05_evaluate.py writes them) and the meta keeps the
              settings only
  timing      timing file of battpfn.analysis.timing: method keys renamed (conversion "timing_key_subs"), the timed queries
              kept as {q, jh, ctx, relation} (conversion "timing_relation": {workspace tag: relation input}, default 1)
After the file entries (group records): the figure data files (scripts/maintainer/bundle_figure_data.py, entries of kind
"figure-data"), the summaries and tables (scripts/06_summarise_tables.py) and the identifiability
measures (python -m battpfn.analysis.identifiability, needs --real) are computed from the bundled records.
Outputs in STAGE: the bundle tree, SHA256SUMS (sha256 of every file) and README.md (contents and sources); with --zip
also STAGE/upload/ = the files of the data record (weights.zip, records.zip, SHA256SUMS, README.md).
"""
import argparse, hashlib, json, os, re, shutil, sys

# Conversion of workspace files to the released format. The workspace-specific names (use-case tags of the evaluation
# records, configuration keys of the checkpoints) are given by the manifest entry {"kind": "conversion", ...}:
#   use_cases       {workspace use-case tag: released use-case name}; rows of other tags are dropped
#   require_field   {workspace tag: field}: rows of that tag are kept only if the field is set
#   row_drop        regular expression of row fields to remove
#   meta_keep       record meta keys to keep; group_keep: keys kept in meta.groups entries
#   cfg_drop        checkpoint configuration keys to remove; cfg_rename: {old key: new key}
CONV = dict(use_cases={}, require_field={}, row_drop=r"^split$", meta_keep=["mode", "ft", "n_cells", "excluded", "groups"],
            group_keep=["lab", "family"], cfg_drop=["files", "val", "argv"], cfg_rename={}, timing_key_subs=[],
            timing_relation={}, timing_meta_keep=["gpu", "torch", "threads", "n_queries", "warmup"])


def read_manifest(path):
    text = open(path).read()
    if path.endswith(".md"):
        m = re.search(r"```json release-manifest\n(.*?)\n```", text, re.S)
        if not m: sys.exit(f"no ```json release-manifest``` block in {path}")
        text = m.group(1)
    return json.loads(text)


def convert_records(srcs, dst, method=None, use_cases=None, case_map=None, meta=None):
    rec, metas = [], []
    for src in srcs:
        J = json.load(open(src)); metas.append(J.get("meta", {}))
        rec += _convert_rows(J["rec"], use_cases, case_map)
    rec = _dedupe_k0(rec)
    _write_records(dst, rec, metas[0], method, meta)
    return len(rec)


def _dedupe_k0(rec):
    """One k = 0 row per (use case, query cell, prediction start): the lowest rep (battpfn.evaluation.run.dedupe)."""
    best, out = {}, []
    for r in rec:
        if r["k"] != 0: out.append(r); continue
        key = (r["case"], r["q"], r["jh"])
        if key not in best or r["rep"] < best[key]["rep"]: best[key] = r
    keep = {id(r) for r in best.values()}
    return [r for r in rec if r["k"] != 0 or id(r) in keep]


def convert_timing(src, dst):
    J = json.load(open(src))
    def sub(k):
        for a, b in CONV["timing_key_subs"]: k = k.replace(a, b)
        return k
    m = J["meta"]
    meta = {k: m[k] for k in CONV["timing_meta_keep"] if k in m}
    meta["queries"] = [dict(q=x["q"], jh=int(x["jh"]), ctx=list(x["ctx"]), relation=int(CONV["timing_relation"].get(x.get("case"), 1)))
                       for x in m["queries"]]
    out = dict(meta=meta, times_s={sub(k): v for k, v in J["times_s"].items()})
    if "raw_s" in J: out["raw_s"] = {sub(k): v for k, v in J["raw_s"].items()}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(out, open(dst, "w"), indent=1)
    return len(meta["queries"])


def _convert_rows(rows, use_cases, case_map=None):
    rec, names, drop = [], case_map or CONV["use_cases"], re.compile(CONV["row_drop"])
    for r in rows:
        part = r.get("part")
        if part not in names: continue                                 # use cases not released
        f = CONV["require_field"].get(part)
        if f and r.get(f) is None: continue
        r = {k: v for k, v in r.items() if not drop.match(k)}
        r["part"] = r["case"] = names[part]
        if use_cases and r["case"] not in use_cases: continue
        rec.append(r)
    return rec


def _write_records(dst, rec, m0, method, extra=None):
    meta = {k: m0[k] for k in CONV["meta_keep"] if k in m0}
    if "groups" in meta:                                               # design -> institution and chemistry only
        meta["groups"] = {g: {k: v for k, v in d.items() if k in CONV["group_keep"]} for g, d in meta["groups"].items()}
    if method: meta["method"] = method
    meta.update(extra or {})
    meta["use_cases"] = sorted({r["case"] for r in rec})
    meta["h_set"] = sorted({float(r["h"]) for r in rec})
    meta["k_grid"] = sorted({int(r["k"]) for r in rec})
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump(dict(meta=meta, rec=rec), open(dst, "w"), default=float, separators=(",", ":"))


def _clean(v):
    """Drop strings that look like paths from nested config values."""
    if isinstance(v, dict): return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [_clean(x) for x in v]
    if isinstance(v, str) and ("/" in v or v.endswith((".npz", ".pt", ".json"))): return None
    return v


def convert_checkpoint(src, dst, extra_cfg=None):
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    cfg = {CONV["cfg_rename"].get(k, k): _clean(v) for k, v in (ck.get("cfg") or {}).items() if k not in CONV["cfg_drop"]}
    cfg.update(extra_cfg or {})
    out = dict(state=ck["state"], cfg=cfg, step=ck.get("step"), val=ck.get("val"), n_cells=ck.get("n_cells"))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    torch.save(out, dst)


def sha256(p, bs=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""): h.update(b)
    return h.hexdigest()


DATA_README = """# BattPFN data record

Files of the data record of "BattPFN: a foundation model for accelerating lifetime qualification of battery cells with
interpretable uncertainty" (J. Park and J.-I. Choi). Code: https://github.com/pjmbatman/battpfn

  weights/     trained networks
               battpfn_s{0,1,2}.pt        BattPFN, trained only on the physics-informed prior (training seeds 0-2)
               general_pfn_s{0,1,2}.pt    General PFN, same network trained on a generic prior of random causal graphs
               foundation_model/<institution>.pt
                                          real-data foundation model, trained on the real cells of all other institutions
  records/     evaluation records (one row per prediction episode) and the files behind every table and figure
               eval/<model>_s<seed>/<use case>.json
                                          use cases manufacturing, formation (random references, k = 0, 1, 2, 4),
                                          current, temperature (identifiable reference sets, k = 0, 2, 4) for every model
                                          and seed; current_random, temperature_random (random references, seed 0)
               finetune_seeds/seed{1,2}/  foundation model fine-tuned with fine-tuning seeds 1 and 2
               summary/<run>/summary.json design-balanced estimates (scripts/06_summarise_tables.py); tables/: paper tables
               analysis/                  identifiability measures, van Trees bounds, same-information analysis, timing
                                          and the other figure inputs
               figures/                   data files of the figure pages
  The real cells are not part of this record. They come from the BatteryLife collection (Zenodo record 17451571) and
  are obtained and processed with scripts/00_download_data.py and scripts/01_prepare_real_cells.py of the code.
  SHA256SUMS   sha256 checksum of every file (verified by scripts/download_weights.py and download_records.py)

Use: unpack into <code>/data/ (so that data/weights and data/records exist), or pass the folder to the
download scripts with --from-dir.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--manifest", required=True, help="manifest JSON, or Markdown with a json release-manifest block")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma-separated groups (weights, records, data)")
    ap.add_argument("--real", default=None, help="processed real cells (for the identifiability measures)")
    ap.add_argument("--zip", action="store_true", help="also write the upload files <out>/upload/{weights,records,real}.zip")
    a = ap.parse_args()
    W = os.path.abspath(a.workspace)
    man = read_manifest(a.manifest if os.path.isabs(a.manifest) else os.path.join(W, a.manifest))
    only = set(a.only.split(",")) if a.only else None
    os.makedirs(a.out, exist_ok=True)
    for e in man:
        if e.get("kind") == "conversion": CONV.update({k: v for k, v in e.items() if k != "kind"})
    for e in man:
        if e.get("kind") in ("conversion", "figure", "figure-data"): continue   # figure entries: scripts/maintainer/
        if only and e.get("group") not in only: continue
        srcs = [os.path.join(W, p) for p in (e["src"] if isinstance(e["src"], list) else [e["src"]])]
        src, dst = srcs[0], os.path.join(a.out, e["dst"])
        if not all(os.path.exists(p) for p in srcs): sys.exit(f"missing source for {e['dst']}")
        kind = e["kind"]
        if kind == "copy":
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.isdir(src): shutil.copytree(src, dst, dirs_exist_ok=True)
            else: shutil.copyfile(src, dst)
            info = ""
        elif kind == "json_merge":
            out = {}
            for p in srcs: out.update({k: v for k, v in json.load(open(p)).items() if v})
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            json.dump(out, open(dst, "w"), indent=0); info = f"{len(out)} entries"
        elif kind == "checkpoint":
            convert_checkpoint(src, dst, e.get("cfg")); info = ""
        elif kind == "records":
            info = f"{convert_records(srcs, dst, e.get('method'), e.get('use_cases'), e.get('case_map'), e.get('meta'))} rows"
        elif kind == "timing":
            info = f"{convert_timing(src, dst)} queries"
        else:
            sys.exit(f"unknown kind {kind}")
        print(f"{kind:10s} {e['dst']} {info}", flush=True)
    if only is None or "records" in only:       # summaries, tables and identifiability measures of the bundled records
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__)); rec = os.path.join(a.out, "records")
        if any(e.get("kind") == "figure-data" for e in man):       # data files of the figure pages
            subprocess.run([sys.executable, os.path.join(here, "maintainer", "bundle_figure_data.py"), "--workspace", W,
                            "--manifest", a.manifest if os.path.isabs(a.manifest) else os.path.join(W, a.manifest),
                            "--out", rec], check=True)
            print("figures    records/figures/, records/analysis/ (figure inputs)", flush=True)
        subprocess.run([sys.executable, os.path.join(here, "06_summarise_tables.py"), "--records", rec, "--out", rec], check=True)
        print("summaries  records/summary/, records/tables/", flush=True)
        if a.real:
            env = dict(os.environ, PYTHONPATH=os.path.dirname(here))
            subprocess.run([sys.executable, "-m", "battpfn.analysis.identifiability", "--records", rec, "--real", a.real,
                            "--out", os.path.join(rec, "analysis")], check=True, env=env)
            print("analysis   records/analysis/identifiability_h*.json", flush=True)
    open(os.path.join(a.out, "README.md"), "w").write(DATA_README)
    sums, total = [], 0
    for root, _, files in os.walk(a.out):
        for f in sorted(files):
            p = os.path.join(root, f); rel = os.path.relpath(p, a.out)
            if rel == "SHA256SUMS" or rel.startswith("upload" + os.sep): continue
            sums.append(f"{sha256(p)}  {rel}"); total += os.path.getsize(p)
    open(os.path.join(a.out, "SHA256SUMS"), "w").write("\n".join(sorted(sums, key=lambda s: s[66:])) + "\n")
    print(f"bundle: {len(sums)} files, {total / 1e9:.2f} GB in {a.out}")
    if a.zip:                                   # the files of the data record: one archive per group + checksums
        import zipfile
        up = os.path.join(a.out, "upload"); os.makedirs(up, exist_ok=True)
        for g in ("weights", "records", "real"):
            with zipfile.ZipFile(os.path.join(up, f"{g}.zip"), "w", zipfile.ZIP_DEFLATED) as z:
                for root, _, files in os.walk(os.path.join(a.out, g)):
                    for f in sorted(files):
                        p = os.path.join(root, f); z.write(p, os.path.relpath(p, a.out))
        for f in ("SHA256SUMS", "README.md"): shutil.copyfile(os.path.join(a.out, f), os.path.join(up, f))
        print(f"upload files in {up}: " + ", ".join(f"{f} {os.path.getsize(os.path.join(up, f)) / 1e6:.0f} MB" for f in sorted(os.listdir(up))))


if __name__ == "__main__":
    main()
