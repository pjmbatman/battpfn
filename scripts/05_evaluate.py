#!/usr/bin/env python
"""Evaluate trained models on the real cells: four use cases of lifetime qualification, prediction starts h = 10 and
100 EFC (manufacturing variation and formation change also 20 and 50), k = 0, 1, 2, 4 reference cells.

  python scripts/05_evaluate.py                                     # every model, seed and use case of configs/eval/paper.yaml
  python scripts/05_evaluate.py --models battpfn --seeds 0          # one model
  python scripts/05_evaluate.py --models battpfn --use-cases current --institutions SDU   # a quick subset
  python scripts/05_evaluate.py --finetune-seeds                    # foundation model fine-tuned with seeds 1 and 2
  python scripts/05_evaluate.py --models foundation_model --shard 0/8 ...   # one of 8 parts; afterwards the same with --merge

Writes one record per model, seed and use case: <out>/eval/<model>_s<seed>/<use case>.json; with --finetune-seeds
<out>/finetune_seeds/seed<s>/<use case>.json. The foundation model is evaluated fold by fold (query cells of one
institution with the fold that did not see that institution) and the folds are merged.
Afterwards: scripts/06_summarise_tables.py --records <out>.
"""
import argparse, glob, os, sys, time
import yaml
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from battpfn import paths
from battpfn.data.registry import build_registry, INSTITUTIONS
from battpfn.evaluation.run import evaluate, merge


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=str(paths.CONFIGS / "eval" / "paper.yaml"))
    ap.add_argument("--weights", default=str(paths.WEIGHTS))
    ap.add_argument("--real", default=str(paths.REAL), help="processed real cells")
    ap.add_argument("--out", default=str(paths.OUTPUTS / "records"))
    ap.add_argument("--models", default=None, help="comma-separated (battpfn, general_pfn, foundation_model)")
    ap.add_argument("--seeds", default=None, help="comma-separated training seeds")
    ap.add_argument("--use-cases", default=None)
    ap.add_argument("--institutions", default=None, help="restrict the query cells to these institutions")
    ap.add_argument("--finetune-seeds", action="store_true", help="foundation model with the fine-tuning seeds of the config")
    ap.add_argument("--shard", default=None, help="i/n: evaluate one of n disjoint parts (then run once with --merge)")
    ap.add_argument("--merge", action="store_true", help="combine the shard files <use case>.<i>of<n>.json of the selection")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    C = yaml.safe_load(open(a.config))
    pick = lambda s, default: [x for x in s.split(",")] if s else list(default)
    FS = C["finetune_seeds"]
    if a.finetune_seeds:
        models, use_cases = ["foundation_model"], pick(a.use_cases, FS["use_cases"])
        runs = [(m, 0, fs, os.path.join(a.out, "finetune_seeds", f"seed{fs}"))
                for m in models for fs in [int(x) for x in pick(a.seeds, FS["seeds"])]]
    else:
        models, use_cases = pick(a.models, C["models"]), pick(a.use_cases, C["use_cases"])
        runs = [(m, s, 0, os.path.join(a.out, "eval", f"{m}_s{s}"))
                for m in models for s in [int(x) for x in pick(a.seeds, C["models"][m]["seeds"])]]
    labs = pick(a.institutions, []) or None
    shard = tuple(int(x) for x in a.shard.split("/")) if a.shard else None
    h_set = tuple(float(h) for h in C["prediction_starts"])
    t0 = time.time()
    if a.merge:
        for m, s, fs, d in runs:
            for uc in use_cases:
                parts = sorted(glob.glob(os.path.join(d, f"{uc}.*of*.json")))
                if parts: merge(os.path.join(d, f"{uc}.json"), parts, method=f"{m}_s{s}")
        return
    registry = build_registry(a.real, qc=C.get("physical_qc", True), rate_fix=C.get("rate_fix", True))
    print(f"{len(registry[0])} real cells after quality rules ({len(registry[2])} excluded)", flush=True)
    for m, seed, ft_seed, d in runs:
        M = C["models"][m]
        os.makedirs(d, exist_ok=True)
        for uc in use_cases:
            if not a.use_cases and seed != 0 and uc in C.get("seed_zero_only", []): continue
            h_keep = tuple(float(h) for h in (FS["prediction_starts"] if a.finetune_seeds else C["use_cases"][uc]))
            out = os.path.join(d, f"{uc}.json" if not shard else f"{uc}.{shard[0]}of{shard[1]}.json")
            common = dict(use_cases=(uc,), k_grid=tuple(C["k_grid"]), shard=shard, h_set=h_set, h_keep=h_keep,
                          registry=registry, device=a.device, method=f"{m}_s{seed}")
            print(f"== {m} seed {seed}{f' fine-tuning seed {ft_seed}' if ft_seed else ''} {uc}", flush=True)
            if M["mode"] == "icl":
                evaluate(os.path.join(a.weights, M["weights"].format(seed=seed)), out, mode="icl", labs=labs, **common)
            else:                                  # one fold per institution, then merged
                parts = []
                for inst in (labs or INSTITUTIONS):
                    if uc == "formation" and inst != "UMich": continue
                    p = os.path.join(d, "folds", f"{uc}.{inst}.json" if not shard else f"{uc}.{inst}.{shard[0]}of{shard[1]}.json")
                    os.makedirs(os.path.dirname(p), exist_ok=True)
                    evaluate(os.path.join(a.weights, M["weights"].format(institution=inst)), p, mode="sup",
                             ft=M["finetune"], ft_seed=ft_seed, labs=[inst], **common)
                    parts.append(p)
                merge(out, parts, method=f"{m}_s{seed}")
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
