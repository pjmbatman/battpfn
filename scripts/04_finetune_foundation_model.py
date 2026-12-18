"""Real-data foundation model: pretrain the leave-one-institution-out folds, or fine-tune one fold on reference cells.

  train      pretrain fold <institution> (trained on the real cells of all other institutions) for each requested
             institution -> data/weights/foundation_model/<institution>.pt (configs/train/foundation_model.yaml;
             the released weights were trained on the real cells without the plausibility cleaning, qc: false)
  finetune   fine-tune one fold on given reference cells with the fixed setting of the paper (lr 3e-4, 100 steps,
             batch 32) and save the fine-tuned network. The evaluation (scripts/05) applies exactly this setting to
             every task, starting again from the pretrained fold each time.

Needs the processed real cells (scripts/01).

Examples:
    python scripts/04_finetune_foundation_model.py train                      # all 14 folds
    python scripts/04_finetune_foundation_model.py train --institutions HUST SNL
    python scripts/04_finetune_foundation_model.py finetune --institution SNL \\
        --cells SNL_18650_LFP_25C_0-100_0.5-1C_a SNL_18650_LFP_25C_0-100_0.5-1C_b --out outputs/finetuned/snl.pt
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battpfn import paths                                  # noqa: E402
from battpfn.data.registry import INSTITUTIONS             # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="pretrain leave-one-institution-out folds")
    t.add_argument("--institutions", nargs="+", default=INSTITUTIONS, choices=INSTITUTIONS, metavar="NAME")
    t.add_argument("--config", type=Path, default=paths.CONFIGS / "train" / "foundation_model.yaml")
    t.add_argument("--out-dir", type=Path, default=paths.WEIGHTS / "foundation_model")
    t.add_argument("--steps", type=int, default=None, help="override the number of steps (tests)")
    f = sub.add_parser("finetune", help="fine-tune one fold on reference cells")
    f.add_argument("--institution", required=True, choices=INSTITUTIONS, help="fold = institution of the reference cells")
    f.add_argument("--cells", nargs="+", required=True, help="names of the reference cells (data/real/<DATASET>/<name>.npz)")
    f.add_argument("--weights", type=Path, default=paths.WEIGHTS / "foundation_model")
    f.add_argument("--out", type=Path, required=True, help="fine-tuned checkpoint")
    f.add_argument("--seed", type=int, default=0)
    for p in (t, f):
        p.add_argument("--real", type=Path, default=paths.REAL, help="processed real cells (default: data/real)")
        p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    if a.cmd == "train":
        from battpfn.data.registry import build_registry
        from battpfn.training.foundation import train_fold
        cfg = yaml.safe_load(open(a.config))
        if a.steps is not None: cfg["steps"] = a.steps
        registry = build_registry(a.real, qc=bool(cfg.get("qc", False)))       # shared by the folds
        for inst in a.institutions:
            train_fold(cfg, inst, str(a.out_dir / f"{inst}.pt"), device=a.device, registry=registry, log=log)
    else:
        from battpfn.cells import real_cells
        from battpfn.data.registry import DATASETS, LAB, load_meta_fixes
        from battpfn.training.foundation import finetune_fold
        fixes, _ = load_meta_fixes(a.real / "meta_fixes.json")
        ds = [d for d in DATASETS if LAB[d] == a.institution and (a.real / d).exists()]
        cells = {c["meta"]["name"]: c for c in real_cells(str(a.real), ds, meta_fixes=fixes, qc=True)}
        miss = [n for n in a.cells if n not in cells]
        if miss:
            sys.exit(f"cells not found among the {a.institution} cells (after cleaning): {miss}")
        finetune_fold(str(a.weights / f"{a.institution}.pt"), [cells[n] for n in a.cells], out=str(a.out), seed=a.seed,
                      device=a.device, log=log)


if __name__ == "__main__":
    main()
