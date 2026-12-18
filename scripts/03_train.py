"""Train BattPFN (physics-informed prior) or the General PFN (generic prior) on the tables of scripts/02.

The checkpoint with the best validation loss is written to data/weights/<model>_s<seed>.pt (the names of the released
weights; use --out to keep them). Paper setting: configs/train/<model>.yaml, seeds 0, 1, 2, one GPU per run.

Examples:
    python scripts/03_train.py --model battpfn --seed 0
    python scripts/03_train.py --model general_pfn --seed 1 --out outputs/weights/general_pfn_s1.pt
    python scripts/03_train.py --model battpfn --steps 20 --batch 64 --tables-root outputs/prior_small   # smoke test
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from battpfn import paths                                  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("--model", choices=("battpfn", "general_pfn"), default="battpfn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", type=Path, default=None, help="default: configs/train/<model>.yaml")
    ap.add_argument("--tables-root", type=Path, default=paths.PRIOR, help="root of the table folders (default: data/prior)")
    ap.add_argument("--out", type=Path, default=None, help="checkpoint path (default: data/weights/<model>_s<seed>.pt)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--steps", type=int, default=None, help="override the number of steps (tests)")
    ap.add_argument("--batch", type=int, default=None, help="override the batch size (tests)")
    ap.add_argument("--val-every", type=int, default=None, help="override the validation interval (tests)")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config or paths.CONFIGS / "train" / f"{a.model}.yaml"))
    cfg["seed"] = a.seed
    for k, v in (("steps", a.steps), ("batch", a.batch), ("val_every", a.val_every)):
        if v is not None: cfg[k] = v
    out = a.out or paths.WEIGHTS / f"{a.model}_s{a.seed}.pt"
    from battpfn.training.train import train
    train(cfg, str(out), device=a.device, prior_root=a.tables_root, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
