"""Default locations. Everything large lives outside the package:

  data/raw        downloaded BatteryLife archives                (scripts/00_download_data.py)
  data/real       processed real cells, protocols, meta fixes    (scripts/01_prepare_real_cells.py)
  data/prior      generated virtual-cell tables                  (scripts/02_generate_prior.py)
  data/weights    model checkpoints                              (scripts/download_weights.py or scripts/03/04)
  data/records    evaluation records and figure inputs           (scripts/download_records.py or scripts/05)
  outputs/        everything this repository writes (records, summaries, tables, figures)

Set BATTPFN_DATA / BATTPFN_OUTPUTS to move the two roots.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("BATTPFN_DATA", ROOT / "data"))
OUTPUTS = Path(os.environ.get("BATTPFN_OUTPUTS", ROOT / "outputs"))
RAW = DATA / "raw"
REAL = DATA / "real"
PRIOR = DATA / "prior"
WEIGHTS = DATA / "weights"
RECORDS = DATA / "records"
RESOURCES = Path(__file__).resolve().parent / "resources"
CONFIGS = ROOT / "configs"
