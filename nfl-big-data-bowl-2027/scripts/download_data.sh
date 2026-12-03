#!/usr/bin/env bash
# Download the 9 NFL Big Data Bowl 2027 CSV files into ../data/.
#
# Uses the `kagglehub` Python package, which reads the Kaggle OAuth access token at
# ~/.kaggle/access_token automatically (no kaggle.json / kaggle CLI needed).
#
#   pip install --user kagglehub      # if not already installed
#   bash scripts/download_data.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/data"
mkdir -p "${DATA_DIR}"

if ! python3 -c "import kagglehub" 2>/dev/null; then
  echo "ERROR: kagglehub is not installed. Run: python3 -m pip install --user kagglehub" >&2
  exit 1
fi

if [ ! -f "${HOME}/.kaggle/access_token" ] && [ ! -f "${HOME}/.kaggle/kaggle.json" ]; then
  echo "ERROR: no Kaggle credentials found (~/.kaggle/access_token or ~/.kaggle/kaggle.json)." >&2
  exit 1
fi

echo "Downloading nfl-big-data-bowl-2027 into ${DATA_DIR} ..."
python3 - "$DATA_DIR" <<'PY'
import shutil
import sys
from pathlib import Path

import kagglehub

dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)

out = kagglehub.competition_download("nfl-big-data-bowl-2027", output_dir=str(dest))
out = Path(out)

# kagglehub may extract into a subdirectory; flatten any *.csv up into dest/.
for csv in out.rglob("*.csv"):
    if csv.parent != dest:
        shutil.move(str(csv), dest / csv.name)
print(f"Downloaded to {dest}")
PY

echo "Done. Files:"
ls -lh "${DATA_DIR}"/*.csv
