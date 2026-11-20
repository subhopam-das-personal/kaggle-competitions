#!/usr/bin/env bash
# Download the 9 NFL Big Data Bowl 2027 CSV files into ../data/.
#
# Requires Kaggle API credentials at ~/.kaggle/kaggle.json:
#   {"username": "YOUR_KAGGLE_USERNAME", "key": "YOUR_KAGGLE_API_KEY"}
#
# Usage:  bash scripts/download_data.sh
set -euo pipefail

COMPETITION="nfl-big-data-bowl-2027"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)/data"

if [ ! -f "${HOME}/.kaggle/kaggle.json" ]; then
  echo "ERROR: ~/.kaggle/kaggle.json not found." >&2
  echo "Create it from Kaggle -> Settings -> API -> Create New Token, then:" >&2
  echo "  chmod 600 ~/.kaggle/kaggle.json" >&2
  exit 1
fi

mkdir -p "${DATA_DIR}"
cd "${DATA_DIR}"

echo "Downloading ${COMPETITION} files into ${DATA_DIR} ..."
kaggle competitions download -c "${COMPETITION}" -p "${DATA_DIR}"

echo "Extracting ..."
unzip -o "${COMPETITION}.zip" -d "${DATA_DIR}"
rm -f "${COMPETITION}.zip"

echo "Done. Files:"
ls -lh "${DATA_DIR}"/*.csv
