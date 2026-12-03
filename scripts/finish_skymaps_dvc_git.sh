#!/usr/bin/env bash
# Wait for Fermi skymap download to finish, then dvc add/push and git commit.
set -euo pipefail
ROOT=/home/user/.local/share/log/paper/grblens
cd "$ROOT"
PID=$(cat logs/fermi_skymaps_download.pid)
LOG=logs/fermi_skymaps_download.log
echo "WAITING pid=$PID"

while kill -0 "$PID" 2>/dev/null; do
  if line=$(rg '^PROGRESS ' "$LOG" 2>/dev/null | tail -1); then
    echo "STATUS $line"
  fi
  sleep 120
done

echo "PROCESS_EXITED"
if ! rg -q '^DONE ' "$LOG"; then
  echo "FAILED: download exited without DONE"
  tail -50 "$LOG"
  exit 1
fi
DONE_LINE=$(rg '^DONE ' "$LOG" | tail -1)
echo "$DONE_LINE"

# Inventory
echo "INVENTORY"
find data/fermi_gbm/skymaps -type f -name '*.fit' | wc -l
du -sh data/fermi_gbm/skymaps data/fermi_gbm/catalogs data/swift_bat/catalogs

echo "DVC_ADD"
uv run dvc add data/fermi_gbm data/swift_bat data/swift_bat_guano data/konus_wind
# lightcurve helper + scripts should be in git; data dirs via dvc

echo "DVC_PUSH"
uv run dvc push -v
uv run dvc status -c

echo "GIT_COMMIT"
git add \
  .dvc/config .dvcignore \
  data/*.dvc data/.gitignore \
  data/fermi_gbm.dvc data/swift_bat.dvc data/swift_bat_guano.dvc data/konus_wind.dvc \
  data/download_grb.py data/functions.py \
  scripts/download_fermi_skymaps.py scripts/finish_skymaps_dvc_git.sh \
  2>/dev/null || true
# Stage whatever dvc/gitignore pointers exist
git add -u data/*.dvc data/.gitignore .dvc/config scripts/ data/download_grb.py data/functions.py 2>/dev/null || true
git add data/download_grb.py data/functions.py scripts/download_fermi_skymaps.py scripts/finish_skymaps_dvc_git.sh
git status --short

git commit -m "$(cat <<'EOF'
Add Fermi/Swift GRB skymaps, trigger-time catalogs, and on-demand LC download.

Bulk HEALPix/locprob maps (2018+) and arrival-time catalogs are tracked with DVC;
download_light_curve() fetches TTE/quicklook for a specific trigger on demand.
EOF
)"

echo "DONE_ALL"
git status --short
uv run dvc status
uv run dvc status -c
