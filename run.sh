#!/usr/bin/env bash
# Update this checkout, then run the ETL, the training and the CLT training.
# Arguments such as --tiny go to every step.
set -euo pipefail

log() {
  printf '[run.sh t+%6ss] %s\n' "$SECONDS" "$1" >&2
}

cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
# On network filesystems file times lag, and a cached .pyc can hide newer source.
export PYTHONDONTWRITEBYTECODE=1
find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true

# Processes of an aborted run would write the same files and hold the GPU.
for pattern in "python.*scripts\.aou_etl" "python.*genterp\.train" "python.*genterp\.clt_train"; do
  if pkill -f "$pattern" 2>/dev/null; then
    log "killed leftover process matching: $pattern"
    sleep 1
    pkill -9 -f "$pattern" 2>/dev/null || true
  fi
done

# Fast-forward to origin/main and start over with the new script. Uncommitted changes and
# diverged branches are left alone, unless GENTERP_RUN_FORCE_UPDATE=1 discards them.
if [ -z "${GENTERP_REEXEC:-}" ] && git rev-parse --git-dir >/dev/null 2>&1; then
  if [ -z "${GENTERP_RUN_FORCE_UPDATE:-}" ] && [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    log "uncommitted changes; skipping self-update (commit, stash, or set GENTERP_RUN_FORCE_UPDATE=1)"
  elif ! git fetch --quiet origin '+refs/heads/main:refs/remotes/origin/main'; then
    log "WARNING: git fetch failed; continuing with the current checkout"
  elif [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
    if [ -n "${GENTERP_RUN_FORCE_UPDATE:-}" ]; then
      git reset --hard origin/main
    elif ! git merge --ff-only --quiet origin/main; then
      log "branch diverged from origin/main; rebase it, or set GENTERP_RUN_FORCE_UPDATE=1"
    fi
    if [ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ]; then
      export GENTERP_REEXEC=1
      exec bash "$PWD/$(basename "$0")" "$@"
    fi
  fi
fi
log "running $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync

# Each step keeps what it finished before, so running it again is cheap.
log "ETL"
uv run python -m scripts.aou_etl "$@"
log "ancestor table"
uv run python -m scripts.build_ancestors "$@"

GPU_COUNT="$(uv run python -c 'import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)')"
log "training on ${GPU_COUNT:-0} GPUs"
if [ "${GPU_COUNT:-0}" -gt 1 ]; then
  uv run accelerate launch --num_processes "$GPU_COUNT" -m genterp.train "$@"
else
  uv run python -m genterp.train "$@"
fi
log "CLT training"
uv run python -m genterp.clt_train "$@"
log "done"
