#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET_DIR="${1:-${HOME}/.gemini/config/plugins/colab-gpu}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Error: 'uv' is required (https://docs.astral.sh/uv/getting-started/installation/)." >&2
  exit 1
fi

echo "Installing colab-gpu Antigravity plugin into: ${TARGET_DIR}"
mkdir -p "${TARGET_DIR}"/{bin,assets,server,ui/dist,ui/src,skills/colab-gpu}

cp "${REPO_DIR}/plugin.json" "${TARGET_DIR}/plugin.json"
cp "${REPO_DIR}/mcp_config.json" "${TARGET_DIR}/mcp_config.json"
cp "${REPO_DIR}/README.md" "${TARGET_DIR}/README.md"
cp "${REPO_DIR}/LICENSE" "${TARGET_DIR}/LICENSE"
cp "${REPO_DIR}/bin/colab-gpu-server" "${TARGET_DIR}/bin/colab-gpu-server"
chmod +x "${TARGET_DIR}/bin/colab-gpu-server"
cp "${REPO_DIR}/assets/logo.svg" "${TARGET_DIR}/assets/logo.svg"
cp "${REPO_DIR}/skills/colab-gpu/SKILL.md" "${TARGET_DIR}/skills/colab-gpu/SKILL.md"
cp "${REPO_DIR}/server/pyproject.toml" "${TARGET_DIR}/server/pyproject.toml"
cp "${REPO_DIR}/server/uv.lock" "${TARGET_DIR}/server/uv.lock"
cp "${REPO_DIR}/server/colab_gpu_server.py" "${TARGET_DIR}/server/colab_gpu_server.py"
cp "${REPO_DIR}/ui/package.json" "${TARGET_DIR}/ui/package.json"
cp "${REPO_DIR}/ui/build.mjs" "${TARGET_DIR}/ui/build.mjs"
cp "${REPO_DIR}/ui/src/app.ts" "${TARGET_DIR}/ui/src/app.ts"
cp "${REPO_DIR}/ui/dist/app.html" "${TARGET_DIR}/ui/dist/app.html"

echo "Provisioning Python 3.12+ virtual environment via uv..."
uv sync --project "${TARGET_DIR}/server"

echo ""
echo "Done! Antigravity discovers ~/.gemini/config/plugins/colab-gpu automatically."
echo "Open the side pane '+' menu -> 'Colab GPU' (or ask Antigravity to open Colab GPU) to sign in."
