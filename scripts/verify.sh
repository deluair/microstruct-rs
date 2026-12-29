#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/4] Verifying zero .github/workflows files..."
if [ -d ".github/workflows" ]; then
    WORKFLOW_FILES="$(find .github/workflows -type f 2>/dev/null || true)"
    if [ -n "$WORKFLOW_FILES" ]; then
        echo "ERROR: .github/workflows files are forbidden (CI must be 100% local):" >&2
        echo "$WORKFLOW_FILES" >&2
        exit 1
    fi
fi

echo "[2/4] Checking formatting (cargo fmt --all -- --check)..."
cargo fmt --all -- --check

echo "[3/4] Running Clippy lints (cargo clippy --workspace --all-targets -- -D warnings)..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running release test suite (cargo test --workspace --release)..."
cargo test --workspace --release

echo "ALL CHECKS PASSED."
