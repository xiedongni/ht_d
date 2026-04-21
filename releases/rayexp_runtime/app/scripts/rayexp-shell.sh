#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_SHELL_PATH="${RAYEXP_TARGET_SHELL:-${SHELL:-/bin/bash}}"
TARGET_SHELL_NAME="$(basename "${TARGET_SHELL_PATH}")"

export RAYEXP_REPO_ROOT="${REPO_ROOT}"
export RAYEXP_SHELL_PROJECT_DIR="${1:-}"

if [[ "${TARGET_SHELL_NAME}" == "fish" ]]; then
  export RAYEXP_SHELL_ACTIVATE="${SCRIPT_DIR}/rayexp-activate.fish"
  TMP_XDG="$(mktemp -d)"
  mkdir -p "${TMP_XDG}/fish"
  export RAYEXP_SHELL_TMPDIR="${TMP_XDG}"
  cat > "${TMP_XDG}/fish/config.fish" <<'EOF'
if test -f "$HOME/.config/fish/config.fish"
  source "$HOME/.config/fish/config.fish"
end
function __rayexp_shell_cleanup --on-event fish_exit
  rm -rf "$RAYEXP_SHELL_TMPDIR"
end
if test -n "$RAYEXP_SHELL_PROJECT_DIR"
  source "$RAYEXP_SHELL_ACTIVATE" "$RAYEXP_SHELL_PROJECT_DIR"
else
  source "$RAYEXP_SHELL_ACTIVATE"
end
EOF
  export XDG_CONFIG_HOME="${TMP_XDG}"
  exec fish -i
fi

export RAYEXP_SHELL_ACTIVATE="${SCRIPT_DIR}/rayexp-activate.sh"

if [[ "${TARGET_SHELL_NAME}" == "zsh" ]]; then
  TMP_ZDOTDIR="$(mktemp -d)"
  export RAYEXP_SHELL_TMPDIR="${TMP_ZDOTDIR}"
  cat > "${TMP_ZDOTDIR}/.zshrc" <<'EOF'
if [[ -f "${HOME}/.zshrc" ]]; then
  source "${HOME}/.zshrc"
fi
TRAPEXIT() {
  rm -rf "${RAYEXP_SHELL_TMPDIR}"
}
export PYTHONPATH="${RAYEXP_REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${RAYEXP_SHELL_PROJECT_DIR:-}" ]]; then
  source "${RAYEXP_SHELL_ACTIVATE}" "${RAYEXP_SHELL_PROJECT_DIR}"
else
  source "${RAYEXP_SHELL_ACTIVATE}"
fi
EOF
  export ZDOTDIR="${TMP_ZDOTDIR}"
  exec zsh -i
fi

TMP_RC="$(mktemp)"
cat > "${TMP_RC}" <<'EOF'
if [[ -f "${HOME}/.bashrc" ]]; then
  source "${HOME}/.bashrc"
fi
__rayexp_tmp_rc="${BASH_SOURCE[0]}"
trap 'rm -f "${__rayexp_tmp_rc}"' EXIT
export PYTHONPATH="${RAYEXP_REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${RAYEXP_SHELL_PROJECT_DIR:-}" ]]; then
  source "${RAYEXP_SHELL_ACTIVATE}" "${RAYEXP_SHELL_PROJECT_DIR}"
else
  source "${RAYEXP_SHELL_ACTIVATE}"
fi
EOF

exec bash --rcfile "${TMP_RC}" -i
