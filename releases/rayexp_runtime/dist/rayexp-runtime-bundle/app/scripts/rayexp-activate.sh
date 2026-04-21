#!/usr/bin/env bash

_rayexp_activate_current_file() {
  if [[ -n "${BASH_VERSION-}" ]]; then
    printf '%s\n' "${BASH_SOURCE[0]}"
    return 0
  fi
  if [[ -n "${ZSH_VERSION-}" ]]; then
    eval 'printf "%s\n" "${(%):-%x}"'
    return 0
  fi
  printf '%s\n' "$0"
}

_rayexp_activate_file="$(_rayexp_activate_current_file)"

_rayexp_script_dir="$(cd "$(dirname "${_rayexp_activate_file}")" && pwd)"
_rayexp_repo_root="$(cd "${_rayexp_script_dir}/.." && pwd)"
_rayexp_shell_init_script="${_rayexp_script_dir}/rayexp-shell-init.sh"

_rayexp_find_project_root() {
  local current
  current="$(cd "${1}" && pwd)"
  while [[ "${current}" != "/" ]]; do
    if [[ -f "${current}/.rayexp/project.yaml" ]]; then
      printf '%s\n' "${current}"
      return 0
    fi
    current="$(dirname "${current}")"
  done
  return 1
}

_rayexp_target_input="${1:-}"
_rayexp_target_project=""
if [[ -n "${_rayexp_target_input}" ]]; then
  if [[ ! -d "${_rayexp_target_input}" ]]; then
    echo "rayexp activate error: project_dir does not exist: ${_rayexp_target_input}" >&2
    return 1
  fi
  _rayexp_target_project="$(cd "${_rayexp_target_input}" && pwd)"
else
  _rayexp_target_project="$(_rayexp_find_project_root "${PWD}" 2>/dev/null || true)"
fi

if [[ -z "${RAYEXP_OLD_PATH+x}" ]]; then
  export RAYEXP_OLD_PATH="${PATH}"
fi
if [[ -z "${RAYEXP_OLD_PYTHONPATH+x}" ]]; then
  export RAYEXP_OLD_PYTHONPATH="${PYTHONPATH-}"
fi
if [[ -z "${RAYEXP_OLD_PS1+x}" ]]; then
  export RAYEXP_OLD_PS1="${PS1-}"
fi
if [[ -z "${RAYEXP_OLD_PROJECT_DIR+x}" ]]; then
  export RAYEXP_OLD_PROJECT_DIR="${RAYEXP_PROJECT_DIR-}"
fi

if [[ -n "${_rayexp_target_project}" ]]; then
  export RAYEXP_PROJECT_DIR="${_rayexp_target_project}"
else
  unset RAYEXP_PROJECT_DIR || true
fi

if [[ -f "${_rayexp_shell_init_script}" ]]; then
  source "${_rayexp_shell_init_script}"
else
  export RAYEXP_REPO_ROOT="${_rayexp_repo_root}"
fi

if [[ -n "${PS1-}" ]]; then
  _rayexp_prompt_label="rayexp"
  if [[ -n "${RAYEXP_PROJECT_DIR:-}" ]]; then
    _rayexp_prompt_label="rayexp:$(basename "${RAYEXP_PROJECT_DIR}")"
  fi
  export PS1="(${_rayexp_prompt_label}) ${RAYEXP_OLD_PS1}"
fi

rayexp_deactivate() {
  if [[ -n "${RAYEXP_OLD_PATH+x}" ]]; then
    export PATH="${RAYEXP_OLD_PATH}"
    unset RAYEXP_OLD_PATH
  fi
  if [[ -n "${RAYEXP_OLD_PYTHONPATH+x}" ]]; then
    if [[ -n "${RAYEXP_OLD_PYTHONPATH}" ]]; then
      export PYTHONPATH="${RAYEXP_OLD_PYTHONPATH}"
    else
      unset PYTHONPATH || true
    fi
    unset RAYEXP_OLD_PYTHONPATH
  fi
  if [[ -n "${RAYEXP_OLD_PS1+x}" ]]; then
    export PS1="${RAYEXP_OLD_PS1}"
    unset RAYEXP_OLD_PS1
  fi
  if [[ -n "${RAYEXP_OLD_PROJECT_DIR+x}" ]]; then
    if [[ -n "${RAYEXP_OLD_PROJECT_DIR}" ]]; then
      export RAYEXP_PROJECT_DIR="${RAYEXP_OLD_PROJECT_DIR}"
    else
      unset RAYEXP_PROJECT_DIR || true
    fi
    unset RAYEXP_OLD_PROJECT_DIR
  else
    unset RAYEXP_PROJECT_DIR || true
  fi
  complete -r rayexp 2>/dev/null || true
  unfunction _rayexp_zsh_completion 2>/dev/null || true
  unfunction _rayexp_project_root 2>/dev/null || true
  unfunction _rayexp_list_relative_yaml 2>/dev/null || true
  unfunction _rayexp_zsh_compadd_lines 2>/dev/null || true
  unset -f _rayexp_completion 2>/dev/null || true
  unset -f _rayexp_project_root 2>/dev/null || true
  unset -f _rayexp_list_relative_yaml 2>/dev/null || true
  unset -f _rayexp_complete_from_words 2>/dev/null || true
  unset -f _rayexp_complete_yaml_refs 2>/dev/null || true
  unset RAYEXP_REPO_ROOT || true
  unset -f rayexp_deactivate
}

echo "rayexp shell activated"
  echo "  repo: ${RAYEXP_REPO_ROOT}"
if [[ -n "${RAYEXP_PROJECT_DIR:-}" ]]; then
  echo "  project: ${RAYEXP_PROJECT_DIR}"
  echo "  quick start: rayexp status | rayexp config list | rayexp run experiments/train_demo.yaml"
else
  echo "  project: not bound"
  echo "  quick start: cd <project> && rayexp status"
fi
