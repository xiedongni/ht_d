#!/usr/bin/env sh

_rayexp_shell_init_current_file() {
  if [ -n "${BASH_VERSION-}" ]; then
    printf '%s\n' "${BASH_SOURCE[0]}"
    return 0
  fi
  if [ -n "${ZSH_VERSION-}" ]; then
    eval 'printf "%s\n" "${(%):-%x}"'
    return 0
  fi
  printf '%s\n' "$0"
}

_rayexp_shell_init_file="$(_rayexp_shell_init_current_file)"
_rayexp_shell_init_dir="$(cd "$(dirname "${_rayexp_shell_init_file}")" && pwd)"
_rayexp_shell_repo_root="$(cd "${_rayexp_shell_init_dir}/.." && pwd)"

case ":${PATH}:" in
  *":${_rayexp_shell_init_dir}:"*) ;;
  *) export PATH="${_rayexp_shell_init_dir}:${PATH}" ;;
esac

case ":${PYTHONPATH-}:" in
  *":${_rayexp_shell_repo_root}:"*) ;;
  *) export PYTHONPATH="${_rayexp_shell_repo_root}${PYTHONPATH:+:${PYTHONPATH}}" ;;
esac

export RAYEXP_REPO_ROOT="${_rayexp_shell_repo_root}"

_rayexp_completion_cache_dir="${XDG_CACHE_HOME:-${HOME}/.cache}/rayexp"

_rayexp_refresh_completion_cache() {
  _rayexp_completion_shell="$1"
  _rayexp_completion_cache="${_rayexp_completion_cache_dir}/completion-${_rayexp_completion_shell}.generated"
  _rayexp_completion_source="${_rayexp_shell_repo_root}/src/cli/app.py"

  mkdir -p "${_rayexp_completion_cache_dir}" 2>/dev/null || true
  if [ ! -f "${_rayexp_completion_cache}" ] || [ "${_rayexp_completion_source}" -nt "${_rayexp_completion_cache}" ]; then
    if command -v rayexp >/dev/null 2>&1; then
      _rayexp_completion_tmp="${_rayexp_completion_cache}.tmp.$$"
      if rayexp __completion-script --shell "${_rayexp_completion_shell}" > "${_rayexp_completion_tmp}" 2>/dev/null; then
        mv "${_rayexp_completion_tmp}" "${_rayexp_completion_cache}"
      else
        rm -f "${_rayexp_completion_tmp}" 2>/dev/null || true
      fi
    fi
  fi
  if [ -f "${_rayexp_completion_cache}" ]; then
    . "${_rayexp_completion_cache}"
  fi
}

if [ -n "${ZSH_VERSION-}" ] && [ -f "${_rayexp_shell_init_dir}/rayexp-completion.zsh" ]; then
  . "${_rayexp_shell_init_dir}/rayexp-completion.zsh"
  _rayexp_refresh_completion_cache bash
elif [ -n "${BASH_VERSION-}" ] && [ -f "${_rayexp_shell_init_dir}/rayexp-completion.bash" ]; then
  . "${_rayexp_shell_init_dir}/rayexp-completion.bash"
  _rayexp_refresh_completion_cache bash
fi
