#!/usr/bin/env zsh

autoload -Uz compinit >/dev/null 2>&1 || true
(( ${+functions[compdef]} )) || compinit >/dev/null 2>&1
autoload -Uz bashcompinit >/dev/null 2>&1 || true
bashcompinit >/dev/null 2>&1 || true

local _rayexp_completion_file="${(%):-%x}"
local _rayexp_completion_dir="$(cd "$(dirname "${_rayexp_completion_file}")" && pwd)"

source "${_rayexp_completion_dir}/rayexp-completion.bash"
