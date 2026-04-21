#!/usr/bin/env bash

_rayexp_read_lines_into_compreply() {
  local line
  COMPREPLY=()
  while IFS= read -r line; do
    COMPREPLY+=("${line}")
  done
}

_rayexp_nullglob_state() {
  if [[ -n "${ZSH_VERSION-}" ]]; then
    if [[ -o null_glob ]]; then
      printf '%s\n' "setopt NULL_GLOB"
    else
      printf '%s\n' "unsetopt NULL_GLOB"
    fi
    return 0
  fi
  shopt -p nullglob || true
}

_rayexp_enable_nullglob() {
  if [[ -n "${ZSH_VERSION-}" ]]; then
    setopt NULL_GLOB
    return 0
  fi
  shopt -s nullglob
}

_rayexp_restore_nullglob() {
  local state="${1:-}"
  if [[ -n "${state}" ]]; then
    eval "${state}"
    return 0
  fi
  if [[ -n "${ZSH_VERSION-}" ]]; then
    unsetopt NULL_GLOB
    return 0
  fi
  shopt -u nullglob
}

_rayexp_project_root() {
  if [[ -n "${RAYEXP_PROJECT_DIR:-}" && -f "${RAYEXP_PROJECT_DIR}/.rayexp/project.yaml" ]]; then
    printf '%s\n' "${RAYEXP_PROJECT_DIR}"
    return 0
  fi
  local current
  current="${PWD}"
  while [[ "${current}" != "/" ]]; do
    if [[ -f "${current}/.rayexp/project.yaml" ]]; then
      printf '%s\n' "${current}"
      return 0
    fi
    current="$(dirname "${current}")"
  done
  return 1
}

_rayexp_complete_directories() {
  local current="${1:-}"
  COMPREPLY=( $(compgen -d -- "${current}") )
}

_rayexp_complete_files() {
  local current="${1:-}"
  COMPREPLY=( $(compgen -f -- "${current}") )
}

_rayexp_list_relative_matches() {
  local base_rel="$1"
  local current="$2"
  local mode="${3:-all}"
  local project_root search_dir prefix_name item rel base_name

  project_root="$(_rayexp_project_root 2>/dev/null || true)"
  [[ -n "${project_root}" ]] || return 0
  base_name="$(basename "${base_rel}")"

  if [[ -n "${current}" && "${current}" != */* && "${base_rel}" != "." && ( "${base_name}" == "${current}"* || "${base_rel}" == "${current}"* ) ]]; then
    printf '%s/\n' "${base_rel}"
  fi

  if [[ -n "${current}" && "${current}" == */* ]]; then
    search_dir="${project_root}/${current%/*}"
    prefix_name="${current##*/}"
  else
    search_dir="${project_root}/${base_rel}"
    prefix_name="${current}"
  fi

  [[ -d "${search_dir}" ]] || return 0

  local old_nullglob
  old_nullglob="$(_rayexp_nullglob_state)"
  _rayexp_enable_nullglob
  for item in "${search_dir}"/*; do
    [[ -e "${item}" ]] || continue
    [[ "${item##*/}" == "${prefix_name}"* ]] || continue
    rel="${item#${project_root}/}"
    if [[ -d "${item}" ]]; then
      printf '%s/\n' "${rel}"
      continue
    fi
    if [[ "${mode}" == "yaml" ]]; then
      [[ "${item}" == *.yaml || "${item}" == *.yml ]] || continue
    elif [[ "${mode}" == "json" ]]; then
      [[ "${item}" == *.json ]] || continue
    fi
    printf '%s\n' "${rel}"
  done
  _rayexp_restore_nullglob "${old_nullglob}"
}

_rayexp_config_base_rel() {
  local project_root
  project_root="$(_rayexp_project_root 2>/dev/null || true)"
  if [[ -n "${project_root}" && -d "${project_root}/resources/default_config" ]]; then
    printf '%s\n' "resources/default_config"
    return 0
  fi
  if [[ -n "${project_root}" && -d "${project_root}/configs" ]]; then
    printf '%s\n' "configs"
    return 0
  fi
  printf '%s\n' "resources/default_config"
}

_rayexp_complete_relative_yaml() {
  local base_rel="$1"
  local current="$2"
  _rayexp_read_lines_into_compreply < <(_rayexp_list_relative_matches "${base_rel}" "${current}" "yaml")
}

_rayexp_complete_relative_json() {
  local base_rel="$1"
  local current="$2"
  _rayexp_read_lines_into_compreply < <(_rayexp_list_relative_matches "${base_rel}" "${current}" "json")
}

_rayexp_list_job_ids() {
  local project_root root item
  project_root="$(_rayexp_project_root 2>/dev/null || true)"
  [[ -n "${project_root}" ]] || return 0
  for root in \
    "${project_root}/artifacts/exported/jobs" \
    "${project_root}/artifacts/persisted/jobs" \
    "${project_root}/artifacts/jobs" \
    "${project_root}/outputs/jobs"
  do
    [[ -d "${root}" ]] || continue
    for item in "${root}"/*; do
      [[ -d "${item}" ]] || continue
      printf '%s\n' "${item##*/}"
    done
  done
  local ephemeral="${project_root}/.rayexp/runtime/ephemeral_jobs.json"
  if [[ -f "${ephemeral}" ]]; then
    grep -oE '"[A-Za-z0-9_-]{8,}"[[:space:]]*:' "${ephemeral}" | sed -E 's/"([^"]+)".*/\1/' || true
  fi
}

_rayexp_complete_job_ids() {
  local current="${1:-}"
  _rayexp_read_lines_into_compreply < <(_rayexp_list_job_ids | awk '!seen[$0]++' | grep -E "^${current}" 2>/dev/null || true)
}

_rayexp_list_plan_run_ids() {
  local project_root runs_root item
  project_root="$(_rayexp_project_root 2>/dev/null || true)"
  [[ -n "${project_root}" ]] || return 0
  runs_root="${project_root}/.rayexp/plan_store/runs"
  [[ -d "${runs_root}" ]] || return 0
  for item in "${runs_root}"/*; do
    [[ -d "${item}" ]] || continue
    printf '%s\n' "${item##*/}"
  done
}

_rayexp_complete_plan_run_ids() {
  local current="${1:-}"
  _rayexp_read_lines_into_compreply < <(_rayexp_list_plan_run_ids | awk '!seen[$0]++' | grep -E "^${current}" 2>/dev/null || true)
}

_rayexp_option_requires_value() {
  case "$1" in
    --project-dir|--name|--profile|--mode|--ray-address|--service-base-url|--python-executable|--python-conda-env|--shell|--rc-file|--address|--host|--port|--client-port|--dashboard-port|--app-module|--warmup-ray-address|--tail|--view|--job-id|--logdir|--episode|--start-step|--end-step|--limit|--output|--status)
      return 0
      ;;
  esac
  return 1
}

_rayexp_collect_positionals() {
  local idx word skip_next
  RAYEXP_COMPLETION_POSITIONALS=()
  skip_next=0
  for (( idx=1; idx<COMP_CWORD; idx++ )); do
    word="${COMP_WORDS[idx]}"
    if (( skip_next )); then
      skip_next=0
      continue
    fi
    if [[ "${word}" == --*=* ]]; then
      continue
    fi
    if _rayexp_option_requires_value "${word}"; then
      skip_next=1
      continue
    fi
    if [[ "${word}" == -* ]]; then
      continue
    fi
    RAYEXP_COMPLETION_POSITIONALS+=("${word}")
  done
}

_rayexp_top_commands() {
  printf '%s\n' status inspect doctor env init adopt activate shell shell-init self ray service project config experiment run plan jobs artifacts tensorboard data
}

_rayexp_subcommands() {
  case "$1" in
    self) printf '%s\n' install uninstall doctor ;;
    ray) printf '%s\n' status connect disconnect warmup start-local stop-local ;;
    service) printf '%s\n' start stop restart status health logs logs-follow reset-manager ;;
    project) printf '%s\n' reload-runtime export-requirements ;;
    env) printf '%s\n' status ;;
    config) printf '%s\n' list show validate render ;;
    experiment) printf '%s\n' list describe clone ;;
    plan) printf '%s\n' validate render run list status result logs ;;
    jobs) printf '%s\n' status list logs result step-trace cancel ;;
    artifacts) printf '%s\n' list pull ;;
    tensorboard) printf '%s\n' start status stop ;;
    data) printf '%s\n' query export-csv ;;
  esac
}

_rayexp_option_candidates() {
  local top="${1:-}"
  local sub="${2:-}"
  printf '%s\n' --project-dir --debug
  case "${top}" in
    inspect|doctor) printf '%s\n' --json ;;
    init|adopt) printf '%s\n' --name --profile --mode --ray-address --service-base-url --python-executable --python-conda-env --json ;;
    activate|shell) printf '%s\n' --print-script ;;
    shell-init) printf '%s\n' --shell --rc-file --install --print-script --json ;;
    self)
      case "${sub}" in
        install|uninstall|doctor) printf '%s\n' --shell --rc-file --json ;;
      esac
      ;;
    ray)
      case "${sub}" in
        status|disconnect|warmup) printf '%s\n' --json ;;
        connect) printf '%s\n' --address --json ;;
        start-local) printf '%s\n' --host --port --client-port --dashboard-port --no-persist --json ;;
        stop-local) printf '%s\n' --force --keep-address --json ;;
      esac
      ;;
    service)
      case "${sub}" in
        start) printf '%s\n' --host --port --app-module --reset-manager --ray-address --no-warmup --warmup-ray-address --no-persist-config --json ;;
        restart) printf '%s\n' --host --port --app-module --reset-manager --ray-address --no-warmup --warmup-ray-address --no-persist-config --force --json ;;
        stop) printf '%s\n' --port --force --json ;;
        status|health) printf '%s\n' --host --port --json ;;
        logs) printf '%s\n' --port --tail --json ;;
        logs-follow) printf '%s\n' --port ;;
        reset-manager) printf '%s\n' --ray-address --json ;;
      esac
      ;;
    project)
      case "${sub}" in
        reload-runtime) printf '%s\n' --json ;;
        export-requirements) printf '%s\n' --output --json ;;
      esac
      ;;
    env) [[ "${sub}" == "status" ]] && printf '%s\n' --check --json ;;
    config)
      case "${sub}" in
        list|show|validate) printf '%s\n' --json ;;
        render) printf '%s\n' --view ;;
      esac
      ;;
    experiment)
      case "${sub}" in
        list|describe|clone) printf '%s\n' --json ;;
      esac
      ;;
    run) printf '%s\n' --json ;;
    plan)
      case "${sub}" in
        validate|render|run|list|status|result|logs) printf '%s\n' --json ;;
      esac
      [[ "${sub}" == "list" ]] && printf '%s\n' --status
      [[ "${sub}" == "result" ]] && printf '%s\n' --view
      [[ "${sub}" == "logs" ]] && printf '%s\n' --tail
      ;;
    jobs)
      case "${sub}" in
        status|cancel) printf '%s\n' --json ;;
        list) printf '%s\n' --status --json ;;
        logs) printf '%s\n' --tail --json ;;
        result) printf '%s\n' --view --include-config --json ;;
        step-trace) printf '%s\n' --episode --start-step --end-step --limit --json ;;
      esac
      ;;
    artifacts)
      case "${sub}" in
        list|pull) printf '%s\n' --json ;;
      esac
      ;;
    tensorboard)
      case "${sub}" in
        start) printf '%s\n' --job-id --logdir --host --port --include-config --json ;;
        status|stop) printf '%s\n' --json ;;
      esac
      ;;
    data)
      case "${sub}" in
        query) printf '%s\n' --json ;;
        export-csv) printf '%s\n' --output --json ;;
      esac
      ;;
  esac
}

_rayexp_option_value_choices() {
  local option="$1"
  local top="$2"
  local sub="$3"
  case "${option}:${top}:${sub}" in
    --shell:shell-init:|--shell:self:install|--shell:self:uninstall|--shell:self:doctor) printf '%s\n' auto bash zsh fish ;;
    --profile:init:|--profile:adopt:) printf '%s\n' cli http ;;
    --mode:init:|--mode:adopt:) printf '%s\n' direct service ;;
    --status:plan:list|--status:jobs:list) printf '%s\n' submitted pending running succeeded failed canceled canceling ;;
    --view:config:render) printf '%s\n' full summary ;;
    --view:plan:result) printf '%s\n' full summary ;;
    --view:jobs:result) printf '%s\n' full compact summary metrics artifacts configs ;;
  esac
}

_rayexp_complete_option_value() {
  local option="$1"
  local top="$2"
  local sub="$3"
  local current="$4"
  local choices
  case "${option}" in
    --project-dir) _rayexp_complete_directories "${current}" ;;
    --rc-file|--logdir|--output) _rayexp_complete_files "${current}" ;;
    --job-id) _rayexp_complete_job_ids "${current}" ;;
    *)
      choices="$(_rayexp_option_value_choices "${option}" "${top}" "${sub}")"
      if [[ -n "${choices}" ]]; then
        COMPREPLY=( $(compgen -W "${choices}" -- "${current}") )
      else
        COMPREPLY=()
      fi
      ;;
  esac
}

_rayexp_positional_kind() {
  local top="$1"
  local sub="$2"
  local count="$3"
  case "${top}:${sub}:${count}" in
    config:show:2) printf '%s\n' config_ref ;;
    config:validate:2|config:render:2|experiment:describe:2|experiment:clone:2|run::1) printf '%s\n' experiment_ref ;;
    plan:validate:2|plan:render:2|plan:run:2) printf '%s\n' plan_ref ;;
    plan:status:2|plan:result:2|plan:logs:2) printf '%s\n' plan_run_id ;;
    jobs:status:2|jobs:logs:2|jobs:result:2|jobs:step-trace:2|jobs:cancel:2|artifacts:list:2|artifacts:pull:2) printf '%s\n' job_id ;;
    data:query:2|data:export-csv:2) printf '%s\n' query_ref ;;
  esac
}

_rayexp_complete_kind() {
  local kind="$1"
  local current="$2"
  case "${kind}" in
    experiment_ref) _rayexp_complete_relative_yaml "experiments" "${current}" ;;
    config_ref) _rayexp_complete_relative_yaml "$(_rayexp_config_base_rel)" "${current}" ;;
    plan_ref) _rayexp_complete_relative_yaml "plans" "${current}" ;;
    job_id) _rayexp_complete_job_ids "${current}" ;;
    plan_run_id) _rayexp_complete_plan_run_ids "${current}" ;;
    query_ref) _rayexp_complete_relative_json "." "${current}" ;;
    *) COMPREPLY=() ;;
  esac
}

_rayexp_complete_positional() {
  local top="$1"
  local sub="$2"
  local count="$3"
  local current="$4"
  local kind

  if [[ -z "${top}" ]]; then
    COMPREPLY=( $(compgen -W "$(_rayexp_top_commands)" -- "${current}") )
    return 0
  fi

  if [[ -z "${sub}" ]]; then
    case "${top}" in
      self|ray|service|project|config|experiment|plan|jobs|artifacts|tensorboard|data)
        COMPREPLY=( $(compgen -W "$(_rayexp_subcommands "${top}")" -- "${current}") )
        return 0
        ;;
    esac
  fi

  kind="$(_rayexp_positional_kind "${top}" "${sub}" "${count}")"
  if [[ -n "${kind}" ]]; then
    _rayexp_complete_kind "${kind}" "${current}"
    return 0
  fi

  COMPREPLY=()
}

_rayexp_completion() {
  local current previous
  local -a positionals
  local top="" sub=""
  COMPREPLY=()
  current="${COMP_WORDS[COMP_CWORD]}"
  previous="${COMP_WORDS[COMP_CWORD-1]}"

  _rayexp_collect_positionals
  positionals=( "${RAYEXP_COMPLETION_POSITIONALS[@]}" )
  [[ ${#positionals[@]} -ge 1 ]] && top="${positionals[0]}"
  [[ ${#positionals[@]} -ge 2 ]] && sub="${positionals[1]}"

  if _rayexp_option_requires_value "${previous}"; then
    _rayexp_complete_option_value "${previous}" "${top}" "${sub}" "${current}"
    return 0
  fi

  if [[ "${current}" == -* ]]; then
    COMPREPLY=( $(compgen -W "$(_rayexp_option_candidates "${top}" "${sub}")" -- "${current}") )
    return 0
  fi

  _rayexp_complete_positional "${top}" "${sub}" "${#positionals[@]}" "${current}"
  return 0
}

complete -o nosort -F _rayexp_completion rayexp
