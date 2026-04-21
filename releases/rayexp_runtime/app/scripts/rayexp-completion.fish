function __rayexp_project_root
    if set -q RAYEXP_PROJECT_DIR
        if test -f "$RAYEXP_PROJECT_DIR/.rayexp/project.yaml"
            echo $RAYEXP_PROJECT_DIR
            return 0
        end
    end
    set -l current $PWD
    while test "$current" != "/"
        if test -f "$current/.rayexp/project.yaml"
            echo $current
            return 0
        end
        set current (dirname "$current")
    end
    return 1
end

function __rayexp_option_requires_value --argument option
    switch $option
        case --project-dir --name --profile --mode --ray-address --service-base-url --python-executable --python-conda-env --shell --rc-file --address --host --port --client-port --dashboard-port --app-module --warmup-ray-address --tail --view --job-id --logdir --episode --start-step --end-step --limit --output --status
            return 0
    end
    return 1
end

function __rayexp_collect_positionals
    set -l output
    set -l skip_next 0
    for token in $argv
        if test $skip_next -eq 1
            set skip_next 0
            continue
        end
        if string match -rq '^--[^=]+=.*' -- $token
            continue
        end
        if __rayexp_option_requires_value $token
            set skip_next 1
            continue
        end
        if string match -q -- '-*' $token
            continue
        end
        set -a output $token
    end
    printf '%s\n' $output
end

function __rayexp_list_relative_matches --argument base_rel current mode
    set -l project_root (__rayexp_project_root 2>/dev/null)
    if test -z "$project_root"
        return 0
    end
    set -l base_name (basename -- "$base_rel")
    if test -n "$current"
        if test "$base_rel" != "."
            if string match -q -- "$current*" $base_name; or string match -q -- "$current*" $base_rel
                echo "$base_rel/"
            end
        end
    end

    set -l search_dir ""
    set -l prefix_name $current
    if test -n "$current"
        if string match -q '*/*' -- $current
            set search_dir "$project_root/"(dirname -- $current)
            set prefix_name (basename -- $current)
        end
    end
    if test -z "$search_dir"
        set search_dir "$project_root/$base_rel"
    end
    if not test -d "$search_dir"
        return 0
    end

    for item in "$search_dir"/*
        if not test -e "$item"
            continue
        end
        set -l name (basename -- $item)
        if test -n "$prefix_name"
            if not string match -q -- "$prefix_name*" $name
                continue
            end
        end
        set -l rel (string replace -r "^"(string escape --style=regex -- "$project_root/") "" -- $item)
        if test -d "$item"
            echo "$rel/"
            continue
        end
        switch $mode
            case yaml
                if not string match -rq '\.ya?ml$' -- $item
                    continue
                end
            case json
                if not string match -rq '\.json$' -- $item
                    continue
                end
        end
        echo $rel
    end
end

function __rayexp_config_base_rel
    set -l project_root (__rayexp_project_root 2>/dev/null)
    if test -n "$project_root"
        if test -d "$project_root/resources/default_config"
            echo resources/default_config
            return 0
        end
        if test -d "$project_root/configs"
            echo configs
            return 0
        end
    end
    echo resources/default_config
end

function __rayexp_list_job_ids
    set -l project_root (__rayexp_project_root 2>/dev/null)
    if test -z "$project_root"
        return 0
    end
    for root in \
        "$project_root/artifacts/exported/jobs" \
        "$project_root/artifacts/persisted/jobs" \
        "$project_root/artifacts/jobs" \
        "$project_root/outputs/jobs"
        if not test -d "$root"
            continue
        end
        for item in "$root"/*
            if test -d "$item"
                basename -- $item
            end
        end
    end
    set -l ephemeral "$project_root/.rayexp/runtime/ephemeral_jobs.json"
    if test -f "$ephemeral"
        grep -oE '"[A-Za-z0-9_-]{8,}"[[:space:]]*:' "$ephemeral" | sed -E 's/"([^"]+)".*/\1/' 2>/dev/null
    end
end

function __rayexp_list_plan_run_ids
    set -l project_root (__rayexp_project_root 2>/dev/null)
    if test -z "$project_root"
        return 0
    end
    set -l runs_root "$project_root/.rayexp/plan_store/runs"
    if not test -d "$runs_root"
        return 0
    end
    for item in "$runs_root"/*
        if test -d "$item"
            basename -- $item
        end
    end
end

function __rayexp_static_candidates --argument top sub
    if test -z "$top"
        printf '%s\n' status inspect doctor env init adopt activate shell shell-init self ray service project config experiment run plan jobs artifacts tensorboard data
        return 0
    end
    if test -z "$sub"
        switch $top
            case self
                printf '%s\n' install uninstall doctor
            case ray
                printf '%s\n' status connect disconnect warmup start-local stop-local
            case service
                printf '%s\n' start stop restart status health logs logs-follow reset-manager
            case project
                printf '%s\n' reload-runtime export-requirements
            case env
                printf '%s\n' status
            case config
                printf '%s\n' list show validate render
            case experiment
                printf '%s\n' list describe clone
            case plan
                printf '%s\n' validate render run list status result logs
            case jobs
                printf '%s\n' status list logs result step-trace cancel
            case artifacts
                printf '%s\n' list pull
            case tensorboard
                printf '%s\n' start status stop
            case data
                printf '%s\n' query export-csv
        end
    end
end

function __rayexp_option_candidates --argument top sub
    printf '%s\n' --project-dir --debug
    switch $top
        case inspect doctor
            printf '%s\n' --json
        case init adopt
            printf '%s\n' --name --profile --mode --ray-address --service-base-url --python-executable --python-conda-env --json
        case activate shell
            printf '%s\n' --print-script
        case shell-init
            printf '%s\n' --shell --rc-file --install --print-script --json
        case self
            switch $sub
                case install uninstall doctor
                    printf '%s\n' --shell --rc-file --json
            end
        case ray
            switch $sub
                case status disconnect warmup
                    printf '%s\n' --json
                case connect
                    printf '%s\n' --address --json
                case start-local
                    printf '%s\n' --host --port --client-port --dashboard-port --no-persist --json
                case stop-local
                    printf '%s\n' --force --keep-address --json
            end
        case service
            switch $sub
                case start
                    printf '%s\n' --host --port --app-module --reset-manager --ray-address --no-warmup --warmup-ray-address --no-persist-config --json
                case restart
                    printf '%s\n' --host --port --app-module --reset-manager --ray-address --no-warmup --warmup-ray-address --no-persist-config --force --json
                case stop
                    printf '%s\n' --port --force --json
                case status health
                    printf '%s\n' --host --port --json
                case logs
                    printf '%s\n' --port --tail --json
                case logs-follow
                    printf '%s\n' --port
                case reset-manager
                    printf '%s\n' --ray-address --json
            end
        case project
            if test "$sub" = reload-runtime
                printf '%s\n' --json
            else if test "$sub" = export-requirements
                printf '%s\n' --output --json
            end
        case env
            if test "$sub" = status
                printf '%s\n' --check --json
            end
        case config
            switch $sub
                case list show validate
                    printf '%s\n' --json
                case render
                    printf '%s\n' --view
            end
        case experiment
            switch $sub
                case list describe clone
                    printf '%s\n' --json
            end
        case plan
            switch $sub
                case validate render run status
                    printf '%s\n' --json
                case list
                    printf '%s\n' --status --json
                case result
                    printf '%s\n' --view --json
                case logs
                    printf '%s\n' --tail --json
            end
        case run
            printf '%s\n' --json
        case jobs
            switch $sub
                case status cancel
                    printf '%s\n' --json
                case list
                    printf '%s\n' --status --json
                case logs
                    printf '%s\n' --tail --json
                case result
                    printf '%s\n' --view --include-config --json
                case step-trace
                    printf '%s\n' --episode --start-step --end-step --limit --json
            end
        case artifacts
            switch $sub
                case list pull
                    printf '%s\n' --json
            end
        case tensorboard
            switch $sub
                case start
                    printf '%s\n' --job-id --logdir --host --port --include-config --json
                case status stop
                    printf '%s\n' --json
            end
        case data
            switch $sub
                case query
                    printf '%s\n' --json
                case export-csv
                    printf '%s\n' --output --json
            end
    end
end

function __rayexp_option_value_choices --argument option top sub
    switch "$option:$top:$sub"
        case '--shell:shell-init:' '--shell:self:install' '--shell:self:uninstall' '--shell:self:doctor'
            printf '%s\n' auto bash zsh fish
        case '--profile:init:' '--profile:adopt:'
            printf '%s\n' cli http
        case '--mode:init:' '--mode:adopt:'
            printf '%s\n' direct service
        case '--status:plan:list' '--status:jobs:list'
            printf '%s\n' submitted pending running succeeded failed canceled canceling
        case '--view:config:render'
            printf '%s\n' full summary
        case '--view:plan:result'
            printf '%s\n' full summary
        case '--view:jobs:result'
            printf '%s\n' full compact summary metrics artifacts configs
    end
end

function __rayexp_positional_kind --argument top sub count
    switch "$top:$sub:$count"
        case 'config:show:2'
            printf '%s\n' config_ref
        case 'config:validate:2' 'config:render:2' 'experiment:describe:2' 'experiment:clone:2' 'run::1'
            printf '%s\n' experiment_ref
        case 'plan:validate:2' 'plan:render:2' 'plan:run:2'
            printf '%s\n' plan_ref
        case 'plan:status:2' 'plan:result:2' 'plan:logs:2'
            printf '%s\n' plan_run_id
        case 'jobs:status:2' 'jobs:logs:2' 'jobs:result:2' 'jobs:step-trace:2' 'jobs:cancel:2' 'artifacts:list:2' 'artifacts:pull:2'
            printf '%s\n' job_id
        case 'data:query:2' 'data:export-csv:2'
            printf '%s\n' query_ref
    end
end

function __rayexp_complete_kind --argument kind current
    switch $kind
        case experiment_ref
            __rayexp_list_relative_matches experiments $current yaml
        case config_ref
            __rayexp_list_relative_matches (__rayexp_config_base_rel) $current yaml
        case plan_ref
            __rayexp_list_relative_matches plans $current yaml
        case job_id
            __rayexp_list_job_ids | sort -u | string match -r -e "^"(string escape --style=regex -- $current)
        case plan_run_id
            __rayexp_list_plan_run_ids | sort -u | string match -r -e "^"(string escape --style=regex -- $current)
        case query_ref
            __rayexp_list_relative_matches . $current json
    end
end

function __rayexp_fish_complete
    set -l tokens (commandline -opc)
    set -l current (commandline -ct)

    if test (count $tokens) -ge 1
        if test "$tokens[1]" = "rayexp"
            set tokens $tokens[2..-1]
        end
    end

    set -l previous ""
    if test (count $tokens) -ge 1
        set previous $tokens[-1]
    end

    set -l positionals (__rayexp_collect_positionals $tokens)
    set -l top ""
    set -l sub ""
    if test (count $positionals) -ge 1
        set top $positionals[1]
    end
    if test (count $positionals) -ge 2
        set sub $positionals[2]
    end

    if __rayexp_option_requires_value $previous
        switch $previous
            case --project-dir
                __fish_complete_directories $current
            case --rc-file --logdir --output
                __fish_complete_path $current
            case --job-id
                __rayexp_list_job_ids | sort -u | string match -r -e "^"(string escape --style=regex -- $current)
            case '*'
                __rayexp_option_value_choices $previous $top $sub | string match -r -e "^"(string escape --style=regex -- $current)
        end
        return 0
    end

    if string match -q -- '-*' $current
        __rayexp_option_candidates $top $sub | string match -r -e "^"(string escape --style=regex -- $current)
        return 0
    end

    if test -z "$top"
        __rayexp_static_candidates "" "" | string match -r -e "^"(string escape --style=regex -- $current)
        return 0
    end

    if test -z "$sub"
        switch $top
            case self ray service project env config experiment plan jobs artifacts tensorboard data
                __rayexp_static_candidates $top "" | string match -r -e "^"(string escape --style=regex -- $current)
                return 0
        end
    end

    set -l kind (__rayexp_positional_kind $top $sub (count $positionals))
    if test -n "$kind"
        __rayexp_complete_kind $kind $current
    end
end

complete -c rayexp -f -a "(__rayexp_fish_complete)"
