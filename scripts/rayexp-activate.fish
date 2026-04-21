set -l current_file (status filename)
set -l script_dir (cd (dirname $current_file); pwd)
set -l repo_root (cd "$script_dir/.."; pwd)
set -l shell_init_script "$script_dir/rayexp-shell-init.fish"

function __rayexp_find_project_root --argument cwd
    set -l current (cd $cwd; pwd)
    while test "$current" != "/"
        if test -f "$current/.rayexp/project.yaml"
            echo $current
            return 0
        end
        set current (dirname "$current")
    end
    return 1
end

set -l target_input ""
if test (count $argv) -ge 1
    set target_input $argv[1]
end

set -l target_project ""
if test -n "$target_input"
    if not test -d "$target_input"
        echo "rayexp activate error: project_dir does not exist: $target_input" >&2
        return 1
    end
    set target_project (cd "$target_input"; pwd)
else
    set target_project (__rayexp_find_project_root $PWD 2>/dev/null)
end

if not set -q RAYEXP_OLD_FISH_PROMPT_DEFINED
    if functions -q fish_prompt
        functions -c fish_prompt __rayexp_original_fish_prompt
        set -gx RAYEXP_OLD_FISH_PROMPT_DEFINED 1
    else
        set -gx RAYEXP_OLD_FISH_PROMPT_DEFINED 0
    end
end

if not set -q RAYEXP_OLD_PROJECT_DIR
    if set -q RAYEXP_PROJECT_DIR
        set -gx RAYEXP_OLD_PROJECT_DIR $RAYEXP_PROJECT_DIR
    else
        set -gx RAYEXP_OLD_PROJECT_DIR ""
    end
end

source "$shell_init_script"

if test -n "$target_project"
    set -gx RAYEXP_PROJECT_DIR $target_project
else
    set -e RAYEXP_PROJECT_DIR
end

function fish_prompt
    set -l label rayexp
    if set -q RAYEXP_PROJECT_DIR
        set label "rayexp:"(basename "$RAYEXP_PROJECT_DIR")
    end
    printf '(%s) ' $label
    if functions -q __rayexp_original_fish_prompt
        __rayexp_original_fish_prompt
    end
end

function rayexp_deactivate
    if test "$RAYEXP_OLD_FISH_PROMPT_DEFINED" = "1"
        functions -e fish_prompt
        functions -c __rayexp_original_fish_prompt fish_prompt
        functions -e __rayexp_original_fish_prompt
    else
        functions -e fish_prompt
    end

    if test -n "$RAYEXP_OLD_PROJECT_DIR"
        set -gx RAYEXP_PROJECT_DIR $RAYEXP_OLD_PROJECT_DIR
    else
        set -e RAYEXP_PROJECT_DIR
    end

    set -e RAYEXP_OLD_PROJECT_DIR
    set -e RAYEXP_OLD_FISH_PROMPT_DEFINED
    set -e RAYEXP_REPO_ROOT
    functions -e rayexp_deactivate
end

echo "rayexp shell activated"
echo "  repo: $repo_root"
if set -q RAYEXP_PROJECT_DIR
    echo "  project: $RAYEXP_PROJECT_DIR"
    echo "  quick start: rayexp status | rayexp config list | rayexp train experiments/train_demo.yaml"
else
    echo "  project: not bound"
    echo "  quick start: cd <project> && rayexp status"
end
