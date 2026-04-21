set -l current_file (status filename)
set -l script_dir (cd (dirname $current_file); pwd)
set -l repo_root (cd "$script_dir/.."; pwd)

if not contains -- $script_dir $PATH
    set -gx PATH $script_dir $PATH
end

if set -q PYTHONPATH
    if not contains -- $repo_root (string split ":" -- $PYTHONPATH)
        set -gx PYTHONPATH "$repo_root:$PYTHONPATH"
    end
else
    set -gx PYTHONPATH $repo_root
end

set -gx RAYEXP_REPO_ROOT $repo_root

set -l completion_cache_dir
if set -q XDG_CACHE_HOME
    set completion_cache_dir "$XDG_CACHE_HOME/rayexp"
else
    set completion_cache_dir "$HOME/.cache/rayexp"
end

function __rayexp_refresh_completion_cache --argument shell_name cache_dir repo_root
    mkdir -p "$cache_dir" 2>/dev/null
    set -l cache_path "$cache_dir/completion-$shell_name.generated"
    set -l source_path "$repo_root/src/cli/app.py"
    if not test -f "$cache_path"; or test "$source_path" -nt "$cache_path"
        if type -q rayexp
            set -l tmp_path "$cache_path.tmp."(random)
            if rayexp __completion-script --shell $shell_name > "$tmp_path" 2>/dev/null
                mv "$tmp_path" "$cache_path"
            else
                rm -f "$tmp_path" 2>/dev/null
            end
        end
    end
    if test -f "$cache_path"
        source "$cache_path"
    end
end

if test -f "$script_dir/rayexp-completion.fish"
    source "$script_dir/rayexp-completion.fish"
    __rayexp_refresh_completion_cache fish "$completion_cache_dir" "$repo_root"
end
