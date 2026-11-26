#!/usr/bin/env bash

setup_drone2d() (
    local project_dir env_path torch_cpu=false
    case "${1:-}" in
        --torch-cpu) torch_cpu=true; shift ;;
    esac
    if (( $# != 0 )); then
        printf 'Usage: bash setup_install.sh [--torch-cpu]\n' >&2
        return 2
    fi

    project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return "$?"
    env_path="$project_dir/.venv"

    if ! command -v conda >/dev/null 2>&1; then
        printf 'Conda must be available on PATH.\n' >&2
        return 1
    fi

    cd -- "$project_dir" || return "$?"
    if [[ ! -f "$env_path/conda-meta/history" ]]; then
        conda create --yes --prefix "$env_path" python=3.12 pip || return "$?"
    fi
    if [[ "$torch_cpu" == true ]]; then
        printf 'Installing CPU-only PyTorch into %s\n' "$env_path"
        # Replace any existing GPU build. The editable install resolves dependencies.
        conda run --no-capture-output --prefix "$env_path" \
            python -m pip install --no-input --force-reinstall --no-deps \
            --index-url https://download.pytorch.org/whl/cpu torch || return "$?"
    fi

    printf 'Installing the project into %s\n' "$env_path"
    conda run --no-capture-output --prefix "$env_path" \
        python -m pip install --no-input -e . || return "$?"

    cat > init.sh <<'INIT' || return "$?"
#!/usr/bin/env bash

activate_drone2d() {
    if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
        printf 'Run source init.sh to activate the environment in your current shell.\n' >&2
        return 1
    fi

    local conda_base project_dir
    conda_base="$(conda info --base)" || return "$?"
    project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return "$?"
    source "$conda_base/etc/profile.d/conda.sh" || return "$?"
    conda activate "$project_dir/.venv"
}

activate_drone2d
INIT
    printf 'Setup complete. Run source init.sh to activate the environment.\n'
)

setup_drone2d "$@"
