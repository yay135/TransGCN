#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_root}"

runtime_dir="${TRANSGCN_RUNTIME_DIR:-${repo_root}/.runtime}"
if [[ -z "${TRANSGCN_RUNTIME_DIR:-}" ]]; then
  fallback_runtime_dir="${HOME:-}/.cache/transgcn_pipeline_upload_runtime"
  if [[ ! -d "${runtime_dir}/envs/figure6_windows_stack_linux" \
      && -d "${fallback_runtime_dir}/envs/figure6_windows_stack_linux" ]]; then
    runtime_dir="${fallback_runtime_dir}"
  fi
fi
if [[ "${runtime_dir}" != /* ]]; then
  runtime_dir="${repo_root}/${runtime_dir}"
fi
conda_hook="${runtime_dir}/miniforge/etc/profile.d/conda.sh"
environment_prefix="${runtime_dir}/envs/figure6_windows_stack_linux"

if [[ ! -f "${conda_hook}" ]]; then
  echo "Miniforge activation script not found: ${conda_hook}" >&2
  echo "Set TRANSGCN_RUNTIME_DIR to the Linux runtime directory, or run setup_linux.sh first." >&2
  exit 2
fi
if [[ ! -d "${environment_prefix}" ]]; then
  echo "The dedicated Figure 6 environment is missing: ${environment_prefix}" >&2
  echo "Create it with: \"${runtime_dir}/miniforge/bin/conda\" env create --prefix \"${environment_prefix}\" --file analyses/environment-figure6-windows-stack.yml" >&2
  exit 2
fi

source "${conda_hook}"
conda activate "${environment_prefix}"
if [[ "$(realpath "${CONDA_PREFIX}")" != "$(realpath "${environment_prefix}")" ]]; then
  echo "Failed to activate the required Figure 6 environment: ${environment_prefix}" >&2
  exit 2
fi

if [[ "$#" -eq 0 ]]; then
  set -- python analyses/code/figure6/run_figure6_end_to_end.py
fi

exec "$@"
