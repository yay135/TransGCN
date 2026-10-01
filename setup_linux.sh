#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "This setup script must run in Linux or WSL." >&2
  exit 1
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
runtime_root="${TRANSGCN_RUNTIME_DIR:-${repo_root}/.runtime}"
if [[ "${runtime_root}" != /* ]]; then
  runtime_root="${repo_root}/${runtime_root}"
fi
environment_name="transgcn311_repro"
environment_prefix="${runtime_root}/envs/${environment_name}"
miniforge_prefix="${runtime_root}/miniforge"
miniforge_version="26.7.2-0"
installer_name="Miniforge3-${miniforge_version}-Linux-x86_64.sh"
installer_path="${runtime_root}/${installer_name}"
installer_url="https://github.com/conda-forge/miniforge/releases/download/${miniforge_version}/${installer_name}"
installer_sha256="281b0ac7d550802efc81af633225a5e6116d29ae72f3ab4eae7168c3931a4c05"

if [[ -e "${environment_prefix}" ]]; then
  echo "Environment path already exists; refusing to overwrite it: ${environment_prefix}" >&2
  echo "If this is a partial failed install, the directory was left untouched. Retry with TRANSGCN_RUNTIME_DIR set to a new absolute path on the native Linux filesystem." >&2
  exit 1
fi

mkdir -p "${runtime_root}"
if [[ ! -x "${miniforge_prefix}/bin/conda" ]]; then
  command -v curl >/dev/null 2>&1 || { echo "curl is required to bootstrap Miniforge." >&2; exit 1; }
  command -v sha256sum >/dev/null 2>&1 || { echo "sha256sum is required to verify Miniforge." >&2; exit 1; }
  echo "Downloading the pinned Miniforge ${miniforge_version} installer..."
  curl --fail --location --silent --show-error --retry 3 "${installer_url}" --output "${installer_path}"
  printf '%s  %s\n' "${installer_sha256}" "${installer_path}" | sha256sum --check --status || {
    echo "Miniforge installer checksum verification failed." >&2
    exit 1
  }
  bash "${installer_path}" -b -p "${miniforge_prefix}"
fi

conda_exe="${miniforge_prefix}/bin/conda"
export CONDA_PKGS_DIRS="${runtime_root}/conda_pkgs"
export CONDA_ENVS_PATH="${runtime_root}/envs"
export PIP_CACHE_DIR="${runtime_root}/pip_cache"

echo "Creating the pinned Linux environment at ${environment_prefix}"
PIP_EXTRA_INDEX_URL="https://download.pytorch.org/whl/cu126" \
  "${conda_exe}" env create --prefix "${environment_prefix}" --file "${repo_root}/environment.yml"

echo "Checking the newly created environment..."
"${conda_exe}" run --prefix "${environment_prefix}" \
  python "${repo_root}/tools/check_environment.py"

echo "Environment ready. Activate it with:"
echo "  source ${miniforge_prefix}/etc/profile.d/conda.sh"
echo "  conda activate ${environment_prefix}"
