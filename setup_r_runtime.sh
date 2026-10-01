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

conda_exe="${runtime_root}/miniforge/bin/conda"
r_environment_prefix="${runtime_root}/r-runtime"

if [[ ! -x "${conda_exe}" ]]; then
  echo "Pinned Miniforge was not found at ${conda_exe}. Run setup_linux.sh first with the same TRANSGCN_RUNTIME_DIR." >&2
  exit 1
fi

if [[ -e "${r_environment_prefix}" ]]; then
  echo "R runtime path already exists; refusing to overwrite it: ${r_environment_prefix}" >&2
  echo "If this is a partial failed install, the directory was left untouched. Retry with TRANSGCN_RUNTIME_DIR set to a new absolute path on the native Linux filesystem." >&2
  exit 1
fi

mkdir -p "${runtime_root}"
export CONDA_PKGS_DIRS="${runtime_root}/conda_pkgs"

echo "Creating the pinned R runtime at ${r_environment_prefix}"
CONDA_CHANNEL_PRIORITY=strict "${conda_exe}" env create \
  --yes \
  --prefix "${r_environment_prefix}" \
  --file "${repo_root}/environment-r.yml"

echo "Checking R runtime version..."
"${conda_exe}" run --prefix "${r_environment_prefix}" \
  Rscript --vanilla -e 'stopifnot(as.character(getRversion()) == "4.4.1"); cat(R.version.string, "\n")'

echo "R runtime ready. After activating the Python environment, expose R with:"
echo "  export PATH=\"${r_environment_prefix}/bin:\$PATH\""
echo "  export TRANSGCN_R_PREFIX=\"${r_environment_prefix}\""
echo "  export PKG_CONFIG_PATH=\"${r_environment_prefix}/lib/pkgconfig:${r_environment_prefix}/share/pkgconfig:\${PKG_CONFIG_PATH:-}\""
echo "  export R_MAKEVARS_SITE=\"${repo_root}/reproducibility/Makevars.site\""
echo "  export LIBARROW_BINARY=linux-x86_64"
echo "  export LIBARROW_BUILD=false"
echo "Keep renv libraries and downloads outside the checkout with:"
echo "  export RENV_PATHS_LIBRARY_ROOT=\"${runtime_root}/renv_libraries\""
echo "  export RENV_PATHS_CACHE=\"${runtime_root}/renv_cache\""
echo "Then restore the project packages from analyses/ and benchmark/ with renv::restore()."
