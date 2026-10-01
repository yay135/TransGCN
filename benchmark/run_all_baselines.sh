#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TOOLS="$ROOT/benchmark/tools"
PATHWAYS="$ROOT/benchmark/data/pathways.gmt"
export RENV_PROJECT="${RENV_PROJECT:-$ROOT/benchmark}"
export R_PROFILE_USER="${R_PROFILE_USER:-$ROOT/benchmark/.Rprofile}"

if [[ $# -lt 2 || $# -gt 3 ]]; then
  printf 'Usage: bash benchmark/run_all_baselines.sh XENIUM_H5AD SCRNA_H5AD [OUTPUT_DIR]\n' >&2
  exit 2
fi

resolve_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "$PWD" "$1" ;;
  esac
}

XENIUM_H5AD="$(resolve_path "$1")"
SCRNA_H5AD="$(resolve_path "$2")"
OUT_BASE="$(resolve_path "${3:-runs/baselines}")"
PYTHON_BIN="${PYTHON_BIN:-python}"
RSCRIPT_BIN="${RSCRIPT_BIN:-Rscript}"
STPLUS_DEVICE="${STPLUS_DEVICE:-cuda}"

for input_file in "$XENIUM_H5AD" "$SCRNA_H5AD" "$PATHWAYS"; do
  if [[ ! -f "$input_file" ]]; then
    printf 'Missing input file: %s\n' "$input_file" >&2
    exit 2
  fi
done

mkdir -p "$OUT_BASE"
if [[ -n "$(find "$OUT_BASE" -mindepth 1 -print -quit)" ]]; then
  printf 'Output directory must be empty: %s\n' "$OUT_BASE" >&2
  exit 2
fi

cd "$ROOT"

printf 'Running GraphST\n'
"$PYTHON_BIN" "$TOOLS/benchmark_graphST.py" \
  --st_h5ad "$XENIUM_H5AD" --sc_h5ad "$SCRNA_H5AD" \
  --device cpu --mask_ratio 0.25 --pre_normalized_sc \
  --out_dir "$OUT_BASE/graphst"

printf 'Running stPlus\n'
"$PYTHON_BIN" "$TOOLS/benchmark_stplus.py" \
  --adata_sp "$XENIUM_H5AD" --adata_sc "$SCRNA_H5AD" \
  --mask_ratio 0.75 --pre_normalized_sc --device "$STPLUS_DEVICE" \
  --out_dir "$OUT_BASE/stplus"

printf 'Running SpaGE-style MNN\n'
"$PYTHON_BIN" "$TOOLS/benchmark_spage.py" \
  --xenium_h5ad "$XENIUM_H5AD" --scrna_h5ad "$SCRNA_H5AD" \
  --mode LSGO --mask_frac 0.16 --n_components 80 --knn 50 \
  --out_dir "$OUT_BASE/spage" --align mnn --mnn_k 50 --no_zscore \
  --pre_normalized_sc

printf 'Running Tangram\n'
"$PYTHON_BIN" "$TOOLS/benchmark_tangram.py" \
  --xenium_h5ad "$XENIUM_H5AD" --scrna_h5ad "$SCRNA_H5AD" \
  --mode LSGO --mask_frac 0.16 --epochs 500 --device cpu \
  --out_dir "$OUT_BASE/tangram" --pre_normalized_sc

printf 'Running Seurat\n'
"$RSCRIPT_BIN" "$TOOLS/benchmark_seurat_transfer_memory_efficient.R" \
  --xenium_h5ad "$XENIUM_H5AD" --scrna_h5ad "$SCRNA_H5AD" \
  --mode LSGO --mask_frac 0.16 --out_dir "$OUT_BASE/seurat" \
  --pre_normalized_sc

printf 'Running PASTA\n'
"$PYTHON_BIN" "$TOOLS/benchmark_pasta.py" \
  --xenium_h5ad "$XENIUM_H5AD" --scrna_h5ad "$SCRNA_H5AD" \
  --pathways "$PATHWAYS" --pasta_repo "$ROOT/benchmark/vendor/PASTA" \
  --mask_frac 0.16 --epochs 500 --device cpu \
  --out_dir "$OUT_BASE/pasta" --pre_normalized_sc

printf 'All six baselines completed. Results: %s\n' "$OUT_BASE"
