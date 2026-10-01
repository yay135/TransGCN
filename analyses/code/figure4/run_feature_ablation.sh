#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PACKAGE_ROOT="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
CORE="$PACKAGE_ROOT/core"
OUT_DIR="$PACKAGE_ROOT/runs/figure4f_edge_ablation"
XENIUM_H5AD="$PACKAGE_ROOT/data/prepared_tangram/colon_cancer/colon_xenium.h5ad"
SCRNA_H5AD="$PACKAGE_ROOT/data/prepared_tangram/colon_cancer/colon_scrna_tangram_coords.trim_50000_2000.h5ad"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MASK_FRAC="${MASK_FRAC:-0.16}"
SAMPLE_SCALE="${SAMPLE_SCALE:-3}"
SEED="${SEED:-42}"
PYTHON_BIN="${PYTHON_BIN:-python}"

usage() {
  cat <<'EOF'
Usage: bash run_feature_ablation.sh [options]
  --xenium-h5ad PATH  Colon cancer Xenium input (default: bundled prepared input)
  --scrna-h5ad PATH   Colon cancer scRNA input (default: bundled prepared input)
  --out-dir PATH      New/empty output directory (default: runs/figure4f_edge_ablation)
  --device DEVICE     cuda or cpu (default: cuda)
  --epochs N          Training epochs per edge feature (default: 1000)
  --batch-size N      Training batch size (default: 2)
  --mask-frac FLOAT   Masked-gene fraction (default: 0.16)
  --sample-scale N    Training sample scale (default: 3)
  --seed N            Random seed (default: 42)
  --python PATH       Python executable (default: python)
EOF
}

while (($#)); do
  case "$1" in
    --xenium-h5ad) XENIUM_H5AD="${2:?Missing value}"; shift 2 ;;
    --scrna-h5ad) SCRNA_H5AD="${2:?Missing value}"; shift 2 ;;
    --out-dir) OUT_DIR="${2:?Missing value}"; shift 2 ;;
    --device) DEVICE="${2:?Missing value}"; shift 2 ;;
    --epochs) EPOCHS="${2:?Missing value}"; shift 2 ;;
    --batch-size) BATCH_SIZE="${2:?Missing value}"; shift 2 ;;
    --mask-frac) MASK_FRAC="${2:?Missing value}"; shift 2 ;;
    --sample-scale) SAMPLE_SCALE="${2:?Missing value}"; shift 2 ;;
    --seed) SEED="${2:?Missing value}"; shift 2 ;;
    --python) PYTHON_BIN="${2:?Missing value}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -f "$XENIUM_H5AD" ]] || { echo "Missing Xenium input: $XENIUM_H5AD" >&2; exit 2; }
[[ -f "$SCRNA_H5AD" ]] || { echo "Missing scRNA input: $SCRNA_H5AD" >&2; exit 2; }
[[ -f "$CORE/benchmark_transgcn.py" ]] || { echo "Missing TransGCN benchmark runner under $CORE" >&2; exit 2; }

if [[ "$OUT_DIR" != /* ]]; then OUT_DIR="$PWD/$OUT_DIR"; fi
if [[ -e "$OUT_DIR" ]] && [[ -n "$(find "$OUT_DIR" -mindepth 1 -print -quit)" ]]; then
  echo "Output directory must be new or empty: $OUT_DIR" >&2
  exit 2
fi
mkdir -p "$OUT_DIR"

EDGE_GENE_LIST="$PACKAGE_ROOT/edges/HOMO_SAPIENS.tsv_genes.txt"
declare -a FEATURES=(
  "results_400K_COR|$PACKAGE_ROOT/edges/HOMO_SAPIENS.tsv_cor.npy.gz"
  "results_400K_COV|$PACKAGE_ROOT/edges/HOMO_SAPIENS.tsv_cov.npy.gz"
  "results_400K_Ratio_MAD|$PACKAGE_ROOT/edges/HOMO_SAPIENS.tsv_ratio_MAD_inv.npy.gz"
  "results_Human_scRNAseq_COR|$PACKAGE_ROOT/edges/human_logcounts.csv_cor.npy.gz"
  "results_Human_scRNAseq_COV|$PACKAGE_ROOT/edges/human_logcounts.csv_cov.npy.gz"
  "results_Human_scRNAseq_Ratio_MAD|$PACKAGE_ROOT/edges/human_logcounts.csv_ratio_MAD_inv.npy.gz"
)

RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
for feature in "${FEATURES[@]}"; do
  IFS='|' read -r name matrix <<< "$feature"
  [[ -f "$matrix" ]] || { echo "Missing edge matrix: $matrix" >&2; exit 2; }
  run_dir="$OUT_DIR/runs/$name"
  mkdir -p "$run_dir"
  echo "===== $name ($RUN_STAMP) ====="
  (
    cd "$CORE"
    "$PYTHON_BIN" benchmark_transgcn.py \
      --run_dir "$run_dir" \
      --xenium_h5ad "$XENIUM_H5AD" \
      --scrna_h5ad "$SCRNA_H5AD" \
      --mode LSGO \
      --mask_frac "$MASK_FRAC" \
      --device "$DEVICE" \
      --flag "figure4f_${name}_${RUN_STAMP}" \
      --epochs "$EPOCHS" \
      --batch_size "$BATCH_SIZE" \
      --sample_scale "$SAMPLE_SCALE" \
      --seed "$SEED" \
      --pre_normalized_sc \
      --pre_normalized_xe \
      --edge_cov_gene_list "$matrix" "$EDGE_GENE_LIST"
  ) 2>&1 | tee "$run_dir/runner.log"

  mapfile -t benchmark_dirs < <(find "$run_dir" -mindepth 1 -maxdepth 1 -type d -name 'benchmark_*' -print)
  if ((${#benchmark_dirs[@]} != 1)); then
    echo "Expected one completed benchmark directory for $name; found ${#benchmark_dirs[@]}" >&2
    exit 1
  fi
  mapfile -t true_files < <(find "${benchmark_dirs[0]}" -maxdepth 1 -type f -name 'X_true_masked_transgcn*.csv' -print)
  mapfile -t pred_files < <(find "${benchmark_dirs[0]}" -maxdepth 1 -type f -name 'X_pred_masked_transgcn*.csv' -print)
  if ((${#true_files[@]} != 1 || ${#pred_files[@]} != 1)); then
    echo "Expected one true/prediction pair for $name; found ${#true_files[@]} true and ${#pred_files[@]} predicted files" >&2
    exit 1
  fi
  result_dir="$OUT_DIR/$name"
  mkdir -p "$result_dir"
  cp -- "${true_files[0]}" "$result_dir/X_true_masked_transgcn.csv"
  cp -- "${pred_files[0]}" "$result_dir/X_pred_masked_transgcn.csv"
done

printf 'All six feature runs and plot inputs are saved under %s\n' "$OUT_DIR"
printf 'Create Figure 4F with: Rscript "%s/plot_feature_ablation.R" --input-dir "%s" --output-dir "%s"\n' \
  "$SCRIPT_DIR" "$OUT_DIR" "$OUT_DIR"
