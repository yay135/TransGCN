import os
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, linregress

def find_one_file(folder, prefix):
    matches = sorted(glob.glob(os.path.join(folder, f"{prefix}*")))
    if len(matches) == 0:
        raise FileNotFoundError(f"No file starting with '{prefix}' found in {folder}")
    if len(matches) > 1:
        print(f"[WARN] Multiple files starting with '{prefix}' in {folder}. Using: {matches[0]}")
    return matches[0]


def read_matrix(path):
    """
    Assumes:
      - first column = cell IDs
      - first row = gene names
    """
    df = pd.read_csv(path, index_col=0)
    return df


def safe_gene_corr(pred_vals, true_vals):
    """
    Compute per-gene Pearson correlation across cells.
    pred_vals, true_vals: numpy arrays of shape (n_cells, n_genes)
    Returns: correlations of shape (n_genes,)
    """
    corrs = np.full(pred_vals.shape[1], np.nan, dtype=float)

    for j in range(pred_vals.shape[1]):
        x = pred_vals[:, j]
        y = true_vals[:, j]

        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]

        if len(x) < 2:
            continue
        if np.std(x) == 0 or np.std(y) == 0:
            continue

        corrs[j] = np.corrcoef(x, y)[0, 1]

    return corrs


TISSUE_NAME_MAP = {
    "Brain_Normal": "Brain Normal",
    "Prostate_Normal": "Prostate Normal",
    "GSE205506": "Colon Cancer",
    "GSE72056": "Skin Cancer",
    "GSE227136": "Lung Normal",
    "Human_Breast_Cancer": "Breast Cancer",
    "Human_Ovarian_Cancer_yeh": "Ovarian Cancer",
}


def process_tissue_folder(tissue_folder):
    folder_name = os.path.basename(os.path.normpath(tissue_folder))
    tissue_name = TISSUE_NAME_MAP.get(folder_name, folder_name)

    pred_file = find_one_file(tissue_folder, "X_pred_masked")
    true_file = find_one_file(tissue_folder, "X_true_masked")
    var_file  = find_one_file(tissue_folder, "X_pred_variance_masked")

    print(f"[INFO] Processing tissue: {tissue_name}")
    print(f"       pred: {pred_file}")
    print(f"       true: {true_file}")
    print(f"       var : {var_file}")

    pred = read_matrix(pred_file)
    true = read_matrix(true_file)
    var  = read_matrix(var_file)

    common_cells = pred.index.intersection(true.index).intersection(var.index)
    common_genes = pred.columns.intersection(true.columns).intersection(var.columns)

    if len(common_cells) == 0:
        raise ValueError(f"No overlapping cell IDs found in tissue folder: {tissue_folder}")
    if len(common_genes) == 0:
        raise ValueError(f"No overlapping gene names found in tissue folder: {tissue_folder}")

    pred = pred.loc[common_cells, common_genes]
    true = true.loc[common_cells, common_genes]
    var  = var.loc[common_cells, common_genes]

    pred_vals = pred.to_numpy(dtype=float)
    true_vals = true.to_numpy(dtype=float)
    var_vals  = var.to_numpy(dtype=float)
    
    confidence_vals = var_vals
    
    
    gene_corr = safe_gene_corr(pred_vals, true_vals)
    
    # remove outliers
    # compute avg confidence per gene
    avg_gene_conf = np.nanmean(confidence_vals, axis=0)

    # # 🔹 compute percentile thresholds
    # low = np.nanpercentile(avg_gene_conf, 5)
    # high = np.nanpercentile(avg_gene_conf, 95)

    # # 🔹 create mask for genes within 15–85 percentile
    # mask = (avg_gene_conf >= low) & (avg_gene_conf <= high)

    # # 🔹 apply mask
    # gene_corr = gene_corr[mask]
    # avg_gene_conf = avg_gene_conf[mask]
    # common_genes = common_genes[mask]
    
    avg_gene_conf = (avg_gene_conf - avg_gene_conf.min())/(avg_gene_conf.max() - avg_gene_conf.min())
    
    out = pd.DataFrame({
        "tissue": tissue_name,
        "gene": common_genes,
        "gene_corr": gene_corr,
        "avg_gene_confidence": avg_gene_conf
    })

    out = out.replace([np.inf, -np.inf], np.nan).dropna()

    if len(out) >= 2:
        r_val, p_val = pearsonr(out["gene_corr"], out["avg_gene_confidence"])
    else:
        r_val, p_val = np.nan, np.nan
    return out, (r_val, p_val)


def make_faceted_hexbin(
    results_df,
    panel_r_map,
    output_png,
    platform_name,
    gridsize=40,
):
  
    # 🔹 Double global font size
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 15,
        "axes.labelsize": 15,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
    })
    
    tissues = sorted(results_df["tissue"].unique())
    if "All tissues" in tissues:
        tissues = [t for t in tissues if t != "All tissues"] + ["All tissues"]
  
    tissues = list(results_df["tissue"].unique())
    n = len(tissues)

    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(21, 10.5),
        squeeze=False
    )

    hb_for_cbar = None

    for i, tissue in enumerate(tissues):
        ax = axes[i // ncols, i % ncols]
        sub = results_df[results_df["tissue"] == tissue].copy()

        sub = sub.replace([np.inf, -np.inf], np.nan).dropna(
            subset=["gene_corr", "avg_gene_confidence"]
        )

        if len(sub) == 0:
            ax.set_title(tissue)
            ax.set_xlabel("Correlation")
            ax.set_ylabel("Monte Carlo Variability")
            ax.text(
                0.5, 0.5, "No valid data",
                transform=ax.transAxes,
                ha="center", va="center"
            )
            continue

        hb = ax.hexbin(
            sub["gene_corr"],
            sub["avg_gene_confidence"],
            gridsize=gridsize,
            mincnt=1
        )
        hb_for_cbar = hb
        

        # Fit axes to this facet's data only
        x = sub["gene_corr"].to_numpy()
        y = sub["avg_gene_confidence"].to_numpy()

        x_min, x_max = np.nanmin(x), np.nanmax(x)
        y_min, y_max = np.nanmin(y), np.nanmax(y)

        # add a small margin so points don't touch borders
        x_pad = max((x_max - x_min) * 0.05, 1e-6)
        y_pad = max((y_max - y_min) * 0.05, 1e-6)

        ax.set_xlim(x_min - x_pad, x_max + x_pad)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        
         # fit and draw regression line
        if len(sub) >= 2 and np.std(x) > 0 and np.std(y) > 0:
            lr = linregress(x, y)
            x_line = np.linspace(x_min, x_max, 200)
            y_line = lr.slope * x_line + lr.intercept
            ax.plot(x_line, y_line, linewidth=2)

        vals = panel_r_map.get(tissue, (np.nan, np.nan))
        r_val, p_val = vals

        if np.isfinite(r_val) and np.isfinite(p_val):
            if p_val < 1e-4:
                p_str = "<0.0001"   # scientific for small p
            else:
                p_str = f"{p_val:.4f}"
            label = f"r = {r_val:.2f}, p = {p_str}"
        else:
            label = "r = NA, p = NA"

        ax.text(
            0.05, 0.95, label,
            transform=ax.transAxes,
            ha="left", va="top",
            fontsize=20,
            bbox=dict(
                boxstyle="round,pad=0.25",
                facecolor="white",
                alpha=0.8,
                edgecolor="gray"
            )
        )

        ax.set_title(tissue)
        ax.set_xlabel("Correlation")
        ax.set_ylabel("Monte Carlo Variability")

    # Hide unused panels
    for j in range(n, nrows * ncols):
        axes[j // ncols, j % ncols].axis("off")

    # Leave room on the right for colorbar
    fig.subplots_adjust(right=0.88, wspace=0.30, hspace=0.30)

    if hb_for_cbar is not None:
        cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])  # [left, bottom, width, height]
        cbar = fig.colorbar(hb_for_cbar, cax=cax)
        cbar.set_label("Gene count")

    fig.suptitle(
        f"Gene performance vs Monte Carlo Variability by tissue ({platform_name})",
        fontsize=18,
    )
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", required=True, help="Folder containing tissue subfolders")
    parser.add_argument("--out_csv", default="gene_corr_variance_by_tissue.csv")
    parser.add_argument("--out_png", default="gene_corr_variance_hexbin_by_tissue.png")
    parser.add_argument(
        "--platform",
        choices=["Xenium", "Visium HD"],
        default="Visium HD",
        help="Platform name shown in the figure title.",
    )
    parser.add_argument("--gridsize", type=int, default=20)
    args = parser.parse_args()

    tissue_folders = [
        os.path.join(args.root_dir, d)
        for d in os.listdir(args.root_dir)
        if os.path.isdir(os.path.join(args.root_dir, d))
    ]
    tissue_folders = sorted(tissue_folders)

    if len(tissue_folders) == 0:
        raise ValueError(f"No subfolders found in {args.root_dir}")

    all_results = []
    panel_r_map = {}

    for tissue_folder in tissue_folders:
        tissue_df, panel_r = process_tissue_folder(tissue_folder)
        all_results.append(tissue_df)
        panel_r_map[tissue_df["tissue"].iloc[0]] = panel_r

    results_df = pd.concat(all_results, ignore_index=True)
    
    # 🔹 Create combined "All tissues" facet
    combined_df = results_df.copy()
    combined_df["tissue"] = "All tissues"
    
    
    combined = combined_df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["gene_corr", "avg_gene_confidence"]
    )

    if len(combined) >= 2:
        r_val, p_val = pearsonr(combined["gene_corr"], combined["avg_gene_confidence"])
    else:
        r_val, p_val = np.nan, np.nan

    panel_r_map["All tissues"] = (r_val, p_val)

    results_df = pd.concat([results_df, combined_df], ignore_index=True)

    results_df.to_csv(args.out_csv, index=False)

    make_faceted_hexbin(
        results_df=results_df,
        panel_r_map=panel_r_map,
        output_png=args.out_png,
        platform_name=args.platform,
        gridsize=args.gridsize
    )

    print(f"[DONE] Saved table to: {args.out_csv}")
    print(f"[DONE] Saved plot  to: {args.out_png}")


if __name__ == "__main__":
    main()
