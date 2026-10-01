from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from pathlib import PureWindowsPath

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


TISSUE_LABELS = {
    "GSE72056": "Skin melanoma",
    "GSE227136": "Lung normal",
    "Human_Breast_Cancer": "Breast cancer",
    "Human_Ovary_Cancer_yeh": "Ovarian cancer",
    "GSE205506": "Colon cancer",
    "brain normal": "Brain normal",
    "skin cancer": "Skin cancer",
    "lung normal": "Lung normal",
    "breast cancer": "Breast cancer",
    "ovarian cancer": "Ovarian cancer",
    "colon cancer": "Colon cancer",
    "prostate normal": "Prostate normal",
}

METRIC_LABELS = {
    "correlation": "Correlation",
    "covariance": "Covariance",
    "rmad": "RMAD",
    "rmad_inverse": "Inverse RMAD",
}

SOURCE_LABELS = {
    "HOMO_SAPIENS.tsv": "Refinebio",
    "human_logcounts.csv": "HPCA",
}

LEGACY_SOURCE_LABELS = {
    "HOMO SAPIENS": "Refinebio",
    "Human logcounts": "HPCA",
    "Human Primary Cell Atlas": "HPCA",
}

SOURCE_ORDER = {
    "Refinebio": 0,
    "HPCA": 1,
    "Union": 2,
}
PACKAGE_ROOT = Path(__file__).resolve().parents[3]


def source_slug(prefix: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9]+", "_", Path(prefix).name).strip("_")


def read_edges(path: Path) -> set[tuple[str, str]]:
    edges = set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            edges.add(tuple(sorted((row["gene_a"], row["gene_b"]))))
    return edges


def portable_scrna_path(tissue: str, raw_path: str) -> str:
    basename = PureWindowsPath(str(raw_path)).name or Path(str(raw_path)).name
    relative = Path("data") / "prepared_tangram" / str(tissue).replace(" ", "_") / basename
    return relative.as_posix() if (PACKAGE_ROOT / relative).is_file() else str(raw_path)


def hypergeom_pvalue(overlap: int, universe: int, bulk_edges: int, tissue_edges: int) -> float:
    try:
        from scipy.stats import hypergeom

        return float(hypergeom.sf(overlap - 1, universe, bulk_edges, tissue_edges))
    except Exception:
        return float("nan")


def fdr_bh(pvalues: list[float]) -> list[float]:
    indexed = [(i, p) for i, p in enumerate(pvalues) if np.isfinite(p)]
    adjusted = [float("nan")] * len(pvalues)
    if not indexed:
        return adjusted
    indexed.sort(key=lambda item: item[1])
    m = len(indexed)
    running = 1.0
    for rank_from_end, (i, p) in enumerate(reversed(indexed), start=1):
        rank = m - rank_from_end + 1
        running = min(running, p * m / rank)
        adjusted[i] = min(running, 1.0)
    return adjusted


def add_missing_union_rows(df: pd.DataFrame, network_dir: Path) -> pd.DataFrame:
    if "Union" in set(df["bulk_source"]):
        return df

    union_rows = []
    source_rows = df.copy()
    source_rows["bulk_source"] = source_rows["bulk_source"].replace(LEGACY_SOURCE_LABELS)
    source_rows = source_rows[source_rows["bulk_source"].isin(["Refinebio", "HPCA"])]
    for (tissue, metric), group in source_rows.groupby(["tissue", "metric"], sort=False):
        if set(group["bulk_source"]) != {"Refinebio", "HPCA"}:
            continue

        bulk_sets = []
        tissue_edges = None
        for row in group.itertuples():
            slug = source_slug(row.bulk_prefix)
            prefix = network_dir / f"{tissue}_{metric}_{slug}"
            bulk_path = prefix.with_name(prefix.name + "_bulk_edges_same_genes.csv")
            tissue_path = prefix.with_name(prefix.name + "_tissue_edges.csv")
            if not bulk_path.exists() or not tissue_path.exists():
                bulk_sets = []
                break
            bulk_sets.append(read_edges(bulk_path))
            if tissue_edges is None:
                tissue_edges = read_edges(tissue_path)

        if not bulk_sets or tissue_edges is None:
            continue

        bulk_edges = set().union(*bulk_sets)
        overlap_edges = tissue_edges & bulk_edges
        tissue_bulk_union_edges = tissue_edges | bulk_edges
        first = group.iloc[0].copy()
        universe = int(first["universe_pairs"])
        expected = len(tissue_edges) * len(bulk_edges) / universe if universe else float("nan")
        fold = len(overlap_edges) / expected if expected else float("nan")
        pvalue = hypergeom_pvalue(len(overlap_edges), universe, len(bulk_edges), len(tissue_edges))

        first["bulk_source"] = "Union"
        first["bulk_prefix"] = "+".join(group["bulk_prefix"].astype(str))
        first["bulk_candidate_nonzero_pairs"] = group["bulk_candidate_nonzero_pairs"].sum()
        first["bulk_quantile"] = np.nan
        first["bulk_threshold"] = np.nan
        first["bulk_edges_same_gene_universe"] = len(bulk_edges)
        first["overlap_edges"] = len(overlap_edges)
        first["union_edges"] = len(tissue_bulk_union_edges)
        first["jaccard"] = len(overlap_edges) / len(tissue_bulk_union_edges) if tissue_bulk_union_edges else float("nan")
        first["expected_overlap_random"] = expected
        first["fold_enrichment"] = fold
        first["hypergeom_p"] = pvalue
        first["neg_log10_p"] = -math.log10(pvalue) if pvalue > 0 else float("inf")
        union_rows.append(first)

    if not union_rows:
        return df

    out = pd.concat([df, pd.DataFrame(union_rows)], ignore_index=True)
    if "hypergeom_p" in out.columns:
        out["hypergeom_fdr_bh"] = fdr_bh(out["hypergeom_p"].tolist())
    return out


def clean_numeric(df: pd.DataFrame) -> pd.DataFrame:
    if "scrna_h5ad" in df.columns:
        df["scrna_h5ad"] = [
            portable_scrna_path(tissue, path)
            for tissue, path in zip(df["tissue"], df["scrna_h5ad"])
        ]
    for col in df.columns:
        if col not in {"tissue", "metric", "scrna_h5ad", "bulk_source", "bulk_prefix"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "hypergeom_fdr_bh" not in df.columns:
        df["hypergeom_fdr_bh"] = np.nan
    if "bulk_source" not in df.columns:
        if "bulk_prefix" in df.columns:
            df["bulk_source"] = df["bulk_prefix"].map(SOURCE_LABELS).fillna(df["bulk_prefix"])
        else:
            df["bulk_source"] = "Bulk"
    df["bulk_source"] = df["bulk_source"].replace(LEGACY_SOURCE_LABELS)
    df["tissue_label"] = df["tissue"].map(TISSUE_LABELS).fillna(df["tissue"])
    df["metric_label"] = df["metric"].map(METRIC_LABELS).fillna(df["metric"])
    df["log2_fold_enrichment"] = np.log2(df["fold_enrichment"].replace(0, np.nan))
    df["neg_log10_fdr"] = -np.log10(df["hypergeom_fdr_bh"].replace(0, np.nextafter(0, 1)))
    df["overlap_fraction_tissue"] = df["overlap_edges"] / df["tissue_edges"].replace(0, np.nan)
    df["overlap_fraction_bulk"] = df["overlap_edges"] / df["bulk_edges_same_gene_universe"].replace(0, np.nan)
    return df


def significance_label(fdr: float) -> str:
    if not np.isfinite(fdr):
        return ""
    if fdr < 0.001:
        return "***"
    if fdr < 0.01:
        return "**"
    if fdr < 0.05:
        return "*"
    return ""


def plot_bubble(df: pd.DataFrame, out: Path) -> None:
    tissues = list(dict.fromkeys(df["tissue_label"].tolist()))
    metrics = [m for m in ["Correlation", "Covariance", "RMAD", "Inverse RMAD"] if m in set(df["metric_label"])]
    sources = sorted(dict.fromkeys(df["bulk_source"].tolist()), key=lambda s: (SOURCE_ORDER.get(s, 99), s))
    x_map = {t: i for i, t in enumerate(tissues)}
    y_map = {m: i for i, m in enumerate(metrics)}

    values = df["log2_fold_enrichment"].replace([np.inf, -np.inf], np.nan)
    vmax = np.nanmax(np.abs(values.to_numpy())) if np.isfinite(values).any() else 1.0
    vmax = max(vmax, 1.0)

    # Size bubbles by the percentage of tissue-specific edges recovered in the bulk network.
    # This is easier to compare across tissues than raw overlap counts.
    size_metric = df["overlap_fraction_tissue"].fillna(0).clip(lower=0)
    sizes = 40 + 760 * np.sqrt(size_metric / max(size_metric.max(), 1e-12))

    fig, axes = plt.subplots(len(sources), 1, figsize=(12.0, 6.0), sharex=True, sharey=True, squeeze=False)
    sc = None
    for row_i, (ax, source) in enumerate(zip(axes[:, 0], sources)):
        sub = df[df["bulk_source"] == source].copy()
        sub_sizes = sizes.loc[sub.index]
        sc = ax.scatter(
            [x_map[t] for t in sub["tissue_label"]],
            [y_map[m] for m in sub["metric_label"]],
            s=sub_sizes,
            c=sub["log2_fold_enrichment"],
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            edgecolor="#333333",
            linewidth=0.6,
            alpha=0.9,
        )

        for _, row in sub.iterrows():
            x = x_map[row["tissue_label"]]
            y = y_map[row["metric_label"]]
            frac = row.get("overlap_fraction_tissue", np.nan)
            label = f"{frac * 100:.1f}%" if np.isfinite(frac) else "0%"
            sig = significance_label(row.get("hypergeom_fdr_bh", np.nan))
            label = f"{sig} {label}".strip()
            ax.text(
                x,
                y - 0.46,
                label,
                ha="center",
                va="top",
                fontsize=8.5,
                color="#222222",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.2},
            )

        ax.set_xticks(range(len(tissues)))
        if row_i == len(sources) - 1:
            ax.set_xticklabels(tissues, rotation=30, ha="right", fontsize=9.5)
        else:
            ax.tick_params(axis="x", labelbottom=False)
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels(metrics, fontsize=11)
        if len(sources) > 1:
            ax.set_title(source, fontsize=16, pad=12)
        ax.set_ylim(-0.78, len(metrics) - 0.10)
        ax.set_xlim(-0.30, len(tissues) - 0.70)
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)

    fig.text(0.035, 0.59, "Network metric", rotation=90, ha="center", va="center", fontsize=13)
    fig.text(0.50, 0.235, "Tissue-specific dataset", ha="center", va="center", fontsize=11)
    fig.suptitle("Refinebio bulk RNA-seq + HPCA microarray union", fontsize=16, y=0.97)

    cbar = fig.colorbar(sc, ax=axes.ravel().tolist(), pad=0.018, fraction=0.035)
    cbar.set_label("log2 enrichment", fontsize=13)

    example_fracs = [0.01, 0.10, 0.50]
    handles = []
    max_frac = max(df["overlap_fraction_tissue"].fillna(0).max(), 1e-12)
    for frac in example_fracs:
        size = 40 + 760 * math.sqrt(frac / max_frac)
        handles.append(ax.scatter([], [], s=size, color="#d9d9d9", edgecolor="#333333", linewidth=0.6))
    fig.legend(
        handles,
        [f"{f * 100:.0f}%" for f in example_fracs],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.105),
        ncol=3,
        frameon=False,
        handletextpad=1.8,
        columnspacing=4.6,
        prop={"size": 10},
    )
    fig.text(
        0.5,
        0.025,
        "Significance: * FDR < 0.05, ** FDR < 0.01, *** FDR < 0.001",
        ha="center",
        va="center",
        fontsize=9,
        color="#333333",
    )

    fig.subplots_adjust(left=0.16, bottom=0.43, right=0.84, top=0.84, hspace=0.28)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def plot_correlation_composition(df: pd.DataFrame, out: Path) -> None:
    sub = df[df["metric"] == "correlation"].copy()
    if sub.empty:
        return
    sub["bulk_only"] = sub["bulk_edges_same_gene_universe"] - sub["overlap_edges"]
    sub["tissue_only"] = sub["tissue_edges"] - sub["overlap_edges"]
    sub["source_order"] = sub["bulk_source"].map(SOURCE_ORDER).fillna(99)
    sub = sub.sort_values(["source_order", "tissue_label"])

    labels = [f"{row.tissue_label}\n{row.bulk_source}" for row in sub.itertuples()]
    x = np.arange(len(sub))
    width = 0.72
    fig_width = max(17.0, 0.75 * len(sub))
    fig, ax = plt.subplots(figsize=(fig_width, 4.7))
    ax.bar(x, sub["bulk_only"], width, label="Bulk only", color="#8da0cb")
    ax.bar(x, sub["overlap_edges"], width, bottom=sub["bulk_only"], label="Overlap", color="#66c2a5")
    ax.bar(x, sub["tissue_only"], width, bottom=sub["bulk_only"] + sub["overlap_edges"], label="Tissue only", color="#fc8d62")

    for i, row in enumerate(sub.itertuples()):
        ax.text(i, row.bulk_only + row.overlap_edges + row.tissue_only, f"{int(row.overlap_edges)} overlap", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Number of selected gene-gene edges")
    ax.set_title("Correlation-network edge overlap by tissue")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", default="tissue_specific_networks/tissue_bulk_network_overlap_summary.csv")
    parser.add_argument("--out-dir", default="tissue_specific_networks/plots")
    args = parser.parse_args()

    summary = Path(args.summary)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(summary)
    raw_df = add_missing_union_rows(raw_df, summary.parent)
    df = clean_numeric(raw_df)

    plot_bubble(df[df["bulk_source"] == "Union"].copy(), out_dir / "bulk_tissue_network_overlap_bubble.png")
    plot_correlation_composition(df, out_dir / "correlation_edge_overlap_composition.png")
    df.to_csv(out_dir / "plot_input_with_derived_metrics.csv", index=False)
    print(f"Wrote plots to {out_dir}")


if __name__ == "__main__":
    main()














