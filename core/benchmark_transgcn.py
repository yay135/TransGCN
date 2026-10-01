import os
import subprocess
import argparse
import sys
import datetime
import hashlib

# Get the current datetime object
now = datetime.datetime.now()

# Format the datetime object into a string without spaces
# %Y: Year with century (e.g., 2025)
# %m: Month as a zero-padded decimal number (e.g., 09)
# %d: Day of the month as a zero-padded decimal number (e.g., 10)
# %H: Hour (24-hour clock) as a zero-padded decimal number (e.g., 16)
# %M: Minute as a zero-padded decimal number (e.g., 02)
# %S: Second as a zero-padded decimal number (e.g., 30)
timestamp_no_space = now.strftime("%Y%m%d%H%M%S")


parser = argparse.ArgumentParser(
    description="Benchmark different methods for spatial gene expression prediction."
)
parser.add_argument(
    "--xenium_h5ad", type=str, required=True, help="Path to the Xenium h5ad file."
)
parser.add_argument(
    "--scrna_h5ad", type=str, required=True, help="Path to the scRNA-seq h5ad file."
)
parser.add_argument(
    "--mode",
    type=str,
    choices=["LSGO", "X2X"],
    default="X2X",
    help="Prediction mode.",
)
parser.add_argument(
    "--mask_frac", type=float, default=0.16, help="Fraction of genes to mask."
)
parser.add_argument(
    "--pre_normalized_sc",
    action="store_true",
    help="Indicate if scRNA-seq data is pre-normalized.",
)
parser.add_argument(
    "--pre_normalized_xe",
    action="store_true",
    help="Indicate if Xenium data is pre-normalized.",
)
parser.add_argument(
    "--output_variance",
    action="store_true",
    help="Output MC-dropout variance for imputed genes.",
)
parser.add_argument(
    "--device",
    type=str,
    default="cuda",
    help="Device to use for computation (e.g., 'cpu', 'cuda:0').",
)
parser.add_argument(
    "--flag",
    type=str,
    default="",
    help="Optional flag to append to the benchmark directory name.",
)
parser.add_argument(
    "--run_dir",
    type=str,
    default=".",
    help="Directory in which to write this benchmark run (default: current directory).",
)
parser.add_argument("--epochs", type=int, default=100, help="num of training epochs.")
parser.add_argument("--seed", type=int, default=42, help="Random seed shared by sample generation, training, and inference.")
parser.add_argument("--batch_size", type=int, default=1, help="Training/validation batch size passed to spatial_set_transformer_mem_efficient.py.")
parser.add_argument("--multi_gpu", action="store_true", help="Train and validate with torch.nn.DataParallel across CUDA GPUs.")
parser.add_argument("--gpu_ids", type=str, default="0,1", help="Comma-separated CUDA ids for --multi_gpu, e.g. 0,1.")
parser.add_argument("--gcn_chunk_size", type=int, default=-1, help="Number of cell-level GCN graphs to batch at once during training. Use -1 to disable chunking.")
parser.add_argument("--gcn_dim", type=int, default=8, help="Hidden dimension for the gene GCN during training.")
parser.add_argument("--max_edges", type=int, default=-1, help="Randomly cap directed gene edges loaded for training. Use -1 for all edges.")
parser.add_argument("--edge_sample_seed", type=int, default=42, help="Random seed used when --max_edges caps the edge graph.")
parser.add_argument("--key_sc", default=None, help="Optional scRNA obs column or comma-separated columns used to group training neighborhoods.")
parser.add_argument("--key_xe", default=None, help="Optional Xenium obs column or comma-separated columns used to group test neighborhoods.")
parser.add_argument(
    "--sample_scale", type=int, default=3, help="Scale for the number of training samples to generate."
)
parser.add_argument(
    "--edge_cov_gene_list",
    type=str,
    nargs="+",
    default=[],
    help="list of gene names text file to generate edges.",
)

parser.add_argument(
    "--n_sample",
    type=int,
    default=-1,
)


parser.add_argument(
    "--sim_spot",
    action="store_true",
)


args = parser.parse_args()

edge_suffix = ""
if args.edge_cov_gene_list:
    edge_hash = hashlib.sha1("|".join(args.edge_cov_gene_list).encode()).hexdigest()[:8]
    edge_suffix = f"_edges_{edge_hash}"

benchmark_dir = (
    os.path.join(
        os.path.abspath(args.run_dir),
        f"benchmark_{timestamp_no_space}"
        + (f"_{args.flag}" if args.flag else "")
        + edge_suffix,
    )
)
os.makedirs(benchmark_dir, exist_ok=True)

xenium_path = os.path.basename(args.xenium_h5ad)
scrna_path = os.path.basename(args.scrna_h5ad)
sample_dir = "train_knn_samples"
edge_index_file = "gene_edge_index.pt"
model_path = "spatial_set_transformer.pt"

try:
    cmd1 = (
        [
            sys.executable,
            "generate_samples_multi_edges.py",
            "--xenium_h5ad",
            args.xenium_h5ad,
            "--scrna_h5ad",
            args.scrna_h5ad,
            "--mode",
            args.mode,
            "--masked_genes_ratio",
            str(args.mask_frac),
            "--output_dir",
            os.path.join(benchmark_dir, sample_dir),
            "--predictor_file",
            os.path.join(
                benchmark_dir, scrna_path.replace(".h5ad", f".predictor.h5ad")
            ),
            "--predicted_file",
            os.path.join(
                benchmark_dir, scrna_path.replace(".h5ad", f".predicted.h5ad")
            ),
            "--edge_index_file",
            os.path.join(benchmark_dir, edge_index_file),
            "--n_sample_scale",
            str(args.sample_scale),
            "--seed",
            str(args.seed),
        ]
        + (["--pre_normalized_sc"] if args.pre_normalized_sc else [])
        + (
            ["--edge_cov_gene_list", *args.edge_cov_gene_list]
            if len(args.edge_cov_gene_list) > 0
            else []
        )
        + (["--key_sc", args.key_sc] if args.key_sc else [])
        + (["--key_xe", args.key_xe] if args.key_xe else [])
        + (["--sim_spot"] if args.sim_spot else [])
    )

    print(" ".join(cmd1))
    subprocess.run(cmd1, check=True)

    train_cmd = [
        sys.executable,
        "spatial_set_transformer_mem_efficient.py",
        "--model_path",
        os.path.join(benchmark_dir, model_path),
        "--predictor_file",
        os.path.join(benchmark_dir, scrna_path.replace(".h5ad", f".predictor.h5ad")),
        "--predicted_file",
        os.path.join(benchmark_dir, scrna_path.replace(".h5ad", f".predicted.h5ad")),
        "--device",
        args.device,
        "--sample_folder",
        os.path.join(benchmark_dir, sample_dir),
        "--edge_file",
        os.path.join(benchmark_dir, edge_index_file),
        "--epochs",
        str(args.epochs),
        "--batch_size",
        str(args.batch_size),
        "--gcn_chunk_size",
        str(args.gcn_chunk_size),
        "--gcn_dim",
        str(args.gcn_dim),
        "--max_edges",
        str(args.max_edges),
        "--edge_sample_seed",
        str(args.edge_sample_seed),
        "--seed",
        str(args.seed),
    ]
    if args.multi_gpu:
        train_cmd.extend(["--multi_gpu", "--gpu_ids", args.gpu_ids])

    print(" ".join(train_cmd))
    subprocess.run(train_cmd, check=True)

    if args.mode in {"LSGO", "X2X"}:
        subprocess.run(
            [
                sys.executable,
                "test.py",
                "--model_path",
                os.path.join(benchmark_dir, model_path),
                "--predictor_file",
                os.path.join(
                    benchmark_dir, scrna_path.replace(".h5ad", f".predictor.h5ad")
                ),
                "--predicted_file",
                os.path.join(
                    benchmark_dir, scrna_path.replace(".h5ad", f".predicted.h5ad")
                ),
                "--xenium_h5ad",
                args.xenium_h5ad,
                "--edge_file",
                os.path.join(benchmark_dir, edge_index_file),
                "--out_dir",
                benchmark_dir,
                "--device",
                args.device,
                "--mode",
                args.mode,
                "--seed",
                str(args.seed),
            ]
            + (["--pre_normalized"] if args.pre_normalized_xe else [])
            + (["--output_variance"] if args.output_variance else [])
            + (["--key_xe", args.key_xe] if args.key_xe else []),
            check=True,
        )

except subprocess.CalledProcessError as e:
    print(f"Error: Subprocess exited with non-zero status {e.returncode}")
    print(f"Command: {e.cmd}")
    print(f"Output: {e.output.decode() if e.output else 'None'}")
    print(f"Stderr: {e.stderr.decode() if e.stderr else 'None'}")
    sys.exit(1)  # Exit the main script with an error code
