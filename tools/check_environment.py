#!/usr/bin/env python3
"""Check the Python version and key runtime packages in environment.yml."""

from __future__ import annotations

import argparse
from importlib import import_module, metadata
import sys


EXPECTED = {
    "anndata": "0.12.19",
    "numpy": "2.4.6",
    "pandas": "2.3.3",
    "scipy": "1.17.1",
    "scikit-learn": "1.9.0",
    "scikit-misc": "0.5.2",
    "scanpy": "1.11.5",
    "torch": "2.13.0+cu126",
    "torch-geometric": "2.8.0.post1",
    "tensorboard": "2.21.0",
    "tqdm": "4.70.0",
    "requests": "2.34.2",
    "pyarrow": "25.0.0",
    "tangram-sc": "1.0.4",
    "h5py": "3.16.0",
    "matplotlib": "3.11.1",
    "igraph": "1.0.0",
    "leidenalg": "0.12.0",
}

IMPORTS = (
    "anndata",
    "numpy",
    "pandas",
    "scipy",
    "scanpy",
    "skmisc.loess",
    "torch_geometric",
    "torch_geometric.nn",
    "torch.utils.tensorboard",
    "tensorboard",
    "tangram",
    "pyarrow",
    "matplotlib",
    "igraph",
    "leidenalg",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="Fail unless PyTorch can see a CUDA device.",
    )
    args = parser.parse_args()

    errors = []
    python_version = ".".join(map(str, sys.version_info[:3]))
    if python_version != "3.11.16":
        errors.append(f"Python: expected 3.11.16, found {python_version}")
    else:
        print(f"Python {python_version}: OK")

    for package, expected_version in EXPECTED.items():
        try:
            actual_version = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual_version = "not installed"
        if actual_version != expected_version:
            errors.append(f"{package}: expected {expected_version}, found {actual_version}")
        else:
            print(f"{package} {actual_version}: OK")

    for module_name in IMPORTS:
        try:
            import_module(module_name)
        except Exception as error:  # report binary/import failures with their cause
            errors.append(f"import {module_name}: {type(error).__name__}: {error}")
        else:
            print(f"import {module_name}: OK")

    try:
        torch = import_module("torch")
        cuda_available = bool(torch.cuda.is_available())
        print(f"PyTorch CUDA runtime: {torch.version.cuda}; device available: {cuda_available}")
        if args.require_cuda and not cuda_available:
            errors.append("CUDA was required but torch.cuda.is_available() is false")
    except Exception as error:
        errors.append(f"CUDA check: {type(error).__name__}: {error}")

    if errors:
        print("\nEnvironment check failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print("\nEnvironment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
