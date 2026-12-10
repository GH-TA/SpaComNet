"""Train and check SpaComNet on a small synthetic sample on CPU."""

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import mkdtemp

import numpy as np
from scipy.sparse import csr_matrix


TF_TARGET_PATH = Path("Dataset/TFTG/Curate/Curate.txt")
LR_PAIR_PATH = Path("Dataset/L_R_file/human_lr_pair.txt")


def adjacency(edges, node_count):
    source, target = edges.T
    rows = np.concatenate((source, target))
    columns = np.concatenate((target, source))
    weights = np.ones(len(rows), dtype=np.float32)
    return csr_matrix((weights, (rows, columns)), shape=(node_count, node_count))


def generate_inputs(workspace):
    rng = np.random.default_rng(42)
    node_count = 48
    gene_names = np.array([f"synthetic{i}" for i in range(32)])
    angles = np.arange(node_count) * (2 * np.pi / node_count)
    coordinates = np.column_stack((np.cos(angles), np.sin(angles)))
    sample = workspace / "sample"
    sample.mkdir()
    np.savez_compressed(
        sample / "features.npz",
        expression=rng.poisson(3, (node_count, len(gene_names))).astype(np.float32),
        image_features=rng.standard_normal((node_count, 16)).astype(np.float32),
        coords=coordinates.astype(np.float32),
        gene_names=gene_names,
    )

    positive_set = {
        tuple(sorted((i, (i + step) % node_count)))
        for i in range(node_count)
        for step in (1, 2)
    }
    positive = rng.permutation(np.array(sorted(positive_set)))
    negative_candidates = [
        (i, j)
        for i in range(node_count)
        for j in range(i + 1, node_count)
        if (i, j) not in positive_set
    ]
    negative = rng.permutation(np.array(negative_candidates))
    train, validation, test = positive[:-20], positive[-20:-10], positive[-10:]
    np.savez_compressed(
        sample / "split.npz",
        train_edges_pos=train,
        val_edges_pos=validation,
        test_edges_pos=test,
        val_edges_neg=negative[:10],
        test_edges_neg=negative[10:20],
        adj_train=adjacency(train, node_count),
        adj_full=adjacency(positive, node_count),
    )

    priors = {
        TF_TARGET_PATH:
            "TF\tgene\nsynthetic0\tsynthetic1\nsynthetic2\tsynthetic3\n",
        LR_PAIR_PATH:
            "lr_pair\nsynthetic4_synthetic5\nsynthetic6_synthetic7\n",
    }
    for relative, content in priors.items():
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return sample, node_count


def copy_inputs(bundle, workspace):
    sample = workspace / "sample"
    inputs = (
        ("features.npz", sample / "features.npz"),
        ("split.npz", sample / "split.npz"),
        ("tf_targets.tsv", workspace / TF_TARGET_PATH),
        ("lr_pairs.tsv", workspace / LR_PAIR_PATH),
    )
    for filename, target in inputs:
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(bundle / filename, target)

    with np.load(sample / "features.npz") as features:
        node_count = features["coords"].shape[0]
    return sample, node_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=1, help="Number of CPU training epochs")
    parser.add_argument("--generate", action="store_true", help="Generate inputs at runtime")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be a positive integer")

    root = Path(__file__).resolve().parents[1]
    run_directory = root / "outputs" / "smoke"
    run_directory.mkdir(parents=True, exist_ok=True)
    workspace = Path(mkdtemp(prefix="run-", dir=run_directory))
    if args.generate:
        sample, node_count = generate_inputs(workspace)
    else:
        sample, node_count = copy_inputs(root / "examples" / "toy_case", workspace)
    results = workspace / "results"
    command = [
        sys.executable, "-X", "utf8", str(root / "train.py"),
        "--benchmark_split", str(sample),
        "--result_dir", str(results),
        "--device", "cpu",
        "--num_epoch", str(args.epochs),
        "--pca_dim", "8",
        "--seed", "42",
    ]
    environment = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    subprocess.run(command, check=True, cwd=workspace, env=environment)

    with np.load(results / "predictions.npz") as saved:
        predictions = saved["adj_pred"]
    if predictions.shape != (node_count, node_count) or not np.isfinite(predictions).all():
        raise RuntimeError("Unexpected shape or nonfinite values in saved predictions")
    if not np.allclose(predictions, predictions.T, rtol=1e-5, atol=1e-6):
        raise RuntimeError("Saved predictions are not symmetric")
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    if not np.isfinite(metrics["roc_auc"]):
        raise RuntimeError("Saved AUROC is nonfinite")
    print(f"CPU training completed. Results are in {results}")


if __name__ == "__main__":
    main()
