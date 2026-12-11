"""Generate SpaComNet training inputs from an extracted 10x Visium sample."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

from preprocess.process_data import read_visium_expression, read_visium_positions
from preprocess.spatial_split import make_spatial_split
from model.create_link_matrix import genarate_adj_matrix


def prepare_visium(sample_dir, output_dir, sample_name, batch_size):
    spatial_dir = sample_dir / "spatial"
    matrix_path = sample_dir / "raw_feature_bc_matrix.h5"
    image_path = spatial_dir / "tissue_hires_image.png"
    scale_path = spatial_dir / "scalefactors_json.json"
    for path in (matrix_path, image_path, scale_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    positions = read_visium_positions(spatial_dir)
    tissue = positions.loc[positions["in_tissue"].eq(1)]
    if len(tissue) < 7:
        raise ValueError("At least seven in-tissue spots are required")
    adata = read_visium_expression(matrix_path, tissue)
    order = tissue.set_index("barcode").index.get_indexer(adata.obs_names)
    aligned = tissue.iloc[order]
    coords = aligned[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(np.float32)
    if not np.isfinite(coords).all():
        raise ValueError("Tissue spot pixel coordinates must be finite")
    scale = json.loads(scale_path.read_text(encoding="utf-8"))["tissue_hires_scalef"]
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("tissue_hires_scalef must be positive and finite")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".visium-", dir=output_dir.parent) as directory:
        scratch = Path(directory)
        # The original 5-NN function breaks distance ties by position file order.
        # Build the graph in that order and then align it to the expression rows.
        positions_path = scratch / "positions.csv"
        tissue.to_csv(positions_path, index=False)
        adjacency = sparse.csr_matrix(genarate_adj_matrix(str(positions_path), "10X"))
        adjacency = adjacency[order][:, order]
        adjacency.sort_indices()
        split = make_spatial_split(adjacency, coords, sample_name)
        print(f"{sample_name}: {adata.n_obs} tissue spots, {adata.n_vars} genes", flush=True)

        from model.image_crop import image_crop, resnet50_features

        patch_dir = scratch / "patches"
        patch_dir.mkdir()
        # The study used integer high-resolution pixel centers for its tiles.
        patches = image_crop(
            str(image_path),
            patch_dir,
            aligned.rename(columns={
                "pxl_row_in_fullres": "imagerow",
                "pxl_col_in_fullres": "imagecol",
            }),
            scale,
            platform="10X",
            integer_center=True,
        )
        image_features = resnet50_features(patches, batch_size=batch_size)
        prepared = scratch / "prepared"
        prepared.mkdir()
        np.savez_compressed(
            prepared / "features.npz",
            expression=adata.X.toarray().astype(np.float32, copy=False),
            image_features=image_features,
            coords=coords,
            gene_names=adata.var_names.to_numpy(dtype=str),
            cell_barcodes=adata.obs_names.to_numpy(dtype=str),
        )
        np.savez_compressed(prepared / "split.npz", **split)
        prepared.rename(output_dir)
    counts = [len(split[f"{part}_edges_pos"]) for part in ("train", "val", "test")]
    print(f"Saved {output_dir} with {counts[0]}/{counts[1]}/{counts[2]} train/validation/test positive edges.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", required=True, type=Path, help="Extracted Visium sample directory")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for the training inputs")
    parser.add_argument("--sample-name", help="Accession-based sample name used to seed the edge split")
    parser.add_argument("--image-batch-size", type=int, default=16, help="ResNet50 inference batch size")
    args = parser.parse_args()
    if args.image_batch_size < 1:
        parser.error("--image-batch-size must be positive")
    if args.output_dir.exists():
        parser.error("--output-dir must be a new directory")
    prepare_visium(
        args.sample_dir,
        args.output_dir,
        args.sample_name or args.sample_dir.name,
        args.image_batch_size,
    )


if __name__ == "__main__":
    main()
