"""Read expression counts and spot positions from 10x Visium inputs."""

from collections import Counter
from pathlib import Path

import pandas as pd
import scanpy as sc


POSITION_COLUMNS = [
    "barcode",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
]


def read_visium_positions(spatial_dir):
    """Read either of the Space Ranger Visium position file layouts."""
    spatial_dir = Path(spatial_dir)
    path = spatial_dir / "tissue_positions.csv"
    if not path.is_file():
        path = spatial_dir / "tissue_positions_list.csv"
    positions = pd.read_csv(path, dtype={"barcode": str})
    positions.columns = positions.columns.str.strip().str.lower()
    if "barcode" not in positions.columns:
        positions = pd.read_csv(path, header=None, names=POSITION_COLUMNS)
    positions = positions.loc[:, POSITION_COLUMNS]
    positions["in_tissue"] = pd.to_numeric(positions["in_tissue"], errors="raise")
    if positions["barcode"].isna().any() or positions["barcode"].duplicated().any():
        raise ValueError(f"{path} must contain one row per barcode")
    return positions


def read_visium_expression(matrix_path, tissue_positions):
    """Load 10x counts, retain tissue spots, and preserve matrix row order."""
    adata = sc.read_10x_h5(matrix_path)
    barcodes = tissue_positions["barcode"]
    adata = adata[adata.obs_names.isin(barcodes)].copy()
    if adata.n_obs != len(barcodes):
        missing = pd.Index(barcodes).difference(adata.obs_names)
        raise ValueError(f"The expression matrix is missing {len(missing)} tissue barcodes")

    # Keep the original SpaComNet suffixes for duplicated gene symbols.
    if not adata.var_names.is_unique:
        counts = Counter(adata.var_names)
        seen = Counter()
        gene_names = []
        for name in adata.var_names:
            if counts[name] > 1:
                seen[name] += 1
                name = f"{name}_{seen[name]}"
            gene_names.append(name)
        adata.var_names = gene_names
    return adata
