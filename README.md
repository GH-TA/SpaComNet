# SpaComNet

SpaComNet infers candidate spatial cell–cell links from gene expression, histology-derived features, and curated gene regulatory relationships. This repository contains the model, Visium preprocessing, and a single-sample training entry point. The spatial labels used for training are proximity-graph edges.

## Installation

Use Python 3.10. Install PyTorch and the Python dependencies from the repository root.

```sh
python -m venv .venv
# Activate the environment.
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

See the [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/#v2110) for a CPU-only or CUDA-specific installation of PyTorch 2.11.0. Install that wheel before installing the other requirements.

## Run the NS2 Visium example

The [NS2 example](examples/visium_ns2) starts from the GEO-deposited Space Ranger counts, tissue image, and spot coordinates. Follow its instructions to regenerate the features and edge split and run the 300-epoch training command on 904 spots.

## Run the synthetic example

```sh
python -X utf8 examples/smoke_test.py
```

The example uses the included [48-node synthetic sample](examples/toy_case), trains the model on CPU for one epoch, and checks the saved predictions and AUROC. Each run writes to a new directory under `outputs/smoke/`.

Run a longer check with `python -X utf8 examples/smoke_test.py --epochs 20`. The [reference metrics](examples/toy_case/reference_run.json) give the validation and held-out test results from one CPU run. Use `--generate` to rebuild the synthetic inputs at runtime.

## Train on a prepared sample

Run the command from the repository root. Supply a directory containing both `features.npz` and `split.npz`, and place the gene prior tables at the paths below.

```sh
python -X utf8 train.py --benchmark_split path/to/sample --result_dir outputs/sample --device cuda:0 --seed 42 --num_epoch 300 --grn_species human
```

Use `--device cpu` for CPU training or `--grn_species mouse` for mouse samples. The default PCA size is 512. For a smaller sample, use `--pca_dim` to choose a value no greater than the number of locations or the feature dimension of either modality.

The sample directory and prior files use the following inputs.

| File | Required arrays or columns |
| --- | --- |
| `features.npz` | `expression` (locations × genes, raw nonnegative counts), `image_features` (locations × image features), `coords` (locations × 2), and `gene_names` (one name per expression column). |
| `split.npz` | `train_edges_pos`, `val_edges_pos`, `test_edges_pos`, `val_edges_neg`, and `test_edges_neg` as two-column arrays of zero-based node indices. `adj_train` and `adj_full` are SciPy sparse matrices saved as scalar object arrays. Use the same node order as in `features.npz` and keep the positive splits disjoint. |
| `Dataset/TFTG/Curate/Curate.txt` or `Dataset/TFTG/Curate/mouse_TF_Target_clean.txt` | Tab-separated transcription factor–target table. The column names are `TF` and `gene`. |
| `Dataset/L_R_file/human_lr_pair.txt` or `Dataset/L_R_file/mouse_lr_pair.txt` | Tab-separated ligand–receptor table. The `lr_pair` column has entries in `ligand_receptor` format. |

Prepare the expression, image features, and coordinates in matching row order. For the paper's spatial graph, build an undirected Euclidean 5-nearest-neighbor graph, stratify the positive edges by length for the approximately 80/10/10 train, validation, and test splits, and sample matched validation and test negatives from the full graph's nonedges. The example script shows how to serialize the arrays consumed by the training entry point.

Training writes `config.json`, `epoch_metrics.csv`, `predictions.npz`, and `metrics.json` to the requested output directory. The prediction key is `adj_pred`.

## Data sources

The source datasets are available from their original repositories.

- [Broad Single Cell Portal SCP420](https://singlecell.broadinstitute.org/single_cell/study/SCP420/hdst) for the processed HDST data.
- NCBI GEO accessions [GSE158704](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE158704), [GSE175540](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175540), [GSE225475](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225475), and [GSE252176](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE252176) for the Visium datasets.
- The manuscript describes the gene priors derived from [TFTG](https://doi.org/10.1016/j.csbj.2024.04.036) and [CellTalkDB](https://doi.org/10.1093/bib/bbaa269).
