# NS2 Visium example

NS2 (GSM7049133) is the smallest of the 12 samples evaluated in the paper by the number of modeled locations. The original Space Ranger HDF5 contains 4,992 barcodes and 33,538 genes. The tissue mask retains 904 spots.

## Preprocess and train

Run these commands from the repository root in a Python 3.10 environment.

```sh
python -m pip install -r requirements-preprocess.txt
python -X utf8 examples/visium_ns2/fetch_priors.py
python -X utf8 -m preprocess.prepare_visium --sample-dir examples/visium_ns2/raw --sample-name GSM7049133_NS2 --output-dir outputs/visium_ns2/prepared
python -X utf8 train.py --benchmark_split outputs/visium_ns2/prepared --result_dir outputs/visium_ns2/train_300 --device cuda:0 --seed 42 --num_epoch 300 --grn_species human --pca_dim 512
```

Use `--device cpu` to train without a GPU. Use a new `--output-dir` to rerun preprocessing. Keras downloads the ImageNet ResNet50 weights on first use. The first script downloads the human [TFTG Curate archive](http://tf.liclab.net/TFTG/download) and the [CellTalkDB ligand–receptor table](https://xomics.com.cn/celltalkdb/download.php), verifies the source files, and prepares them under `Dataset/`. For downloaded copies of those files, use `fetch_priors.py --tftg-archive path/to/Curate.zip --celltalk-table path/to/human_lr_pair.txt`.

The preprocessing entry point selects tissue spots, aligns the count rows with pixel coordinates and 50-pixel H&E tiles by barcode, and extracts unpooled ResNet50 features. It then builds the undirected Euclidean 5-nearest-neighbor graph and writes the distance-stratified edge split to `split.npz`. NS2 has 1,956 training, 244 validation and 244 test positive edges, with 244 random nonedges in each of the two evaluation sets. The accession-based `--sample-name` controls the split seed. Training fits PCA and constructs the gene regulatory graph from the human priors.

## Verification run

A fresh checkout completed preprocessing and 300 training epochs on an NVIDIA GeForce RTX 5060 Ti with seed 42. The model selected by validation AUROC scored 0.9610 AUROC and 0.9356 average precision on the held-out test edges. The expression, coordinates, and edge split matched the archived NS2 inputs. GPU training metrics varied between runs.

## Source data

The four files under [raw/](raw) are unchanged files from the [GSM7049133 supplementary archive](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7049nnn/GSM7049133/suppl/GSM7049133_NS2.tar.gz). The example uses the unfiltered gene-count HDF5, the high-resolution H&E image, the spot position CSV, and the coordinate scale factors. Together they occupy about 11.4 MiB. You can also extract the GEO archive and pass its `NS2/` directory as `--sample-dir`. For another Visium sample, supply the same file layout. The script accepts both `tissue_positions_list.csv` and the newer headered `tissue_positions.csv`.

The original healthy-control skin sample is part of [GEO series GSE225475](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE225475). Cite Ma et al., *Nature Communications* 14, 3455 (2023). [Article](https://doi.org/10.1038/s41467-023-39020-4).
