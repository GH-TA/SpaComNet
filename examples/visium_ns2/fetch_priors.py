"""Download the two curated human gene priors for the NS2 example."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


TFTG_URL = "http://tf.liclab.net/TFTG/file/home/download/Curate.zip"
CELLTALK_URL = "https://xomics.com.cn/celltalkdb/download/processed_data/human_lr_pair.txt"
TFTG_SHA256 = "c017b05028e32a3a227737ac12bab0f42c9da64389640cbd119ae6c8acd53237"
CELLTALK_SHA256 = "ec272af509270efae99e5e3b9a0667755f5bb16f5aa6be65c97ec097fb07e84b"
ROOT = Path(__file__).resolve().parents[2]


def read_source(local_path, url):
    if local_path:
        return local_path.read_bytes()
    print(f"Downloading {url}", flush=True)
    request = Request(url, headers={"User-Agent": "SpaComNet-NS2/1.0"})
    try:
        with urlopen(request, timeout=45) as response:
            data = BytesIO()
            while chunk := response.read1(65536):
                data.write(chunk)
            return data.getvalue()
    except OSError as error:
        raise SystemExit(
            f"Could not download {url}: {error}. "
            "See the example README for the options to use local downloads."
        ) from error


def verify(data, expected, name):
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"{name} differs from the reference download. Check the source version.")


def normalize_curate(data):
    # Curate wraps symbols in commas. GRAN expects a bare target symbol.
    rows = []
    for row in data.splitlines(keepends=True):
        tf, targets, remaining = row.split(b"\t", maxsplit=2)
        rows.append(b"\t".join((tf, targets.strip(b","), remaining)))
    return b"".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tftg-archive", type=Path, help="Use a previously downloaded Curate.zip")
    parser.add_argument("--celltalk-table", type=Path, help="Use a previously downloaded human_lr_pair.txt")
    args = parser.parse_args()
    with ZipFile(BytesIO(read_source(args.tftg_archive, TFTG_URL))) as archive:
        table = archive.read("Curate/Curate.txt")
    verify(table, TFTG_SHA256, "TFTG Curate.txt")
    celltalk = read_source(args.celltalk_table, CELLTALK_URL)
    verify(celltalk, CELLTALK_SHA256, "CellTalkDB human_lr_pair.txt")

    tables = {
        ROOT / "Dataset/TFTG/Curate/Curate.txt": normalize_curate(table),
        ROOT / "Dataset/L_R_file/human_lr_pair.txt": celltalk,
    }
    for path, data in tables.items():
        if path.exists() and path.read_bytes() != data:
            parser.error(f"{path} already contains a different version. Run from a clean checkout.")
    for path, data in tables.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(data)
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
