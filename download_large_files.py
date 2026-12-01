"""Download the files that are too big for GitHub from Hugging Face Hub.

Usage:  python download_large_files.py            (everything, about 740 MB)
        python download_large_files.py demo       (only the model the demo needs, 270 MB)
"""
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "evellee/hs-restricted-goods-distilbert"
HERE = Path(__file__).resolve().parent
FILES = {  # file on Hugging Face -> where the notebooks / demo expect it
    "multitask_best.pt": "demo/model/multitask_best.pt",
    "combined.csv": "combined.csv",
    "trained.csv": "data/trained.csv",
    "hs_chapter_ensemble.npz": "hs_chapter_ensemble.npz",
}
wanted = ["multitask_best.pt"] if sys.argv[1:] == ["demo"] else list(FILES)
for name in wanted:
    dest = HERE / FILES[name]
    if dest.exists():
        print(f"already there: {dest.relative_to(HERE)}")
        continue
    print(f"downloading {name} ...")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(hf_hub_download(REPO, name), dest)
    print(f"  saved {dest.relative_to(HERE)}")
