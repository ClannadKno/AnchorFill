"""Explicit downloads of pinned data and model files. Never download executable code."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfileobj

from .benchmark import DATASET, ENTITY_SHA, MODEL, READER
from .projection import SPLITS, _check


def prepare(data, model, weights):
    requests = []
    for split, digest in SPLITS.items():
        name = split + "-00000-of-00001.parquet"
        requests.append((data / name, "data/" + name, digest, True))
    requests.append((data / "entity2id.json", "entity2id.json", ENTITY_SHA, True))
    for name, digest in READER["snapshot"].items():
        if weights or name == "tokenizer.json":
            requests.append((model / name, name, digest, False))

    def download(request):
        path, name, digest, dataset = request
        if not path.exists():
            from huggingface_hub import hf_hub_download

            path.parent.mkdir(exist_ok=True, parents=True)
            if dataset:
                # The public snapshot has a data/ subfolder. Keep a flat local data directory.
                source = hf_hub_download(
                    DATASET, name, repo_type="dataset", revision=READER["data"]
                )
                _check(Path(source), digest)
                with path.open("xb") as f, open(source, "rb") as inp:
                    copyfileobj(inp, f)
            else:
                hf_hub_download(MODEL, name, revision=READER["model"], local_dir=model)
        _check(path, digest)
        print(f"Verified {path}", flush=True)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(download, requests))
