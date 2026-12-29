"""Generate locally from verified selections with a single vLLM engine."""

import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from itertools import islice

from . import projection as p
from .benchmark import READER, histories, render, templates, tokenizer


def prompt_groups(data, model, selection):
    """Rebuild prompts without any labels and share identical inputs within a question."""
    index = defaultdict(dict)
    tasks = set()
    with selection.open(encoding="utf8") as file:
        for line in file:
            row = json.loads(line)
            tasks.add(row["task"])
            key = row["key"]
            variant = (row["budget_rule"], row["method"])
            if variant in index[key]:
                raise ValueError("Duplicate selection")
            index[key][variant] = row
    if not index:
        raise ValueError("Empty selection")
    tok = tokenizer(model)
    for history, questions in histories(data, tasks):
        for question in questions:
            rows = index.pop(question.key, None)
            if not rows:
                continue
            spec = templates()[question.task]
            price = p.Price(history, spec["memorize"], tok)
            groups = {}
            for row in rows.values():
                if row["task"] != question.task or len(history) != row["visible_end"]:
                    raise ValueError("Mismatched task or history")
                if (
                    price.actual(row["spans"]) > row["budget"]
                    or p._sha(price.serialize(row["spans"])) != row["evidence_sha"]
                ):
                    raise ValueError("Invalid selected evidence")
                digest = row["evidence_sha"]
                if digest not in groups:
                    ids, info = render(tok, spec, question.question, price, row["spans"])
                    groups[digest] = ids, info, []
                ids, info, variants = groups[digest]
                if not all(row[k] == v for k, v in info.items()):
                    raise ValueError("Input differs from the selection trace")
                variants.append(
                    {k: row[k] for k in ("key", "task", "method", "budget_rule", "paid", "ids_sha")}
                )
            for ids, info, variants in groups.values():
                yield ids, info["output_cap"], variants
    if index:
        raise ValueError("Some selections have no matching question")


def batches(stream, size):
    """Build the next batch on CPU while the engine processes its current queue."""

    def fetch():
        return list(islice(stream, size))

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(fetch)
        while batch := pending.result():
            pending = pool.submit(fetch)
            yield batch


def generate(stream, llm, sampling_params, batch_size):
    for batch in batches(stream, batch_size):
        prompts = [{"prompt_token_ids": ids} for ids, _, _ in batch]
        params = [sampling_params(max_tokens=cap, **READER["decode"]) for _, cap, _ in batch]
        results = llm.generate(prompts, sampling_params=params, use_tqdm=False)
        for (ids, cap, variants), result in zip(batch, results, strict=True):
            if list(result.prompt_token_ids) != ids:
                raise ValueError("Reader changed prompt tokens")
            (answer,) = result.outputs
            if answer.finish_reason not in ("stop", "length") or len(answer.token_ids) > cap:
                raise RuntimeError("Reader returned an incomplete response")
            for variant in variants:
                yield dict(
                    variant,
                    text=answer.text,
                    output_tokens=len(answer.token_ids),
                    finish=answer.finish_reason,
                )


def check_reader(model):
    if find_spec("vllm") is None:
        raise RuntimeError("Install requirements-gpu.txt or use CPU selection only")
    for name in READER["snapshot"]:
        if not (model / name).is_file():
            raise FileNotFoundError(
                f"Missing {model / name}. Run python -m anchorfill prepare --weights first."
            )


def infer(args):
    selection = args.out / "selection.jsonl"
    dest = args.out / "predictions.jsonl"
    if not selection.is_file():
        raise FileNotFoundError(selection)
    if dest.exists():
        raise FileExistsError(dest)
    model = args.model.resolve()
    for name, digest in READER["snapshot"].items():
        p._check(model / name, digest)
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_USE_V1="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    from vllm import LLM, SamplingParams

    config = dict(
        READER["engine"], max_num_seqs=args.max_seqs, gpu_memory_utilization=args.gpu_memory
    )
    llm = LLM(model=str(model), tokenizer=str(model), **config)
    stream = prompt_groups(args.data, model, selection)
    partial = dest.with_suffix(".partial")
    with partial.open("x", encoding="utf8", newline="\n") as file:
        for i, row in enumerate(generate(stream, llm, SamplingParams, args.batch_size), 1):
            print(json.dumps(row, ensure_ascii=False), file=file)
            if i % 128 == 0:
                file.flush()
                print(f"{i} predictions", flush=True)
    partial.rename(dest)
    print(f"Saved {dest}")
