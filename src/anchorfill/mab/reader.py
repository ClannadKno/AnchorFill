"""One optional reader request per item, using already rendered token IDs."""

from ..core import PRESETS
from .adapter import MODELS, PROTOCOLS, decoding, tasks


def validate(record):
    request = record["request"]
    model, revision = MODELS[record["reader"]]
    limit = tasks()[record["configuration"]]["output_tokens"]
    if (request["model"], request["revision"]) != (model, revision) or request[
        "sampling"
    ] != decoding(record["reader"], limit):
        raise ValueError("Reader settings differ from the selected configuration.")
    if request["precision"] != "bfloat16" or len(request["input_ids"]) + limit > 32768:
        raise ValueError("Unexpected precision or reader window exceeded.")
    return request


def response(record, text):
    if not isinstance(text, str):
        raise ValueError("A reader must return one string.")
    return {k: v for k, v in record.items() if k != "request"} | {"text": text}


def read_once(record, generate):
    """Call generate(input_ids, sampling) exactly once. It must return decoded text."""
    request = validate(record)
    return response(record, generate(request["input_ids"], dict(request["sampling"])))


def read_batch(records, engine, sampling_params):
    """Submit each request once, without re-rendering the chat."""
    jobs = [validate(record) for record in records]
    prompts = [dict(prompt_token_ids=job["input_ids"]) for job in jobs]
    settings = [sampling_params(**job["sampling"]) for job in jobs]
    outputs = engine.generate(prompts, sampling_params=settings, use_tqdm=False)
    for record, job, out in zip(records, jobs, outputs, strict=True):
        if list(out.prompt_token_ids) != job["input_ids"] or len(out.outputs) != 1:
            raise ValueError("The reader changed the input or output count.")
        sample = out.outputs[0]
        if (
            sample.finish_reason not in ("stop", "length")
            or len(sample.token_ids) > job["sampling"]["max_tokens"]
        ):
            raise ValueError("Unexpected reader termination.")
        yield response(record, sample.text) | {
            "finish": sample.finish_reason,
            "generated_tokens": len(sample.token_ids),
        }


def main():
    import argparse
    import json
    import os
    from importlib.metadata import version
    from pathlib import Path

    from ..tokenizers import load_tokenizer

    parser = argparse.ArgumentParser(
        description="Explicitly run a local vLLM reader on prepared inputs."
    )
    parser.add_argument("--allow-inference", action="store_true", required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1 or not args.model_dir.is_dir() or args.output.exists():
        parser.error(
            "Use a positive batch size, an existing model directory and a new output file."
        )
    condition = None
    keys = set()
    with args.inputs.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            validate(row)
            tag = (row["reader"], row["protocol"], row["preset"])
            if (
                tag[1] not in PROTOCOLS
                or tag[2] not in PRESETS
                or (condition and tag != condition)
                or row["key"] in keys
            ):
                parser.error("Provide one condition with unique question keys.")
            keys.add(row["key"])
            condition = tag
    if not condition:
        parser.error("No reader inputs.")
    reader = condition[0]
    expected = "0.19.1" if reader == "qwen35" else "0.8.5"
    if version("vllm").split("+")[0] != expected:
        parser.error(f"Use vLLM {expected} for this reader.")
    load_tokenizer(args.model_dir, reader)
    os.environ["HF_HUB_OFFLINE"] = "1"
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    def sampling(**kwargs):
        if reader == "qwen35":
            kwargs["output_kind"] = RequestOutputKind.FINAL_ONLY
        return SamplingParams(**kwargs)

    settings = dict(
        model=str(args.model_dir.resolve()),
        tokenizer=str(args.model_dir.resolve()),
        dtype="bfloat16",
        max_model_len=32768,
        seed=42,
        trust_remote_code=False,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        quantization=None,
        max_num_seqs=args.batch_size,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        enable_lora=False,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.90,
    )
    if reader == "qwen35":
        settings.update(
            mamba_ssm_cache_dtype="float32",
            mamba_cache_mode="align",
            attention_backend="FLASH_ATTN",
            generation_config="vllm",
            kv_cache_dtype="auto",
            language_model_only=True,
            load_format="safetensors",
            data_parallel_size=1,
            max_num_batched_tokens=16384,
            gpu_memory_utilization=0.88,
        )
    engine = LLM(**settings)
    with (
        args.inputs.open(encoding="utf-8") as f,
        args.output.open("x", encoding="utf-8") as out,
    ):
        from itertools import islice

        while batch := list(islice(f, args.batch_size)):
            records = [json.loads(line) for line in batch]
            for item in read_batch(records, engine, sampling):
                print(json.dumps(item, ensure_ascii=False), file=out, flush=True)


if __name__ == "__main__":
    main()
