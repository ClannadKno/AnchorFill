# Reproduce the retrieval and evaluation protocol

All examples use a POSIX shell and CPython 3.12.13. Run from a clean source checkout. Keep downloaded files, prompts, predictions and decisions outside the checkout. Use a new output path on every command. Only the explicit network setup commands below download resources.

## Environment

```sh
python -m venv ../af-cpu
. ../af-cpu/bin/activate
python -m pip install -c configs/mab.txt ".[mab]"
export PYTHONHASHSEED=42
export TOKENIZERS_PARALLELISM=false
export MAB="$PWD/../MemoryAgentBench"
export DATA="$PWD/../mab-data/data"
export Q3="$PWD/../qwen3"
export Q35="$PWD/../qwen35"
```

Use `configs/legacy.txt` and `".[legacy]"` in a separate environment for the Qwen3-only run. The Qwen3.5 setup uses Tokenizers 0.22.2 for both meters. The earlier Qwen3 run used 0.23.3. CPython hash iteration affects floating-point summation and nearest-movie tie breaking. Start the interpreter with seed 42. On PowerShell use `$env:PYTHONHASHSEED = "42"`. The standard-library core has no runtime dependencies. For a source build, install `configs/build.txt` with `pip install -r` and run `python -m build --no-isolation`.

## External source and data

Use an existing clean checkout or opt in to this fetch. Set Git to preserve LF bytes before checkout.

```sh
git init "$MAB"
git -C "$MAB" -c fetch.parallel=1 fetch --depth=1 --no-tags \
  https://github.com/HUST-AI-HYZ/MemoryAgentBench.git 538026089d1a8a8eff05121d0db89b388f360eba
git -C "$MAB" -c core.autocrlf=false checkout --detach FETCH_HEAD
python -m anchorfill.mab verify --upstream "$MAB"
python integrations/memoryagentbench/check.py --upstream "$MAB"
```

The expected Git tree is `eb7a81cc5d1dfa7cc30d47889a5fe0fe9cbcd3e5`. Verification also checks the two source files used at runtime. Keep the whole checkout external. There is no patch to apply or upstream runner to start.

| File | Expected SHA-256 |
| --- | --- |
| `utils/templates.py` | `148c40d48d19f155ae845482c4417ba59cfa7ae4e194019509e023bd3a8755dd` |
| `utils/eval_other_utils.py` | `d77976be409298970614d477a9d8003850caddb0510e56a7e821a037d98493a2` |
| `entity2id.json` from the dataset | `63353aca481bc9558b502f91cb98f6fa26438796fdd7e0bc06b5a1532126e8b5` |
| Qwen3 `tokenizer.json` | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| Qwen3.5 `tokenizer.json` | `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42` |
| Qwen3.5 `tokenizer_config.json` | `316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8` |

After reviewing the relevant terms, these optional Hugging Face CLI commands fetch the pinned [dataset](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/7ea066982b140a19337e17e60d45d4076e042faf) and tokenizer resources. The CLI is supplied by `huggingface-hub` in the CPU environment. Each split is a single Parquet file. [Projection](../src/anchorfill/mab/projection.py) checks all four SHA-256 digests.

```sh
hf download ai-hyz/MemoryAgentBench --repo-type dataset \
  --revision 7ea066982b140a19337e17e60d45d4076e042faf \
  --include 'data/*.parquet' --include 'entity2id.json' --local-dir ../mab-data
hf download Qwen/Qwen3-4B-Instruct-2507 tokenizer.json \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 --local-dir "$Q3"
hf download Qwen/Qwen3.5-4B tokenizer.json tokenizer_config.json \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir "$Q35"
```

## Offline retrieval

```sh
python -m anchorfill.mab prepare --upstream "$MAB" --data "$DATA" \
  --qwen35 "$Q35" --reader qwen35 --protocol public \
  --configuration eventqa_full --limit 1 --output ../selection.jsonl
```

This writes positions, costs and evidence digests without contacting a reader. Remove `--configuration` and `--limit` to cover all configurations. Select a [method preset](method.md) with `--preset`. The code reads only context, questions, source and question IDs. IDs join records outside the selector. Labels are opened only by the scoring stage. An individual question is keyed by SHA-256 of compact UTF-8 JSON `[configuration, qa_pair_id, SHA256(question)]` with Unicode preserved.

| Protocol | Reader | Required directories | Memory cap |
| --- | --- | --- | --- |
| `public` | `qwen35` | `--qwen35 "$Q35"` | Empty wrapper plus `min(8192, visible_tokens, 8 * query_tokens * nonempty_lines ** 2)` measured with Qwen3.5 |
| `history` | `qwen35` | `--qwen35 "$Q35" --qwen3 "$Q3"` | Frozen historical cap and Qwen3 billing. The reader re-encodes the delivered text with Qwen3.5. |
| `history` | `qwen3` | `--qwen3 "$Q3"` | Frozen historical cap and Qwen3 billing |
| `public-clipped` | `qwen3` | `--qwen3 "$Q3"` | Smaller of the public formula measured with Qwen3 and the historical cap |

The old meter also supports an unclipped `public` run with `qwen3`. Keep it separate from `public-clipped`. The historical caps reflect the wrapped memory consumed by a previous system for each question and may depend on information such as options. They cannot be reconstructed from visible history length alone. The released vector contains only those numerical settings in the verified dataset's split, row and question order. It is indexed before filtering. Only the scalar limit reaches selection. Use `public` for a comparison whose budget also excludes private question fields.

## Tasks and reader boundary

The [task table](../src/anchorfill/mab/tasks.json) gives all 22 native configuration names, counts, groups and maximum generation lengths. Every configuration uses the upstream `Long_context_agent` system, memorize and query templates. The fixed template time is `2026-12-21 19:23:57`. The reader always receives the original question. The projection below applies only to retrieval.

| Ability | Task and configurations | Visible history and public query | Max output | Metric |
| --- | --- | --- | ---: | --- |
| Accurate retrieval | RULER QA1 and QA2 | Full supplied context, stripped question | 50 | Substring match |
| Accurate retrieval | EventQA, 65,536, 131,072 and full | Supplied context, only the numbered prior events above the option block | 40 | Parsed substring match |
| Accurate retrieval | LongMemEval S* | Ordered sessions strictly before the question minute, final question stem | 50 | Imported answer decision |
| Test-time learning | Five many-shot classification configurations | Supplied demonstrations, stripped question, complete demonstration delivery | 20 | Parsed exact match with the label convention below |
| Test-time learning | ReDial | Supplied dialogue and stripped question | 300 | Movie recall at five |
| Long-range understanding | English book summaries | Supplied book, instruction before the examples and final question line | 1,200 | Fluency-weighted F1 |
| Long-range understanding | DetectiveQA | Supplied text, final question stem without choices | 2,000 | Exact match |
| Selective forgetting | Fact consolidation, single and multi-hop, 6k, 32k, 64k and 262k each | Numbered facts, stripped question, ordinal version filtering | 10 | Substring match |

The reader receives a system message followed by the stripped concatenation of wrapped evidence, one newline and the formatted full query. Tokenization adds no automatic special tokens, padding or truncation. The reader input plus output allowance must fit 32,768 tokens. Qwen3.5 uses a text-only non-thinking assistant prefix. Its seven extra special tokens come from the verified tokenizer configuration. The effective backend SHA-256 is `a57b5c62cd5f242a06c632b82cc0b4f8239d08cc80fd9347fc1f629be977c6ca`.

Both readers use BF16, seed 42, one generation, temperature zero, top-p 1, top-k -1, no stop string and normal end-of-sequence handling. Qwen3 uses its generation configuration with end IDs 151645 and 151643. Qwen3.5 uses end ID 248046 and an extra stop ID 248044, minimum probability and minimum tokens zero, frequency and presence penalties zero and repetition penalty one. The fact consolidation limit remains 10. No alternative decoding outcome is inferred.

## Optional local inference

Preparing token IDs remains CPU-only. Treat the output as private because token IDs encode the evidence and the question.

```sh
python -m anchorfill.mab prepare --upstream "$MAB" --data "$DATA" \
  --qwen35 "$Q35" --reader qwen35 --protocol public \
  --include-inputs --output ../requests.jsonl
```

For an authorized local reader, provide an entire model directory at the matching revision above. The optional GPU command below has **not** been run during release verification. Use a separate compatible Linux environment. The Qwen3.5 extra pins vLLM 0.19.1 and Transformers 5.5.4. For Qwen3 use `".[legacy-reader]"` with vLLM 0.8.5 and Transformers 5.20.2. These versions describe the reader boundaries. GPU drivers, runtime compatibility and numerical output require independent validation.

```sh
python -m pip install ".[reader]"
python -m anchorfill.mab.reader --allow-inference --model-dir "$MODEL" \
  --inputs ../requests.jsonl --output ../responses.jsonl --batch-size 64
```

Use a batch size appropriate for the available device and reduce it if memory is tight. Each prepared question supplies exactly one token-ID request. There is no follow-up generation or re-templating. Check the model files against the requested revision independently. The runner checks local tokenizer digests and request metadata. It does not attest model weights. A custom engine may instead use `anchorfill.mab.reader.read_once(record, generate)`. The callback accepts token IDs and sampling settings and returns one string.

## Offline scoring and external decisions

Return to the CPU environment and set `PYTHONHASHSEED=42`. Each response line retains `key`, `configuration`, `protocol`, `reader` and `preset` from preparation and adds `text`. Empty text is a prediction. An absent record or null text is missing. Duplicate keys and mixed conditions are rejected.

```sh
python -m anchorfill.mab score --upstream "$MAB" --data "$DATA" \
  --responses ../responses.jsonl --entities ../mab-data/entity2id.json \
  --output ../local-scores.json
```

The adapter uses the pinned scalar functions. For the five classification tasks, `mab-icl-label-v1` strips the case-insensitive prefix only when the entire trimmed output matches `label\s*:\s*(\d+)`. This compatibility step differs from passing raw text to upstream. Extra prose is never removed by that step. Classification and EventQA use the upstream parsed answer. Other binary tasks take the maximum of raw and parsed matching. ReDial uses the separately verified movie map and native edit-distance matching.

External grading is not automated. Only import authorized, independently validated decisions for the same response and native reference. LongMemEval needs one binary correctness decision using the question type and abstention status. A summary needs binary fluency, a precision numerator and sentence count, and a recall numerator and reference keypoint count. Use one JSON object per question, with `response_sha256` computed from the UTF-8 response text. The following synthetic shapes use placeholders.

```json
{"key":"<item key>","response_sha256":"<digest>","roles":{"answer":1}}
{"key":"<item key>","response_sha256":"<digest>","roles":{"fluency":1,"precision":{"value":1,"denominator":2},"recall":{"value":1,"denominator":3}}}
```

Add `--decisions ../decisions.jsonl` to the scoring command and choose a fresh output file. A zero denominator yields a zero rate. The summary score is fluency times the harmonic mean of precision and recall, with a zero result when their sum is zero. Any missing role keeps the item missing.

The full design contains 3,671 items in 146 source rows. Of these, 3,271 can be scored locally. The remaining 300 LongMemEval and 100 summary items require 600 role decisions. The 2,071-item subset keeps the full EventQA configuration and the 262k fact configurations along with the other tasks. The report distinguishes valid zeros, missing items, the observed-only mean and a complete mean. The full macro averages unrounded item scores within configuration, configurations equally within task, tasks equally within ability and the four abilities equally. Missing cells suppress the complete statistic. The local subset has its own denominator.

Only synthetic scoring, sampled offline retrieval and prompt construction were exercised. No dataset-wide evaluation, inference or external judgment was run.
