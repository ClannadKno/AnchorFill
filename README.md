# AnchorFill

**What Should Be Recalled Together? Anchor-Guided Evidence Completion for Language Agents**

A reader may see where someone works but miss where that employer is based. AnchorFill selects groups of passages under a memory budget, then checks whether the selected evidence supports one more step. It can add a missing relationship successor or a window near the next event. When the evidence is ambiguous, already present or too expensive, it keeps the initial selection.

The core returns source text, stable character offsets, a wrapped memory cost and an optional trace. It runs on a CPU with the Python standard library. Retrieval makes no model calls. A separate adapter can prepare one reader input per MemoryAgentBench question.

## Quickstart

Use CPython 3.12. The commands below run from a source checkout in a fresh environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install .
anchorfill demo
anchorfill retrieve examples/update.json --trace
python examples/retrieve.py
python -m unittest discover -s tests
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. For an offline installation from the release assets, use `python -m pip install --no-index --no-deps anchorfill-0.1.0-py3-none-any.whl`. The synthetic demo requires no data, model files, account or network.

```python
from anchorfill import retrieve

history = (
    "[1] The employer of Nola is Sable.\n"
    "[2] The employer of Nola is Lumen.\n"
    "[3] Lumen is in North Quay."
)
result = retrieve(
    history, "Which district houses the employer where Nola works?",
    budget=20, trace=True,
)
print(result.context)
print(result.trace["decision"], result.tokens, result.budget)
```

```text
[2] The employer of Nola is Lumen.
[3] Lumen is in North Quay.
complete 13 20
```

The newer employer record costs 7 words. Recovery adds the location for a total of 13. In the harbor example the initial log ends before the rescue boat is lowered. The selector extends the right edge, moving from 4,365 to 5,982 of 6,000 words. Only the display collapses repeated log lines.

**The demo counts whitespace-delimited words.** For exact billing, load a pinned local tokenizer with `anchorfill.tokenizers.load_tokenizer` or use the benchmark adapter. The CLI accepts a UTF-8 JSON object with `history`, `query` and optional `budget` from a file or `-`. Supply only history available before the question. To repeat queries on one prefix, use `Selector(history).retrieve(query, ...)`.

## Reading the output

- `spans` records the selected intervals before delivery. `evidence` contains delivered passages in source order. The ID `35:69` refers to `history[35:69]`. IDs are local to that history.
- `context` is the exact serialized evidence. `tokens` counts that evidence inside the memory wrapper. The complete reader prompt has a separate cost.
- `trace` includes the initial intervals and cost, selected group IDs, soft target, decision, event mode and proposed interval on a successful addition. Pass `preset="initial"` to stop after the same learned selector. Other presets remove event logic, relation logic or just one completion step.

## Paper guide

| Paper topic | Code | What to inspect |
| --- | --- | --- |
| Section 3.2, initial selection | [Index](src/anchorfill/index.py), [selection](src/anchorfill/selection.py), [weights](src/anchorfill/weights.json) | Lexical postings, group utility and marginal coverage |
| Section 3.3, event spacing | [Events](src/anchorfill/events.py) | Anchor agreement, projection and continuation |
| Section 3.4, relation paths and recovery | [Relations](src/anchorfill/relations.py), [core](src/anchorfill/core.py) | Effective facts, reserved paths and the one-addition rule |
| Budget and context | [Billing](src/anchorfill/budget.py), [adapter](src/anchorfill/mab/adapter.py) | Memory wrapper, public and historical caps, reader formatting |
| Evaluation | [Projection](src/anchorfill/mab/projection.py), [scoring](src/anchorfill/mab/scoring.py) | Legal input, native metrics and macro denominators |

## MemoryAgentBench

Use the [pinned external source](https://github.com/HUST-AI-HYZ/MemoryAgentBench/tree/538026089d1a8a8eff05121d0db89b388f360eba) and the [separately distributed dataset](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/tree/7ea066982b140a19337e17e60d45d4076e042faf). No fetch runs on import. The [reproduction guide](docs/reproduction.md) gives the exact setup, reader settings, output caps, evaluation commands and decision schema.

```sh
python -m pip install -c configs/mab.txt ".[mab]"
python -m anchorfill.mab verify --upstream "$MAB"
python integrations/memoryagentbench/check.py --upstream "$MAB"
python -m anchorfill.mab prepare --upstream "$MAB" --data "$DATA" \
  --reader qwen35 --qwen35 "$Q35" --protocol public --limit 1 --output selection.jsonl
```

The public budget adds the empty wrapper cost to the smallest of the visible token count, 8,192 and eight times the public query length times the squared nonempty line count. The historical protocol uses a frozen per-question cap and the Qwen3 tokenizer. It is a separate comparison condition. See [method details](docs/method.md).

## Verification and limits

The CPU release checks used CPython 3.12.13 on Windows. We compared 58 predetermined items across 22 configurations in four reader and budget settings. Source selections, delivered evidence, completion decisions, costs and reader input token digests matched in all 232 comparisons. In 16 comparisons a diagnostic confidence value differed from the archive by one floating-point step. It agreed with the original functions on the same machine and did not change a branch. A separate 108 comparisons covered six presets on seven synthetic and eleven sampled inputs.

These checks cover sampled retrieval and prompt construction. The release checks did not run model inference, a full benchmark or external judging. No benchmark score is reported. The method uses English lexical rules and needs enough visible history to estimate event spacing. See [third-party notices](THIRD_PARTY_NOTICES.md) before using external assets.
