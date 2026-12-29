"""MemoryAgentBench inputs and prompt construction. Gold fields are only read by evaluation."""

import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

from . import projection as p

ASSETS = Path(__file__).parent / "assets"
DATASET = "ai-hyz/MemoryAgentBench"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ENTITY_SHA = "63353aca481bc9558b502f91cb98f6fa26438796fdd7e0bc06b5a1532126e8b5"
BUDGET_SHA = "41611c118bf52ebca80ea1e662b8268d56da261e27fcc5ab1e32fbd96b16bf82"
READER = json.loads((ASSETS / "reader.json").read_bytes())


@lru_cache(1)
def tokenizer(model):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(p._check(model / "tokenizer.json", p.TOK_SHA)))
    if tok.padding is not None or tok.truncation is not None:
        raise ValueError("Unexpected tokenizer padding or truncation")
    return tok


@lru_cache(1)
def templates():
    return json.loads(p._check(ASSETS / "templates.json", p.SPEC_SHA).read_bytes())


@lru_cache(1)
def historical():
    return json.loads(p._check(ASSETS / "budgets.json", BUDGET_SHA).read_bytes())


def item_key(task, qid, question):
    return p._sha(p._js([task, qid, p._sha(question)]))


@dataclass(frozen=True)
class Question:
    task: str
    split: str
    row: int
    pos: int
    key: str
    request: str
    question: str


def histories(data, tasks):
    """Group by visible prefix so each worker can reuse the corresponding index."""
    for split, row, d in p._dataset(data):
        task = d["metadata"]["source"]
        if task not in tasks:
            continue
        ids = d["metadata"]["qa_pair_ids"]
        for _, visible in groupby(p._visible(d), key=lambda x: x[-1]):
            items = []
            for pos, q, request, history, _ in visible:
                key = item_key(task, ids[pos], q)
                items.append(Question(task, split, row, pos, key, request, q))
            yield history, items


def budget(kind, item, price, history_tokens=None):
    if kind == "historical" or kind == "clipped":
        hard = historical()[f"{item.split}/{item.row}"][item.pos]
        if kind == "historical":
            return hard
    q = item.request
    lines = sum(bool(line.strip()) for line in q.splitlines())
    room = min(p.PUBLIC_LIMIT, history_tokens, 8 * price.length(q) * lines**2)
    if kind == "half":
        room //= 2
    elif kind == "double":
        room = min(history_tokens, room * 2)
    elif kind == "clipped":
        return min(hard, price.empty + room)
    elif kind != "public":
        raise ValueError(kind)
    return price.empty + room


def render(tok, spec, question, price, spans):
    evidence = price.serialize(spans)
    memory, prompt = p._reader_prompt(spec, question, evidence)
    ids = p._encode(tok, prompt)
    if len(ids) + spec["cap"] > p.WINDOW:
        raise ValueError("Prompt exceeds the reader window. Refusing to truncate evidence.")
    return ids, {
        "input_tokens": len(ids),
        "ids_sha": p._sha(p._js(ids)),
        "prompt_sha": p._sha(prompt),
        "paid": price.length(memory),
        "evidence_sha": p._sha(evidence),
        "output_cap": spec["cap"],
    }
