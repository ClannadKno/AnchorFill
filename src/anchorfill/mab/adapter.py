"""Resolve pinned external resources, then construct one reader input per question."""

import json
from hashlib import sha256
from importlib.resources import files
from pathlib import Path

from .. import Price, Selector, public_budget
from ..tokenizers import checked, load_tokenizer
from .projection import STAMP, _js, _sha, dataset, visible

COMMIT = "538026089d1a8a8eff05121d0db89b388f360eba"
TREE = "eb7a81cc5d1dfa7cc30d47889a5fe0fe9cbcd3e5"
DATASET = "7ea066982b140a19337e17e60d45d4076e042faf"
TEMPLATES = "148c40d48d19f155ae845482c4417ba59cfa7ae4e194019509e023bd3a8755dd"
METRICS = "d77976be409298970614d477a9d8003850caddb0510e56a7e821a037d98493a2"
SPECS = "59d019724347dfbda6005f4900dbe234621a9f9334140f3c300cbbf2bcfc45e9"
CAPS = "c85c1b2f734e1860dfde1f30208c402c496b47fc864982042f1440d6b3dba91b"
MODELS = {
    "qwen3": (
        "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554",
    ),
    "qwen35": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
}
PROTOCOLS = ("public", "history", "public-clipped")


def tasks():
    return json.loads(files(__package__).joinpath("tasks.json").read_bytes())


def history_caps():
    raw = files(__package__).joinpath("history_caps.json").read_bytes()
    if sha256(raw).hexdigest() != CAPS:
        raise ValueError("History budget vector mismatch.")
    return json.loads(raw)


def resource(root, name, digest):
    root = Path(root).resolve()
    path = root / "utils" / name
    if not path.resolve().is_relative_to(root) or path.is_symlink():
        raise ValueError("Unexpected upstream file link.")
    return checked(path, digest)


def templates(root):
    # The verified script consists of template tables and pure lookup functions.
    raw = resource(root, "templates.py", TEMPLATES)
    namespace = {}
    exec(compile(raw, "templates.py", "exec"), namespace)
    lookup = namespace["get_template"]
    result = {}
    for task, info in tasks().items():
        spec = {
            key: lookup(task, key, "Long_context_agent").replace("{time_stamp}", STAMP)
            for key in ("system", "memorize", "query")
        }
        result[task] = dict(spec, cap=info["output_tokens"])
    if _sha(_js(result)) != SPECS:
        raise ValueError("Reader templates or output limits changed.")
    return result


def verify_upstream(root):
    """Check Git identity, working tree and both consumed source files."""
    import subprocess

    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "-C", str(root), *args], text=True
        ).strip()

    if git("rev-parse", "HEAD") != COMMIT or git("rev-parse", "HEAD^{tree}") != TREE:
        raise ValueError("Wrong upstream revision.")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked upstream files have changed.")
    templates(root)
    resource(root, "eval_other_utils.py", METRICS)
    return COMMIT


def render(spec, question, evidence, model):
    memory = spec["memorize"].format(context=evidence).strip()
    user = (memory + "\n" + spec["query"].format(question=question)).strip()
    system = spec["system"]
    if model == "qwen35":
        system = system.strip()
    prompt = (
        "<|im_start|>system\n" + system + "<|im_end|>\n"
        "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n"
    )
    if model == "qwen35":
        prompt += "<think>\n\n</think>\n\n"
    return memory, prompt


def decoding(model, cap):
    settings = dict(
        n=1,
        seed=42,
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=cap,
        ignore_eos=False,
        skip_special_tokens=True,
        stop=None,
        stop_token_ids=None,
    )
    if model == "qwen35":
        settings.update(
            min_p=0,
            min_tokens=0,
            frequency_penalty=0,
            presence_penalty=0,
            repetition_penalty=1,
            stop_token_ids=[248044],
            include_stop_str_in_output=False,
            spaces_between_special_tokens=True,
        )
    return settings


class Adapter:
    """Keep the reader's tokenizer independent of the memory billing tokenizer."""

    def __init__(
        self,
        upstream,
        *,
        reader="qwen35",
        protocol="public",
        qwen3=None,
        qwen35=None,
        preset="full",
    ):
        if reader not in MODELS or protocol not in PROTOCOLS:
            raise ValueError("Unknown protocol or reader.")
        if protocol == "public-clipped" and reader != "qwen3":
            raise ValueError("The clipped sensitivity setting uses qwen3.")
        self.specs = templates(upstream)
        self.reader, self.protocol, self.preset = reader, protocol, preset
        paths = dict(qwen3=qwen3, qwen35=qwen35)
        meter = "qwen3" if protocol == "history" else reader
        if not paths[reader] or not paths[meter]:
            raise ValueError(
                "Supply local directories for both reader and billing tokenizers."
            )
        self.tokenizer = load_tokenizer(paths[reader], reader)
        self.meter = (
            self.tokenizer if reader == meter else load_tokenizer(paths[meter], meter)
        )

    def select(self, selector, query, wrapper, *, history_limit=None, trace=False):
        """Only a query, wrapper, legal selector and optional integer reach retrieval."""
        if self.protocol == "public":
            cap = None
        else:
            if type(history_limit) is not int:
                raise ValueError("Missing historical cap.")
            cap = history_limit
            if self.protocol == "public-clipped":
                cap = min(
                    cap,
                    public_budget(Price(selector.history, wrapper, self.meter), query),
                )
        return selector.retrieve(
            query,
            wrapper=wrapper,
            tokenizer=self.meter,
            budget=cap,
            preset=self.preset,
            trace=trace,
        )

    def request(self, task, question, result):
        """Render once, after selecting, without truncation or a second chat template."""
        spec = self.specs[task]
        memory, prompt = render(spec, question, result.context, self.reader)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
        if len(ids) + spec["cap"] > 32768:
            raise ValueError("Reader window exceeded. No truncation is permitted.")
        model, revision = MODELS[self.reader]
        return dict(
            model=model,
            revision=revision,
            precision="bfloat16",
            input_ids=ids,
            prompt_sha256=_sha(prompt),
            memory_tokens=len(
                self.tokenizer.encode(memory, add_special_tokens=False).ids
            ),
            sampling=decoding(self.reader, spec["cap"]),
        )

    def prepare(
        self, directory, *, configuration=None, include_inputs=False, limit=None
    ):
        """Yield public retrieval records or opt-in local reader requests."""
        specs = tasks()
        if configuration and configuration not in specs:
            raise ValueError("Unknown configuration.")
        if limit is not None and limit < 1:
            raise ValueError("The item limit must be positive.")
        caps = history_caps() if self.protocol != "public" else None
        ordinal = count = 0
        for split, row, data in dataset(Path(directory)):
            task = data["metadata"]["source"]
            qids = data["metadata"]["qa_pair_ids"]
            if len(qids) != len(data["questions"]):
                raise ValueError("Question count mismatch.")
            if configuration and task != configuration:
                ordinal += len(qids)
                continue
            last = selector = None
            for pos, question, query, history, digest in visible(data):
                key = _sha(_js([task, qids[pos], _sha(question)]))
                if last != digest:
                    selector = Selector(history)
                    last = digest
                result = self.select(
                    selector,
                    query,
                    self.specs[task]["memorize"],
                    history_limit=caps[ordinal] if caps else None,
                    trace=True,
                )
                record = dict(
                    key=key,
                    configuration=task,
                    protocol=self.protocol,
                    reader=self.reader,
                    preset=self.preset,
                    spans=result.spans,
                    evidence=[x.id for x in result.evidence],
                    decision=result.trace["decision"],
                    tokens=result.tokens,
                    budget=result.budget,
                    evidence_sha256=_sha(result.context),
                )
                if include_inputs:
                    record["request"] = self.request(task, question, result)
                yield record
                count += 1
                ordinal += 1
                if limit and count >= limit:
                    return
        if ordinal != sum(v["count"] for v in specs.values()):
            raise ValueError("Incomplete dataset.")
