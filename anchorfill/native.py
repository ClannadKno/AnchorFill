"""MemoryAgentBench metric adapters for locally scorable tasks."""

# Adapted from MemoryAgentBench, Copyright (c) 2026 Yuanzhe Hu. See ../LICENSE-MemoryAgentBench.txt.
# Upstream credits https://github.com/princeton-nlp/DensePhrases/blob/main/densephrases/utils/eval_utils.py
import re
import string

from .projection import BOOK, LONG

REC, DET = "recsys_redial_full", "detective_qa"


def normalize_answer(text):
    text = "".join(char for char in text.lower() if char not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def parse_output(text):
    """The first Answer field, falling back to the first line."""
    match = re.search(r"Answer:(.*)(?:\n|$)", text, re.IGNORECASE)
    first = match[1] if match else text.partition("\n")[0]
    return re.sub("^Answer:", "", first.strip(), flags=re.IGNORECASE).strip()


def references(answers):
    if isinstance(answers, str):
        return [answers]
    if answers and isinstance(answers[0], list):
        return [a for group in answers for a in group]
    return answers


def clean_movie(text):
    return re.sub(r"\([^()]*\)", "", text)


def movie_name(path):
    title = path.split("/")[-1].replace("_", " ").replace("-", " ").replace(">", " ")
    return re.sub(r"\s+", " ", clean_movie(title)).strip()


def recall_at_five(text, answer, entities):
    """Keep the benchmark's set iteration order when edit distances tie."""
    from editdistance import eval as distance

    names = {i: movie_name(name) for name, i in entities.items()}
    candidates = list(set(names.values()))
    try:
        _, recommendations = text.split("1.", maxsplit=1)
    except ValueError:
        recommendations = text.replace(",", "\n")
    predictions = []
    for line in recommendations.split("\n")[:5]:
        title = re.sub(r"^(?:\d+[\.\)、]?\s*[\-\—\–]?\s*)?", "", clean_movie(line.strip()))
        target = re.sub(r"\s+", " ", title).strip().lower()
        predictions.append(min(candidates, key=lambda name: distance(target, name.lower())))
    gold = [names[int(i.strip())] for i in answer]
    return sum(movie in predictions for movie in gold) / len(gold)


def score(task, text, answer, entity_map):
    if task in (LONG, BOOK):
        raise ValueError("This task requires an external judge.")
    if task == REC:
        return recall_at_five(text, answer, entity_map)
    parsed = parse_output(text)
    predictions = (parsed,) if task.startswith(("icl_", "eventqa_")) else (text, parsed)
    exact = task == DET or task.startswith("icl_")
    targets = [normalize_answer(a) for a in references(answer)]
    return float(
        max(
            (target == value if exact else target in value)
            for value in map(normalize_answer, predictions)
            for target in targets
        )
    )


def score_pair(task, text, answer, entity_map=None):
    """Report both native and mab-icl-label-v1 scores for the same generation."""
    native = score(task, text, answer, entity_map)
    label = (
        re.fullmatch(r"label\s*:\s*(\d+)", text.strip(), flags=re.IGNORECASE)
        if task.startswith("icl_")
        else None
    )
    return native, score(task, label.group(1), answer, entity_map) if label else native
