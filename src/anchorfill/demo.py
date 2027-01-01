"""Two invented histories that exercise the real completion rules."""

from .core import retrieve


def examples():
    observations = [
        "Mira opened the brass hatch.",
        "Jules lit the amber lantern.",
        "Rowan raised the blue pennant.",
    ]
    # The spacing rule operates on character distances. Repeated log entries
    # keep a long, regularly sampled history readable in source form.
    watch = "The waves rolled past the empty pier.\n" * 480
    log = "".join(
        line + "\n" + watch for line in [*observations, "Sana lowered the rescue boat."]
    )
    yield "Harbor watch", log, "\n".join(observations), 6000
    records = (
        "[1] The employer of Nola is Sable.\n"
        "[2] The employer of Nola is Lumen.\n"
        "[3] Lumen is in North Quay."
    )
    yield (
        "Updated employer",
        records,
        "Which district houses the employer where Nola works?",
        20,
    )


def excerpt(text):
    """Collapse only repeated, consecutive log lines in the display."""
    from itertools import groupby

    lines = []
    for line, group in groupby(text.splitlines()):
        count = sum(1 for _ in group)
        lines.append(line + (f" (x{count})" if count > 1 else ""))
    return "\n".join(lines)


def demo():
    print("Meter: whitespace words (synthetic examples only).")
    for name, history, query, budget in examples():
        result = retrieve(history, query, budget=budget, trace=True)
        t = result.trace
        print(f"\n{name} | {t['decision']} {t['mode']}".rstrip())
        print(f"Initial evidence ({t['initial_tokens']}/{budget})")
        for a, b in t["initial"]:
            print(f"[{a}:{b}] {excerpt(history[a:b])}")
        print("Completion window", t["addition"])
        print(f"Final evidence ({result.tokens}/{result.budget})")
        for e in result.evidence:
            print(f"[{e.id}] {excerpt(e.text)}")
