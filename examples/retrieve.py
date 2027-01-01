"""Run with an installed copy of AnchorFill."""

from anchorfill import retrieve

history = "[1] The employer of Nola is Sable.\n[2] The employer of Nola is Lumen.\n[3] Lumen is in North Quay."
result = retrieve(
    history,
    "Which district houses the employer where Nola works?",
    budget=20,
    trace=True,
)
print(result.context)
print(result.trace["decision"], result.tokens, result.budget)
