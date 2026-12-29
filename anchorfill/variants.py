"""Explicit interventions on the same selector and token accounting."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Variant:
    multi: bool = True
    ordered: bool = True
    comparisons: bool = True
    marginal: bool = True
    relation: bool = True
    event: bool = True
    normalize: bool = True
    learned: bool = True
    lock_branch: bool = False
    versions: bool = True
    early: bool = False
    prune: bool = False


MAIN = {
    "full": Variant(prune=True),
    "no_multi_groups": Variant(multi=False),
    "no_order_groups": Variant(ordered=False),
    "no_group_comparisons": Variant(comparisons=False),
    "no_marginal_coverage": Variant(marginal=False),
    "no_relation_completion": Variant(relation=False, prune=True),
    "no_event_continuation": Variant(event=False, prune=True),
}

VARIANTS = {
    **MAIN,
    "initial": Variant(relation=False, event=False, prune=True),
    "base": Variant(normalize=False, relation=False, event=False),
    "no_normalization": Variant(normalize=False),
    "no_learning": Variant(learned=False),
    "no_learning_locked": Variant(learned=False, lock_branch=True),
    "unpruned": Variant(),
    "early_inclusion": Variant(early=True, relation=False),
    "no_version_filter": Variant(versions=False),
    "no_multi_no_relation": Variant(multi=False, relation=False),
    "no_order_no_event": Variant(ordered=False, event=False),
    "no_version_no_multi": Variant(versions=False, multi=False),
}
