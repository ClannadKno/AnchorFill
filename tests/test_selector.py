"""Small deterministic tests. One character per token keeps budgets inspectable."""

import unittest
from types import SimpleNamespace

from anchorfill import Price, Selector
from anchorfill.event import anchor_plan, commit
from anchorfill.projection import LONG, _visible, public_question
from anchorfill.search import Bundle
from anchorfill.selector import pool
from anchorfill.variants import MAIN, VARIANTS


class Characters:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text))


def tariff(history, wrapper="{context}"):
    return Price(history, wrapper, Characters())


class SelectionTests(unittest.TestCase):
    def test_version_filter(self):
        text = "1. Ava lives in Turin.\n2. Ava lives in Oslo.\n"
        price = tariff(text)
        selector = Selector(text)
        full, restored = selector.choose_many(
            "Where does Ava live?", 150, price, ["full", "no_version_filter"]
        )
        self.assertEqual(selector.index.dead, {0})
        self.assertEqual(price.serialize(full["spans"]), "2. Ava lives in Oslo.")
        self.assertIn("Turin", price.serialize(restored["spans"]))
        self.assertEqual(full, selector.choose("Where does Ava live?", 150, price))

    def test_relation_controls_and_ablation(self):
        history = (
            "1. Mira met Kai.\n"
            + "\n".join(f"{i}. Garden {i} is large." for i in range(2, 47))
            + "\n47. Kai died in Linz.\n"
        )
        price = tariff(history)
        query = "Where was the person Mira met last year?"
        sel = Selector(history)
        results = {r["method"]: r for r in sel.choose_many(query, 40, price, MAIN, controls=True)}
        self.assertEqual(set(results), set(MAIN) | {"matched_neighbor"})
        full = results["full"]
        self.assertEqual(full["decision"], "complete")
        self.assertEqual(full["initial"], results["no_relation_completion"]["spans"])
        self.assertIn("Linz", price.serialize(full["spans"]))
        self.assertNotIn("Linz", price.serialize(full["initial"]))
        self.assertEqual(full["spans"], results["no_event_continuation"]["spans"])
        for item in results.values():
            self.assertEqual(item["paid"], price.actual(item["spans"]))
            self.assertLessEqual(item["paid"], 40)

    def test_isolated_filters(self):
        raw = [
            Bundle(k, ids, ((0, 1),), 2.0, (k, 1))
            for k, ids in [("point", (1,)), ("link", (1,)), ("link", (1, 2)), ("order", (1, 3))]
        ]
        self.assertEqual(pool(None, raw, MAIN["no_multi_groups"]), [raw[0], raw[1], raw[3]])
        self.assertEqual(pool(None, raw, MAIN["no_order_groups"]), raw[:3])
        for name in list(MAIN)[3:]:
            self.assertEqual(pool(None, raw, MAIN[name]), raw)

    def test_every_variant_and_order_independence(self):
        h = "1. Ava is Bob.\n2. Bob is Carl.\n3. Rome is cool.\n4. Rome is warm.\n"
        query = "What language does Ava speak today?"
        selector = Selector(h)
        a = selector.choose_many(query, 100, tariff(h), VARIANTS)
        b = selector.choose_many(query, 100, tariff(h), reversed(VARIANTS))
        self.assertEqual(a, list(reversed(b)))
        by = {r["method"]: r for r in a}
        self.assertEqual(by["full"]["spans"], by["unpruned"]["spans"])
        self.assertEqual(by["full"]["hard_branch"], by["no_learning_locked"]["hard_branch"])
        self.assertEqual(by["full"]["initial"], by["initial"]["spans"])

    def test_time_projection_and_continuation(self):
        starts = list(range(0, 50000, 1000))
        units = [(a, a + 999) for a in starts]
        ranks = [[(1, 0.065)], [(11, 0.065)], [(21, 0.065)]]
        route = (1, 11, 21)
        bill = SimpleNamespace(actual=lambda z: sum(b - a for a, b in z))
        for end, mode in [(21999, "project"), (29999, "continue")]:
            z = [(21000, end)]
            cand, _ = anchor_plan(units, starts, ranks, route, z)
            self.assertEqual(cand[-1], mode)
            args = units, starts, ranks, route, z, bill.actual(z)
            self.assertEqual(commit(*args, 50000, bill)[2], "extend")
            self.assertEqual(commit(*args, bill.actual(z), bill)[2], "cap")
            self.assertEqual(commit(*args, 50000, bill, [cand[0]])[2], "inactive")
        self.assertEqual(anchor_plan(units, starts, ranks, route, [])[1], "anchor_absent")

    def test_budget_and_history_validation(self):
        sel = Selector("abc")
        with self.assertRaises(ValueError):
            sel.choose("abc", 2, tariff("abc", "Prefix {context}"))
        with self.assertRaises(ValueError):
            sel.choose("abc", 15, tariff("wrong history"))
        with self.assertRaises(ValueError):
            sel.choose("abc", 15, tariff("abc"), "unknown")
        with self.assertRaises(ValueError):
            tariff("abc").actual([(2, 4)])
        self.assertEqual(sel.choose("abc", 0, tariff("abc"))["spans"], [])

    def test_whole_demonstrations(self):
        price = tariff("red fruit\nlabel: 1\n\nblue sky\nlabel: 2")
        self.assertEqual(price.delivered([(1, 2)]), [(0, 18)])
        self.assertEqual(price.actual([(1, 2)]), len(price.serialize([(1, 2)])))

    def test_projection(self):
        question = "1. A first event\n2. A second event\nBelow is a list of possible subsequent events:\nA. private"
        self.assertEqual(public_question(question, "eventqa_full"), "A first event\nA second event")
        self.assertEqual(
            public_question("Now Answer the Question: Where?\nA. private", "detective_qa"), "Where?"
        )
        turns = [{"role": "user", "content": "early"}]
        late = [{"role": "user", "content": "later"}]
        row = {
            "metadata": {"source": LONG},
            "context": repr(["2024/1/1 8:00", turns, "2024/1/2 9:00", late]),
            "questions": ["2024/1/2 9:00 Now Answer the Question: What was said?"],
        }
        _, _, query, history, _ = next(_visible(row))
        self.assertIn("early", history)
        self.assertNotIn("later", history)
        self.assertEqual(query, "What was said?")
