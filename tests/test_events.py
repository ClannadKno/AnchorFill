import unittest

from anchorfill import Price, WordTokenizer, retrieve
from anchorfill.demo import examples
from anchorfill.events import anchor_plan, commit


class Events(unittest.TestCase):
    def setUp(self):
        self.starts = list(range(0, 70000, 100))
        self.units = [(v, v + 100) for v in self.starts]
        self.ranks = [[(0, 1)], [(150, 1)], [(300, 1)]]
        self.route = (0, 150, 300)
        self.base = [(30000, 30100)]
        self.price = Price("a" * 70000, "{context}", WordTokenizer())

    def plan(self, base=None, ranks=None, route=None):
        return anchor_plan(
            self.units,
            self.starts,
            self.ranks if ranks is None else ranks,
            self.route if route is None else route,
            self.base if base is None else base,
        )

    def test_no_route(self):
        self.assertEqual(self.plan(route=())[1], "no_sequence")

    def test_missing_anchor(self):
        self.assertEqual(self.plan([])[1], "anchor_absent")

    def test_missing_prior(self):
        self.assertEqual(self.plan(ranks=[[], [], [(300, 1)]])[1], "no_prior")

    def test_insufficient_spacing(self):
        self.assertEqual(
            self.plan(ranks=[[], [(150, 1)], [(300, 1)]])[1], "uncertain_pace"
        )

    def test_projection(self):
        offer, why = self.plan()
        self.assertEqual(why, "offered")
        self.assertEqual((offer[:2], offer[-1]), ((40600, 49400), "project"))

    def test_right_edge(self):
        offer, _ = self.plan([(30000, 38800)])
        self.assertEqual((offer[:2], offer[-1]), ((38800, 47600), "continue"))

    def test_known_or_disagreeing(self):
        self.assertEqual(self.plan(self.base + [(45000, 45100)])[1], "known")
        self.assertEqual(self.plan([(30000, 34400)], route=(1, 4))[1], "disagree")

    def test_inactive_guard_and_cap(self):
        def apply(cap, dead):
            return commit(
                self.units,
                self.starts,
                self.ranks,
                self.route,
                self.base,
                3,
                cap,
                self.price,
                dead,
            )

        self.assertEqual(apply(50, [41000])[2], "inactive")
        self.assertEqual(apply(3, [])[2], "cap")
        self.assertEqual(apply(6, [])[2], "extend")

    def test_watch(self):
        _, s, q, b = next(examples())
        r = retrieve(s, q, budget=b, trace=True)
        self.assertEqual(r.trace["mode"], "continue")
        self.assertEqual(r.trace["initial_tokens"], 4365)
        self.assertEqual(r.tokens, 5982)
        self.assertIn("lowered the rescue boat", r.context)
        self.assertFalse(any("rescue boat" in s[a:b] for a, b in r.trace["initial"]))
        self.assertEqual(len(r.spans), len(r.trace["initial"]) + 1)
        for preset in ("no-events", "no-event-completion"):
            self.assertIsNone(
                retrieve(s, q, budget=b, preset=preset, trace=True).trace["addition"]
            )
