import unittest

from anchorfill import Price, Selector, WordTokenizer, public_budget, retrieve
from anchorfill.demo import examples
from anchorfill.index import Index, atom, declarative, merge, terms, units
from anchorfill.relations import Registry, close


class Selection(unittest.TestCase):
    def test_empty_history(self):
        r = retrieve("", "Who left?", trace=True)
        self.assertEqual((r.spans, r.tokens, r.trace["decision"]), ((), 0, "base"))

    def test_no_match_can_still_select_a_stratum(self):
        r = retrieve("A lamp glowed.", "Nothing similar", budget=100, trace=True)
        self.assertEqual(r.trace["decision"], "base")
        self.assertTrue(r.evidence)

    def test_tie_prefers_earlier_source(self):
        g = Index("A bell rang.\nA bell rang.")
        self.assertEqual([i for i, _ in g.locate(atom("bell"), 2)], [0, 1])
        select = Selector(g.text)
        self.assertEqual(
            select.retrieve("bell", budget=5), select.retrieve("bell", budget=5)
        )

    def test_empty_wrapper_too_large(self):
        with self.assertRaises(ValueError):
            retrieve("log", "item", wrapper="Header {context}", budget=0)

    def test_invalid_query(self):
        with self.assertRaises(ValueError):
            retrieve("log", " ")

    def test_fit_exactly(self):
        self.assertEqual(retrieve("blue lamp", "lamp", budget=4).tokens, 4)
        self.assertFalse(retrieve("blue lamp", "lamp", budget=3).evidence)
        self.assertFalse(retrieve("blue lamp", "lamp", budget=0).evidence)

    def test_overlap_and_adjacency(self):
        self.assertEqual(merge([(6, 9), (1, 4), (3, 6)]), [(1, 9)])
        p = Price("abcdefghij", "{context}", WordTokenizer())
        self.assertEqual(p.delivered([(1, 4), (3, 6), (6, 9)]), [(1, 6), (6, 9)])
        self.assertEqual(
            p.serialize([(1, 4), (6, 9)]), "[source 1:4]\nbcd\n[source 6:9]\nghi"
        )

    def test_whole_demonstrations(self):
        s = "ink\nlabel: 3\n\npen\nlabel: 4"
        p = Price(s, "{context}", WordTokenizer())
        self.assertEqual(p.delivered([(0, 2), (7, 9)]), [(0, 12)])
        self.assertEqual(p.delivered([(15, 18)]), [(14, len(s))])

    def test_billing_and_offsets(self):
        s = "Heading\n[12] Mira owns two bells."
        p = Price(s, "Read {context}", WordTokenizer())
        self.assertEqual(p.actual([(8, len(s))]), 6)
        self.assertEqual(p.fragment(8, len(s)), s[8:])
        with self.assertRaises(ValueError):
            p.actual([(-1, 2)])

    def test_budget_depends_on_lines_and_history(self):
        p = Price("sample " * 10000, "Header {context}", WordTokenizer())
        self.assertEqual(public_budget(p, "a\n\nb"), 65)
        self.assertEqual(public_budget(p, "a b"), 17)
        self.assertEqual(public_budget(p, "a " * 2000), 8193)
        self.assertEqual(
            public_budget(Price("word", "{context}", WordTokenizer()), "test"), 1
        )

    def test_unit_boundary(self):
        self.assertEqual(list(units("a" * 525)), [(0, 525)])
        self.assertEqual(list(units("a" * 526)), [(0, 400), (400, 526)])
        self.assertEqual(next(units("a" * 200 + ". " + "b" * 400)), (0, 201))

    def test_terms(self):
        self.assertEqual(
            terms("The authors wrote 7 stories."), ["author", "write", "7", "story"]
        )


class Relations(unittest.TestCase):
    def setUp(self):
        _, self.s, self.q, self.b = list(examples())[1]

    def test_latest_ordinal(self):
        g = Index(self.s)
        self.assertEqual(g.dead, {0})
        self.assertEqual(g.out["nola"], [1])
        self.assertNotIn("sabl", g.post)
        self.assertEqual(Index("[5] Omar owns Amber.\n[1] Omar owns Pearl.").dead, {1})
        self.assertEqual(
            Index("[5] Omar owns Amber.\n[5] Omar owns Pearl.").dead, set()
        )

    def test_boundaries(self):
        self.assertEqual(
            declarative("[4] The employer of Nola is Lumen.")[:2], ("nola", "lumen")
        )
        self.assertIsNone(declarative("Nola lives in Carron."))
        self.assertIsNone(declarative("[7] Nola lives in Carron?"))
        self.assertEqual(Index(self.s).anchors("Nolanda works"), [])

    def test_unambiguous_prefix_only(self):
        g = Index("[1] Lumen is in Rome.")
        reg = Registry(g)
        self.assertEqual(reg.bind(g, "is the lumen", (), True), "lumen")
        self.assertEqual(reg.bind(g, "is the lumen", (0,), True), "is the lumen")
        self.assertEqual(reg.bind(g, "is the lumen", (), False), "is the lumen")

    def test_agreed_single_successor(self):
        r = retrieve(self.s, self.q, budget=self.b, trace=True)
        self.assertEqual(r.trace["initial"], ((35, 69),))
        self.assertEqual(r.trace["decision"], "complete")
        self.assertEqual(r.trace["addition"], (70, 97))
        self.assertEqual([e.id for e in r.evidence], ["35:69", "70:97"])
        self.assertEqual((r.trace["initial_tokens"], r.tokens), (7, 13))
        self.assertNotIn("Sable", r.context)

    def test_initial_and_completion_switch(self):
        for preset in ("initial", "no-relation-completion"):
            r = retrieve(self.s, self.q, budget=20, preset=preset, trace=True)
            self.assertEqual(r.spans, ((35, 69),))
            self.assertIsNone(r.trace["addition"])

    def test_successor_budget(self):
        self.assertEqual(
            retrieve(self.s, self.q, budget=13, trace=True).trace["decision"],
            "complete",
        )
        self.assertEqual(
            retrieve(self.s, self.q, budget=12, trace=True).trace["decision"], "cap"
        )

    def test_disagreement_coverage_and_missing_first_hop(self):
        g = Index(self.s + "\n[4] Lumen lives in Red Bay.")
        g.reg = Registry(g)
        g.reg.deferred = [
            ((1, k), {"harbor", "district"}, {"district"}, {"employ"}) for k in [2, 3]
        ]
        p = Price(g.text, "{context}", WordTokenizer())
        t = dict(pool=[["link", [1]]], order=[0], hard=100)
        self.assertEqual(close(g, "harbor district", [g.z[1]], t, p)[1], "blocked")
        self.assertEqual(
            close(g, "harbor district", [g.z[1]], dict(t, order=[]), p)[1], "base"
        )
        self.assertEqual(close(g, "harbor district", g.z[1:], t, p)[1], "base")
        g.reg.deferred = g.reg.deferred[:1]
        self.assertEqual(
            close(g, "employer harbor district", [g.z[1]], t, p)[1], "blocked"
        )
        continued = dict(t, pool=[["link", [1]], ["link", [1, 3]]], order=[0, 1])
        self.assertEqual(
            close(g, "harbor district", [g.z[1]], continued, p)[1], "blocked"
        )

    def test_aliases_and_cycles_are_not_parked(self):
        g = Index("[1] Alden is Bell.\n[2] Bell is Alden.")
        reg = Registry(g)
        reg.park(g, [1], (0, 1), {"blue", "green"}, set(), set())
        reg.park(g, [1, 2], (0, 1), {"blue", "green"}, set(), set())
        self.assertEqual(reg.deferred, [])
