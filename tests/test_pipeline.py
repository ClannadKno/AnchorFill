import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from anchorfill.benchmark import Question, budget, historical, templates
from anchorfill.evaluate import summarize
from anchorfill.experiments import plan, select_group
from anchorfill.native import score_pair
from anchorfill.reader import generate, prompt_groups


class PipelineTests(unittest.TestCase):
    def test_assets(self):
        self.assertEqual(len(templates()), 22)
        self.assertEqual(len(historical()), 146)
        self.assertEqual(sum(map(len, historical().values())), 3671)

    def test_public_budget(self):
        item = SimpleNamespace(request="abc\ndef")
        price = SimpleNamespace(length=len, empty=10)
        self.assertEqual(budget("public", item, price, 1000), 10 + 8 * 7 * 4)
        self.assertEqual(budget("double", item, price, 400), 410)
        self.assertEqual(budget("half", item, price, 1000), 122)

    def test_extended_scope(self):
        self.assertEqual(len(list(plan("eventqa_full", "extended", None, None))), 3)
        extra = next(plan("factconsolidation_mh_6k", "extended", None, None))[1]
        self.assertIn("early_inclusion", extra)
        self.assertIn("no_version_filter", extra)
        self.assertEqual(list(plan("detective_qa", "factorial", None, None)), [])

    def test_prompt_round_trip(self):
        tok = SimpleNamespace(
            encode=lambda s, add_special_tokens: SimpleNamespace(ids=list(map(ord, s)))
        )
        text = "1. Nell lives in Dijon.\n2. Nell lives in Bern."
        q = "Where does Nell live?"
        item = Question("factconsolidation_sh_6k", "test", 0, 0, "k", q, q)
        with patch("anchorfill.experiments.tokenizer", return_value=tok):
            rows = select_group(
                (text, [item], None, [("public", ["full", "no_event_continuation"], False)])
            )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["ids_sha"], rows[1]["ids_sha"])
        with (
            TemporaryDirectory() as d,
            patch("anchorfill.reader.tokenizer", return_value=tok),
            patch("anchorfill.reader.histories", return_value=[(text, [item])]),
        ):
            path = Path(d) / "trace"
            path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf8")
            requests = list(prompt_groups(None, None, path))
            self.assertEqual(len(requests), 1)
            ids, cap, variants = requests[0]
            self.assertEqual(cap, 10)
            self.assertEqual(len(variants), 2)
            prompt = "".join(map(chr, ids))
            self.assertIn("Bern", prompt)
            self.assertNotIn("Dijon", prompt)
            rows[0]["ids_sha"] = "invalid"
            path.write_text(json.dumps(rows[0]), encoding="utf8")
            with self.assertRaises(ValueError):
                list(prompt_groups(None, None, path))

    def test_reader_batching(self):
        class Engine:
            def generate(self, prompts, sampling_params, use_tqdm):
                return [
                    SimpleNamespace(
                        prompt_token_ids=p["prompt_token_ids"],
                        outputs=[
                            SimpleNamespace(
                                text=str(s.max_tokens), token_ids=[1], finish_reason="stop"
                            )
                        ],
                    )
                    for p, s in zip(prompts, sampling_params, strict=True)
                ]

        stream = iter(
            [
                ([1], 10, [{"method": "full"}, {"method": "initial"}]),
                ([2], 20, [{"method": "full"}]),
            ]
        )
        rows = list(generate(stream, Engine(), SimpleNamespace, 2))
        self.assertEqual([r["text"] for r in rows], ["10", "10", "20"])

    def test_native_and_icl(self):
        self.assertEqual(score_pair("icl_sample", "  LABEL: 12  ", ["12"]), (0.0, 1.0))
        self.assertEqual(score_pair("icl_sample", "label: 12 extra", ["12"]), (0.0, 0.0))
        self.assertEqual(score_pair("eventqa_full", "Answer: B", ["B"]), (1.0, 1.0))
        with self.assertRaises(ValueError):
            score_pair("longmemeval_s*", "Answer", ["Answer"])

    def test_missing_scores_and_paired_means(self):
        def row(k, m, val):
            return {
                "key": k,
                "method": m,
                "budget_rule": "public",
                "task": "task",
                "native": val,
                "icl_label_v1": val,
                "paid": 6,
            }

        rows = [
            row("a", "full", 1),
            row("b", "full", None),
            row("a", "initial", 0),
            row("b", "initial", None),
        ]
        table = {r["method"]: r for r in summarize(rows) if r["task"] == "ALL"}
        self.assertEqual(table["full"]["total"], 2)
        self.assertEqual(table["full"]["scored"], 1)
        self.assertEqual(table["full"]["native"], 1.0)
        self.assertEqual(table["initial"]["delta_vs_full"], -1.0)
