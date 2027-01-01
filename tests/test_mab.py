import contextlib
import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from anchorfill import WordTokenizer
from anchorfill.cli import main
from anchorfill.mab import Adapter, public_question, tasks, visible
from anchorfill.mab.adapter import decoding, history_caps, render
from anchorfill.mab.projection import BOOK, LONG
from anchorfill.mab.reader import read_batch, read_once
from anchorfill.mab.scoring import external_score, scoring_text, summarize


class Projection(unittest.TestCase):
    def test_events_hide_options(self):
        q = (
            "The previous events\n1. Ada moved a crate.\n2. Jo lowered a ramp.\n"
            "Below is a list of possible subsequent events:\nA. Hidden.\nYour task"
        )
        self.assertEqual(
            public_question(q, "eventqa_full"), "Ada moved a crate.\nJo lowered a ramp."
        )
        with self.assertRaises(ValueError):
            public_question("1. A crate", "eventqa_full")
        spec = {"system": "Read.", "query": "{question}", "memorize": "{context}"}
        _, prompt = render(spec, q, "A ramp", "qwen35")
        self.assertIn("A. Hidden.", prompt)
        self.assertTrue(prompt.endswith("<think>\n\n</think>\n\n"))
        self.assertEqual(prompt.count("<|im_start|>assistant"), 1)

    def test_detective(self):
        q = "Now Answer the Question: Where was Jo?\nA. The yard\nB. The pier"
        self.assertEqual(public_question(q, "detective_qa"), "Where was Jo?")

    def test_summary(self):
        self.assertEqual(
            public_question("Write a summary. For example: hidden\nBegin.", BOOK),
            "Write a summary.\nBegin.",
        )

    def test_legal_cutoff(self):
        row = dict(
            metadata={"source": LONG},
            context=repr(
                [
                    "2024/1/2 10:00",
                    [dict(role="user", content="Past.")],
                    "2024/1/2 11:00",
                    [dict(role="user", content="Future.")],
                ]
            ),
            questions=["2024/1/2 11:00 Now Answer the Question: What happened?"],
        )
        _, _, query, history, _ = next(visible(row))
        self.assertIn("Past.", history)
        self.assertNotIn("Future.", history)
        self.assertEqual(query, "What happened?")

    def test_configs(self):
        spec = tasks()
        self.assertEqual(len(spec), 22)
        self.assertEqual(len(history_caps()), sum(x["count"] for x in spec.values()))
        self.assertEqual(sum(x["count"] for x in spec.values() if x["paper"]), 2071)
        self.assertEqual(spec["factconsolidation_mh_6k"]["output_tokens"], 10)
        self.assertEqual(decoding("qwen35", 10)["stop_token_ids"], [248044])

    def test_one_reader_call(self):
        task = "eventqa_full"
        data = dict(
            metadata=dict(source=task, qa_pair_ids=["fiction"]),
            context="Ada raised the sail.",
            questions=[
                "1. Ada raised the sail.\nBelow is a list of possible subsequent events:\nA. Hidden"
            ],
        )
        spec = dict(system="Read.", memorize="{context}", query="{question}", cap=40)
        with (
            patch("anchorfill.mab.adapter.templates", return_value={task: spec}),
            patch(
                "anchorfill.mab.adapter.load_tokenizer", return_value=WordTokenizer()
            ),
            patch("anchorfill.mab.adapter.dataset", return_value=[("fake", 0, data)]),
        ):
            a = Adapter(Path("."), qwen35="unused")
            item = next(a.prepare(".", limit=1, include_inputs=True))
        calls = []

        def callback(ids, settings):
            calls.append(settings)
            return "example"

        result = read_once(item, callback)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result["text"], "example")
        self.assertNotIn("request", result)

        def generate(prompts, sampling_params, use_tqdm):
            self.assertEqual(len(prompts), 1)
            self.assertFalse(use_tqdm)
            self.assertEqual(sampling_params[0]["max_tokens"], 40)
            return [
                SimpleNamespace(
                    prompt_token_ids=prompts[0]["prompt_token_ids"],
                    outputs=[
                        SimpleNamespace(
                            text="example", token_ids=[25], finish_reason="stop"
                        )
                    ],
                )
            ]

        rows = list(read_batch([item], SimpleNamespace(generate=generate), dict))
        self.assertEqual(rows[0]["generated_tokens"], 1)
        item["request"]["sampling"]["n"] = 2
        with self.assertRaises(ValueError):
            read_once(item, callback)
        self.assertEqual(len(calls), 1)

    def test_no_wrong_tokenizer(self):
        with self.assertRaises(ValueError):
            Adapter(".", reader="qwen35", protocol="public-clipped")


class Scores(unittest.TestCase):
    def test_icl(self):
        task = "icl_nlu_8296shot_balance"
        self.assertEqual(scoring_text(task, " LaBeL : 007\n"), "007")
        self.assertEqual(scoring_text(task, "label: 2. More"), "label: 2. More")
        self.assertEqual(scoring_text("detective_qa", "label: 2"), "label: 2")

    def test_missing_roles_and_zero(self):
        self.assertIsNone(
            external_score(
                BOOK, {"fluency": 0, "precision": {"value": 2, "denominator": 5}}
            )
        )
        self.assertEqual(
            external_score(
                BOOK,
                dict(
                    fluency=0,
                    precision=dict(value=2, denominator=5),
                    recall=dict(value=1, denominator=2),
                ),
            ),
            0,
        )
        self.assertEqual(external_score(LONG, {"answer": 0}), 0)
        self.assertAlmostEqual(
            external_score(
                BOOK,
                dict(
                    fluency=1,
                    precision=dict(value=1, denominator=2),
                    recall=dict(value=1, denominator=3),
                ),
            ),
            0.4,
        )
        with self.assertRaises(ValueError):
            external_score(LONG, {"answer": 0.5})
        with self.assertRaises(ValueError):
            external_score(BOOK, {"recall": float("nan")})

    def test_hierarchy(self):
        layout = {
            "a": dict(count=3, task="one", ability="x"),
            "b": dict(count=1, task="one", ability="x"),
            "c": dict(count=1, task="two", ability="x"),
            "d": dict(count=1, task="three", ability="y"),
        }
        result = summarize({"a": [1, 0, 0], "b": [0], "c": [0], "d": [0]}, layout)
        self.assertEqual(result["overall"]["mean"], 1 / 6)
        self.assertEqual(result["overall"]["macro"], 1 / 24)
        self.assertEqual(result["overall"]["zeros"], 5)
        partial = summarize({"a": [0, None, 0]}, layout)["overall"]
        self.assertEqual(
            (partial["valid"], partial["missing"], partial["observed_mean"]), (2, 4, 0)
        )
        self.assertIsNone(partial["mean"])
        self.assertIsNone(partial["macro"])

    def test_zero_denominator(self):
        roles = dict(
            fluency=1,
            precision=dict(value=0, denominator=0),
            recall=dict(value=2, denominator=3),
        )
        self.assertEqual(external_score(BOOK, roles), 0)
        with self.assertRaises(ValueError):
            external_score(BOOK, dict(roles, recall=dict(value=4, denominator=3)))

    def test_continuous(self):
        specs = {"a": dict(count=2, task="one", ability="x")}
        self.assertEqual(summarize({"a": [1 / 3, 0]}, specs)["overall"]["mean"], 1 / 6)
        with self.assertRaises(ValueError):
            summarize({"a": [0, 1, 2]}, specs)


class CLI(unittest.TestCase):
    def test_bad_json(self):
        with (
            patch("sys.stdin", io.StringIO("{}")),
            contextlib.redirect_stderr(io.StringIO()) as error,
        ):
            with self.assertRaises(SystemExit) as exit_code:
                main(["retrieve", "-"])
        self.assertEqual(exit_code.exception.code, 2)
        self.assertIn("Expected a JSON object", error.getvalue())

    def test_retrieve(self):
        with (
            patch("sys.stdin", io.StringIO('{"history":"blue lamp","query":"lamp"}')),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertEqual(main(["retrieve", "-", "--trace"]), 0)
        self.assertIn('"meter": "words"', output.getvalue())
