"""Run with: python -m unittest discover -s tests -v"""
import asyncio
import json
import collections
import contextlib
import csv
import io
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import tokenize
import types
import unittest
from unittest import mock

from atomic import checks, evidence, label, run
from atomic.config import load_config
from atomic.data import _clean_wiki, _split_of, claim_answer, clean_reddit, iter_samples
from atomic.llm import LLMClient, LLMError, LLMUnprocessable, parse_json
from atomic.nli import MockNLI, NLIService
from atomic.data import Sample
from atomic.evidence import Doc, citations, is_refusal, iter_eval_samples, iter_prompt_samples, parse_prompt
from atomic.gates import Gates, assign_label, coverage, fact_summary, relabel, valid_readings
from atomic.pipeline import Pipeline, Unit, mask_answer
from atomic.responses import list_items, sentence_citations, strip_citations
from atomic import targets
from atomic.segment import locate_spans, split_sentences, window

from scripts.annotation import export_annotation, export_csv, stability_probe, stability_rules
from scripts.common import trust_align_pin
from scripts.dpo import dpo_pairs, dpo_sources
from scripts.evaluation import (bin_to_safetensors, contrast_dev, contrast_report, copy_rate, download_model, eval_overlap, evidence_probe, evidence_vs_align, factshuffle_report, gap_pilot,
                                 gate_cost, gate_sensitivity, gate_vs_filter, main_table, matched_subset, minicheck_judge,
                                 pick_ta_checkpoint, posthoc, refusal_auroc, select_checkpoint, selfrag, selfrag_shim, strict_gate,
                                 sufficient_context, thinkcite, thinkcite_worker, trust_score, verifier_sweep, verifiers, whole_question)
from scripts.inventory import dataset_stats, inspect_prompts
from scripts.train import check_dpo_data, contrast, export_ta_repro, export_training, export_v2, factshuffle, refusal_contrast, ta_lineage

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "figures"))
import architecture  # noqa: E402  (docs/figures is not a package)
import architecture_v4  # noqa: E402
import architecture_v5  # noqa: E402
import architecture_v6  # noqa: E402
import architecture_v7  # noqa: E402
import svg_render  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper"))
import check_paper  # noqa: E402


def _has_pango():
    try:
        svg_render.libs()
        return True
    except (OSError, RuntimeError):
        return False


class SegmentTest(unittest.TestCase):
    def test_abbreviations_and_initials(self):
        text = "Dr. Smith met J. K. Rowling in the U.S. Army base. She was born in 1965! It cost No. 5 Ltd. a lot."
        self.assertEqual(split_sentences(text), [
            "Dr. Smith met J. K. Rowling in the U.S. Army base.",
            "She was born in 1965!",
            "It cost No. 5 Ltd. a lot.",
        ])

    def test_ranks_and_middle_initials_do_not_end_a_sentence(self):
        text = ("Alongside Maj. Gen. McClellan were Thomas A. Morris and Brig. Gen. Isaac Duval. "
                "The soundtrack was composed by A. R. Rahman. It is on Greatest Hits Vol. II. "
                "The treaty ended World War I. It was signed in 1919.")
        self.assertEqual(split_sentences(text), [
            "Alongside Maj. Gen. McClellan were Thomas A. Morris and Brig. Gen. Isaac Duval.",
            "The soundtrack was composed by A. R. Rahman.",
            "It is on Greatest Hits Vol. II.",
            "The treaty ended World War I.",
            "It was signed in 1919.",
        ])

    def test_paragraphs_bullets_and_filler(self):
        text = "First point.\n\n* second point\n- third point. Fourth one.\n...\n"
        self.assertEqual(split_sentences(text),
                         ["First point.", "second point", "third point.", "Fourth one."])

    def test_titles_with_exclamation_marks(self):
        text = "In the second concert tour (Up! Tour), Emerson Drive performed. Park portrays Eun Jae in Hello My Twenties! Season 1."
        self.assertEqual(split_sentences(text, ".?"), [
            "In the second concert tour (Up! Tour), Emerson Drive performed.",
            "Park portrays Eun Jae in Hello My Twenties! Season 1.",
        ])
        self.assertEqual(split_sentences("It rained (a lot. Then it stopped.", ".!?"),
                         ["It rained (a lot.", "Then it stopped."])  # never-closed bracket
        self.assertEqual(split_sentences("Wow! It works. (Really! Yes.) Done.", ".!?"),
                         ["Wow!", "It works.", "(Really! Yes.)", "Done."])

    def test_list_markers_are_not_sentences(self):
        text = "1.) First thing. Then more.\n3.)\n(2) Second thing.\n(4)\n5:\n42."
        self.assertEqual(split_sentences(text), ["First thing.", "Then more.", "Second thing.", "42."])

    def test_spans_point_back_into_the_original_text(self):
        text = "First  point here.\n\n* second\tpoint\n1. Third one. Fourth one!"
        sentences = split_sentences(text)
        self.assertEqual(sentences, ["First point here.", "second point", "Third one.", "Fourth one!"])
        spans = locate_spans(text, sentences)
        self.assertEqual([text[a:b] for a, b in spans],
                         ["First  point here.", "second\tpoint", "Third one.", "Fourth one!"])
        self.assertEqual(locate_spans("abc", ["missing"]), [None])

    def test_window_keeps_head_and_target(self):
        sentences = [f"Sentence number {i} is here." for i in range(50)]
        text = window(sentences, 30, 200)
        self.assertLessEqual(len(text), 200)
        self.assertIn(sentences[0], text)
        self.assertIn(sentences[30], text)
        self.assertIn(sentences[29], text)
        self.assertEqual(window(sentences[:3], 1, 1000), " ".join(sentences[:3]))


class ChecksTest(unittest.TestCase):
    def test_terms_and_numbers(self):
        self.assertTrue(checks.contains_term("It was The Beatles' album.", "the beatles"))
        self.assertFalse(checks.contains_term("He is a catcher.", "cat"))
        self.assertEqual(checks.numbers("In 1,984 there were 3.5 of 12."), {"1984", "3.5", "12"})
        self.assertEqual(checks.term_groups_in("Cohen wrote it.", [["Leonard Cohen", "Cohen"], ["Cale"]]),
                         [("Cohen", ["Leonard Cohen", "Cohen"])])

    def test_numbers_are_compared_by_value_not_spelling(self):
        same = [
            ("the Opium Wars (1st: 1839-42; 2nd: 1856\u201360).", "the 1st from 1839 to 1842, the second from 1856 to 1860"),
            ("like the 1/4 of the sky", "one quarter of the sky"),
            ("CNN 12/19/1998 - House impeaches Clinton", "On December 19, 1998, the House impeached"),
            ("controlled 5 massive counties", "controlled five massive counties"),
            ("50% were named Catherine and 33% Anne", "Fifty percent ... Thirty-three percent"),
            ("1: This is one of those rare situations.", "This is one of those rare situations."),
            ("go after me for libel.^1 However", "no damages"),
            ("costs 3 million dollars", "costs three million dollars"),
            ("In the late 60's homework declined, as in the 70s.", "the late 1960s ... the 1970s"),
            ("He kept notes during the thirties.", "notes throughout the 1930s"),
            ("less than 10k years ago", "less than 10,000 years ago"),
            ("records 1000's of samples per second", "records thousands of samples per second"),
            ("they take .25 of every transaction", "takes 0.25 of every transaction"),
            ("ELI5: H2O absorbs CO2, see WW2 and vitamin B12", "water absorbs carbon dioxide"),
            ("the vector (E/c,p,0,0)", "its last two components are 0"),
            ("7^th November, 1917 - 25^th October old style", "7th November 1917 or 25th October"),
            ("2.) Colder water holds more oxygen.", "Colder water holds more oxygen."),
            ("began on November 10,1982 and", "began on November 10, 1982"),      # typos in the gold
            ("an average annual rainfall of 11, 872 mm", "an average annual rainfall of 11,872 mm"),
        ]
        for sentence, claims_text in same:
            self.assertEqual(checks.missing_numbers(sentence, claims_text), [], sentence)
        dropped = [
            ("a scale, which reads 170 pounds.", "A man is standing on a scale.", ["170"]),
            ("under-slaves [see inscr. CIL VI 5197].", "He owned sixteen under-slaves.", ["5197"]),
            ("It may take 5 days.", "It may take a while.", ["5"]),        # "may" is not a month
            ("The war lasted from 1914-18.", "The war ended in 1917.", ["1914", "1918"]),
            ("it's 4.8/3=1.6 litres.", "the lungs hold 1.6 litres", ["3", "4.8"]),
            ("born in the 1960s", "born in the 1860s", ["1960s"]),          # wrong century
            ("popular in the 60s", "popular in 1960", ["60s"]),              # decade vs year
            ("costs 10k", "costs 1,000", ["10000"]),
            ("There are 3 B12 shots", "There are B12 shots", ["3"]),
            ("He scored 0,5 and 12", "He scored 12", ["0", "5"]),
        ]
        for sentence, claims_text, missing in dropped:
            self.assertEqual(checks.missing_numbers(sentence, claims_text), missing, sentence)
        self.assertEqual(checks.unsupported_numbers("not born until 2030", "born in 1930 ... another 30 years"),
                         ["2030"])
        self.assertEqual(checks.unsupported_numbers("averages 4 pixels", "takes four pixels"), [])
        self.assertEqual(checks.unsupported_numbers("operated as Task Force 37", "operating as TF37"), [])
        self.assertEqual(checks.unsupported_numbers("in the 1960s", "in the late 60's"), [])
        self.assertEqual(checks.unsupported_numbers("in the 1860s", "in the late 60's"), ["1860s"])
        self.assertEqual(checks.unsupported_numbers("a 1940s paper", "helpful.1940s Manchukuo industry"), [])
        self.assertEqual(checks.unsupported_numbers("a price tag of $55,000.", "priced at $55,000, only 180"), [])
        self.assertEqual(checks.unsupported_numbers("rainfall of 11,872 mm", "rainfall of 11, 872 mm"), [])
        self.assertEqual(checks.unsupported_numbers("sent 2,000 trees", "sent 2,00 cherry trees"), ["2000"])
        self.assertEqual(checks.numbers("In 2019-12, on 2019-12-25, pages 100-120, open 24/7, 3,000 people"),
                         {"2019", "12", "25", "100", "120", "24/7", "3000"})

    def test_required_terms_survive_rewording_but_not_changes(self):
        present = [
            ("The episode is the 47th overall episode of Criminal Minds.", "47"),
            ("Eleven players have scored exactly 60 points.", "11"),
            ("The Panama Canal connects the Atlantic Ocean and the Pacific Ocean.",
             "connecting the Atlantic Ocean and the Pacific Ocean"),
            ("Hammer pants were popularized in the 1980s by rapper MC Hammer. "
             "Hammer pants were popularized in the 1990s by rapper MC Hammer.",
             "popularized in the 1980s and 1990s by rapper MC Hammer"),
            ("The members are 2-D, Murdoc Niccals, Russel Hobbs, and Noodle.",
             "2-D, Murdoc Niccals, Russel Hobbs, Noodle"),
            ("Leonard Cohen wrote it.", "Leonard Cohen"),
        ]
        for text, term in present:
            self.assertTrue(checks.term_present(text, term), term)
        absent = [
            ("The winners include Barbra Streisand and Liza Minnelli.", "Barbra Streisand, Liza Minelli"),
            ("Cohen wrote it.", "Leonard Cohen"),                    # a name must stay whole
            ("The episode aired in 1947.", "47"),
            ("The canal connects the Atlantic Ocean and the Caribbean Sea.",
             "connecting the Atlantic Ocean and the Pacific Ocean"),
        ]
        for text, term in absent:
            self.assertFalse(checks.term_present(text, term), term)

    def test_form_flags(self):
        self.assertEqual(checks.form_flags("Paris is the capital of France.", 25), set())
        self.assertEqual(checks.form_flags("He was born and raised in Paris.", 25),
                         {"pronoun", "conjunction"})
        self.assertEqual(checks.form_flags("The film was written by Patricia Knop.", 25),
                         {"definite_subject"})
        self.assertEqual(checks.form_flags("The Beatles released Abbey Road.", 25), set())


class DataTest(unittest.TestCase):
    def test_asqa(self):
        cfg = {"split": "dev", "annotations": "all"}
        samples = list(iter_samples("asqa", os.path.join(FIXTURES, "asqa.json"), cfg))
        self.assertEqual([s.id for s in samples], ["q1#a0", "q1#a1", "q2#a0"])
        self.assertEqual(samples[0].short_answers, [["Leonard Cohen", "Cohen"], ["John Cale"]])
        self.assertEqual(samples[0].meta, {"split": "dev"})
        self.assertEqual(samples[0].qa_pairs[1],
                         {"question": "Who covered Hallelujah in 1991?", "short_answers": ["John Cale"]})
        everything = list(iter_samples("asqa", FIXTURES, {"files": "asqa*"}))
        self.assertEqual(len(everything), 4)

    def test_split_from_directory_or_file_name(self):
        self.assertEqual(_split_of(os.path.join(FIXTURES, "dev", "data-00000-of-00001.arrow"), FIXTURES), "dev")
        self.assertEqual(_split_of(os.path.join(FIXTURES, "train", "data-00000-of-00001.arrow"), FIXTURES), "train")
        self.assertEqual(_split_of(os.path.join(FIXTURES, "asqa_dev.jsonl"), FIXTURES), "dev")
        self.assertIsNone(_split_of(os.path.join(FIXTURES, "asqa.json"), FIXTURES))
        self.assertEqual(_split_of(os.path.join(FIXTURES, "validation_data.jsonl"), FIXTURES), "validation")
        self.assertEqual(_split_of(os.path.join(FIXTURES, "validation", "data-0.arrow"), FIXTURES), "validation")

    def test_reddit_cleanup_and_subreddit_filter(self):
        text = "See [this page](_URL_0_) or _URL_1_ about *Penny Dreadful* and **bold text**. 2 * 3 = 6."
        self.assertEqual(clean_reddit(text),
                         "See this page or  about Penny Dreadful and bold text. 2 * 3 = 6.")
        cfg = {"subreddits": ["explainlikeimfive"]}
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "eli5.jsonl")
            with open(path, "w") as f:
                for q_id, subreddit in (("a", "ExplainLikeImFive"), ("b", "AskHistorians"), ("c", None)):
                    record = {"q_id": q_id, "title": "Why?", "answers": {"text": ["Because."], "score": [1]}}
                    if subreddit:
                        record["subreddit"] = subreddit
                    f.write(json.dumps(record) + "\n")
            kept = [s.id for s in iter_samples("eli5", path, cfg)]
        # other subreddits are dropped; a release without the field cannot be filtered and is kept
        self.assertEqual(kept, ["a#a0", "c#a0"])
        self.assertEqual(load_config()["datasets"]["eli5"]["subreddits"], ["explainlikeimfive"])

    def test_eli5_formats(self):
        samples = list(iter_samples("eli5", os.path.join(FIXTURES, "eli5.jsonl"), {"answers": "top1"}))
        self.assertEqual(len(samples), 3)
        self.assertTrue(samples[0].answer.startswith("Sunlight"))
        self.assertEqual(samples[0].id, "e1#a0")
        self.assertEqual(samples[2].answer, "Rivers carry dissolved salts to the ocean.")
        both = list(iter_samples("eli5", os.path.join(FIXTURES, "eli5.jsonl"), {"answers": "all"}))
        self.assertEqual(len(both), 4)

    def test_trust_score_claims_are_read_as_one_answer(self):
        records = [{"question": "Why do boomerangs come back?", "docs": [],
                    "answers": [["Boomerangs spin as they fly"], ["Their wings are shaped like airfoils."]]},
                   {"question": "Who wrote Hallelujah?", "docs": [], "answers": [["Cohen", "Leonard Cohen"]]}]
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "expertqa_eval_top100_calibrated.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(records, f)
            for dataset in ("eli5", "expertqa"):
                samples = list(iter_samples(dataset, path, load_config()["datasets"][dataset]))
                # an alias list is no answer of ELI5 / ExpertQA
                self.assertEqual([(s.dataset, s.answer) for s in samples], [
                    (dataset, "Boomerangs spin as they fly. Their wings are shaped like airfoils.")])
                # the file name says "val" ("eval"): the claims are evaluation data whatever it says
                self.assertEqual(samples[0].meta, {"split": "eval", "source": "trust_score"})
        self.assertIsNone(claim_answer({"text": ["Because."]}))
        self.assertIsNone(claim_answer([]))

    def test_qampari_formats(self):
        samples = list(iter_samples("qampari", os.path.join(FIXTURES, "qampari.jsonl.gz")))
        self.assertEqual(samples[0].answers[1], {"text": "Tenet", "aliases": ["TENET"]})
        self.assertEqual(samples[1].answers[0], {"text": "London", "aliases": ["City of London"]})
        self.assertEqual(_clean_wiki("[[Hornets Nest (1923 film)|Hornets Nest]]"), "Hornets Nest")
        self.assertEqual(_clean_wiki("[[Asimovs Science Fiction]]"), "Asimovs Science Fiction")
        self.assertEqual(_clean_wiki("Notepad++"), "Notepad++")


class ParseTest(unittest.TestCase):
    def test_parse_json(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        with self.assertRaises(json.JSONDecodeError):
            parse_json("no json here")


class LLMClientTest(unittest.TestCase):
    def client(self, **overrides):
        return LLMClient({**load_config()["llm"], **overrides})

    def test_truncated_output_is_final_not_retried(self):
        client, calls = self.client(), []

        def post(payload):
            calls.append(payload)
            return {"choices": [{"finish_reason": "length", "message": {"content": '{"claims": ['}}]}

        client._post = post
        with self.assertRaises(LLMUnprocessable) as raised:
            client._chat_json([], {}, "decompose", None, 0.0)
        self.assertEqual(raised.exception.code, "output_truncated")
        self.assertIn("4096", str(raised.exception))
        self.assertEqual(len(calls), 1)            # asking again would only truncate again

    def rejecting_server(self, body):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        class Reject(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(400)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Reject)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return self.client(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1", http_retries=0)

    def test_rejected_request_is_final(self):
        client = self.rejecting_server(b'{"error": "maximum context length is 16384 tokens"}')
        with self.assertRaises(LLMUnprocessable) as raised:
            client._chat_json([{"role": "user", "content": "x"}], {}, "decompose", None, 0.0)
        self.assertEqual(raised.exception.code, "request_rejected")
        self.assertIn("maximum context length", str(raised.exception))

    def test_a_server_without_structured_output_is_a_setup_error(self):
        """vLLM 0.5.4 rejects response_format json_schema (12-01): that must stop the run, not pass for a verdict."""
        client = self.rejecting_server(b'{"message": "[{\'loc\': (\'body\', \'response_format\', \'type\'), '
                                       b'\'msg\': \"Input should be \'text\' or \'json_object\'\"}]"}')
        with self.assertRaises(LLMError) as raised:
            client._chat_json([{"role": "user", "content": "x"}], {}, "entail_judge", None, 0.0)
        self.assertNotIsInstance(raised.exception, LLMUnprocessable)
        self.assertIn("data-labeling", str(raised.exception))


class ScriptedLLM:
    """Returns queued outputs for "decompose"; judges answer from fixed tables."""

    def __init__(self, outputs, not_atomic=(), entail_judge=True, has_information=False):
        self.outputs, self.not_atomic, self.entail_judge = list(outputs), set(not_atomic), entail_judge
        self.has_information = has_information
        self.calls = []

    async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
        self.calls.append((name, messages))
        if name in ("decompose", "qampari"):
            if not self.outputs:
                raise LLMError("no scripted output left")
            return self.outputs.pop(0)
        if name == "form_judge":
            claim = messages[-1]["content"][len("Claim: "):]
            return {"atomic": claim not in self.not_atomic, "self_contained": True}
        if name == "entail_judge":
            return {"entailed": self.entail_judge}
        if name == "non_content_judge":
            return {"has_information": self.has_information}
        if name == "coverage_judge":
            return {"covered": True}
        return {"correct": True}


def claims(*texts):
    return {"sentence_type": "content", "claims": [{"text": t, "type": "factual"} for t in texts]}


class PipelineTest(unittest.TestCase):
    QUESTION = "Who wrote Hallelujah?"
    SENTENCE = "Leonard Cohen wrote Hallelujah in 1984 and John Cale covered Hallelujah in 1991."

    def make(self, llm, raise_errors=False, **overrides):
        cfg = load_config()
        cfg["nli"]["backend"] = "mock"
        cfg["pipeline"].update(overrides)
        stats = {}
        return Pipeline(cfg, llm, NLIService(cfg["nli"], stats), stats, raise_errors=raise_errors), stats

    def unit(self, must_keep=(), dataset="asqa"):
        return Unit("s::0", "s", dataset, 0, self.SENTENCE, self.QUESTION,
                    sentences=[self.SENTENCE], must_keep=list(must_keep))

    def run_unit(self, llm, unit=None, **overrides):
        async def go():
            pipeline, stats = self.make(llm, **overrides)
            return await pipeline.process_unit(unit or self.unit()), stats
        return asyncio.run(go())

    GOOD = claims("Leonard Cohen wrote Hallelujah in 1984.", "John Cale covered Hallelujah in 1991.")

    def test_pass_first_round(self):
        record, _ = self.run_unit(ScriptedLLM([self.GOOD]))
        self.assertEqual((record["status"], record["rounds"], len(record["claims"])), ("passed", 0, 2))

    def test_fabrication_is_repaired(self):
        bad = claims("Leonard Cohen wrote Hallelujah in 1984.", "John Cale covered Hallelujah in 1991.",
                     "Leonard Cohen was born in Montreal.")
        llm = ScriptedLLM([bad, self.GOOD])
        record, stats = self.run_unit(llm)
        self.assertEqual((record["status"], record["rounds"]), ("passed", 1))
        self.assertEqual(stats["issue.unsupported"], 1)
        feedback = [m for name, m in llm.calls if name == "decompose"][1][-1]["content"]
        self.assertIn("Claim 3", feedback)
        self.assertIn("not fully supported", feedback)

    def test_repair_conversation_keeps_all_attempts_and_votes(self):
        partial = claims("Leonard Cohen wrote Hallelujah in 1984.")
        llm = ScriptedLLM([partial] * 3)
        record, _ = self.run_unit(llm, max_repair_rounds=2, keep_history=True)
        rounds = [m for name, m in llm.calls if name == "decompose"]
        self.assertEqual(len(rounds[2]) - len(rounds[0]), 4)  # two (assistant, user) pairs
        incomplete = [i for i in record["history"][0]["issues"] if i["code"] == "incomplete"][0]
        self.assertEqual(incomplete["nli"], {"mock": False})

    def test_omission_fails_after_max_rounds(self):
        partial = claims("Leonard Cohen wrote Hallelujah in 1984.")
        record, stats = self.run_unit(ScriptedLLM([partial] * 3), max_repair_rounds=2)
        self.assertEqual((record["status"], record["rounds"]), ("failed", 2))
        codes = {i["code"] for i in record["issues"]}
        self.assertEqual(codes, {"missing_number", "incomplete"})

    def test_invented_number(self):
        bad = claims("Leonard Cohen wrote Hallelujah in 1985.", "John Cale covered Hallelujah in 1991.")
        record, stats = self.run_unit(ScriptedLLM([bad, self.GOOD]))
        self.assertEqual(record["status"], "passed")
        self.assertEqual(stats["issue.unsupported_number"], 1)
        self.assertEqual(stats["issue.missing_number"], 1)

    def test_short_answer_must_survive(self):
        dropped = claims("Leonard Cohen wrote Hallelujah in 1984.", "Cale covered Hallelujah in 1991.")
        unit = self.unit(must_keep=[("John Cale", ["John Cale"])])
        record, stats = self.run_unit(ScriptedLLM([dropped, self.GOOD]), unit=unit)
        self.assertEqual(record["status"], "passed")
        self.assertEqual(stats["issue.missing_term"], 1)

    def test_form_only_failure_becomes_warning(self):
        whole = claims(self.SENTENCE)
        llm = ScriptedLLM([whole] * 2, not_atomic={self.SENTENCE})
        record, _ = self.run_unit(llm, max_repair_rounds=1)
        self.assertEqual(record["status"], "warning")
        self.assertEqual([i["code"] for i in record["issues"]], ["not_atomic"])
        self.assertEqual(len(record["claims"]), 1)

    def test_form_only_issues_stop_after_one_repair(self):
        whole = claims(self.SENTENCE)
        llm = ScriptedLLM([whole] * 4, not_atomic={self.SENTENCE})
        record, _ = self.run_unit(llm)  # defaults: 3 repair rounds, 1 for form-only issues
        self.assertEqual((record["status"], record["rounds"]), ("warning", 1))
        self.assertEqual(len([n for n, _ in llm.calls if n == "decompose"]), 2)

    def test_completeness_disagreement_uses_coverage_judge(self):
        class Never(MockNLI):
            def predict(self, pairs):
                return [False] * len(pairs)

        async def go():
            from atomic.nli import _Batcher
            llm = ScriptedLLM([self.GOOD])
            pipeline, _ = self.make(llm)
            pipeline.nli._batchers.append(_Batcher(Never({"name": "never"}), 0.01))
            pipeline.nli.names.append("never")
            record = await pipeline.process_unit(self.unit())
            return record, [name for name, _ in llm.calls]

        record, calls = asyncio.run(go())
        self.assertEqual(record["status"], "passed")
        self.assertEqual(calls.count("coverage_judge"), 1)
        self.assertEqual(calls.count("entail_judge"), 2)  # one per claim (faithfulness)

    def test_mask_answer(self):
        question = "Which movies did Christopher Nolan direct?"
        self.assertEqual(mask_answer(["Christopher Nolan directed the movie Inception."],
                                     ["Inception"], question),
                         ["Christopher Nolan directed the movie [ANSWER]."])
        # alias used instead of the canonical name; longest name wins
        self.assertEqual(mask_answer(["The ship Imperator Nikolai I is registered."],
                                     ["Russian battleship Imperator Nikolai I", "Imperator Nikolai I"],
                                     "What ships?"), ["The ship [ANSWER] is registered."])
        # a one-letter name must not swallow ordinary letters or the article "a"/"e"
        self.assertEqual(mask_answer(["E is a text editor."], ["E"], "Which software is a text editor?"),
                         ["[ANSWER] is a text editor."])
        self.assertEqual(mask_answer(["Notepad++ is a text editor."], ["Notepad++"], "Which?"),
                         ["[ANSWER] is a text editor."])
        # unsafe: the name is part of the question, or a claim lacks it
        self.assertIsNone(mask_answer(["The Detroit Tigers won the competition that included the Detroit Tigers."],
                                      ["Detroit Tigers"], "What team won the competition that included the Detroit Tigers?"))
        self.assertIsNone(mask_answer(["Nolan directed a movie."], ["Inception"], question))

    def test_qampari_judge_never_sees_the_entity_and_is_shared(self):
        question = "Which movies did Christopher Nolan direct?"
        names = ("Inception", "Tenet", "Dunkirk")

        class ByAnswer(ScriptedLLM):
            async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
                if name == "qampari":
                    answer = messages[-1]["content"].split("Answer: ")[1]
                    return {"claims": [f"Christopher Nolan directed the movie {answer}."]}
                await asyncio.sleep(0.01)   # the units reach the judge while it is still busy
                return await super().chat_json(messages, schema, name, max_tokens, temperature)

        llm = ByAnswer([])
        sample = Sample("p", "qampari", question,
                        answers=[{"text": name, "aliases": []} for name in names])

        async def go():   # the answers of a sample are processed concurrently
            pipeline, _ = self.make(llm)
            return await pipeline.process_sample(sample, {}, lambda record: None)

        result, records = asyncio.run(go())
        self.assertEqual([r["status"] for r in records], ["passed"] * 3)
        self.assertEqual(result["num_claims"], 3)
        judged = [m[-1]["content"] for name, m in llm.calls if name == "qampari_judge"]
        self.assertEqual(len(judged), 1)                      # same wording -> one judge call
        self.assertIn("Answer: [ANSWER]", judged[0])
        self.assertIn("Christopher Nolan directed the movie [ANSWER].", judged[0])
        self.assertNotIn("Inception", judged[0])

    def test_number_reformatting_passes_without_repair(self):
        sentence = "The Opium Wars (1st: 1839-42) hurt 5 provinces of China."
        unit = Unit("s::0", "s", "eli5", 0, sentence, "What happened?", sentences=[sentence])

        class Yes(MockNLI):   # isolate the number rule from the lexical mock NLI
            def predict(self, pairs):
                return [True] * len(pairs)

        def run(*texts):
            async def go():
                from atomic.nli import _Batcher
                pipeline, stats = self.make(ScriptedLLM([claims(*texts)] * 4))
                pipeline.nli._batchers = [_Batcher(Yes(), 0.01)]
                return await pipeline.process_unit(unit), stats
            return asyncio.run(go())

        record, stats = run("The 1st Opium War lasted from 1839 to 1842.",
                            "The Opium Wars hurt five provinces of China.")
        self.assertEqual((record["status"], record["rounds"]), ("passed", 0))
        record, stats = run("The 1st Opium War lasted from 1839 to 1843.",
                            "The Opium Wars hurt provinces of China.")
        self.assertEqual(record["status"], "failed")
        messages = " ".join(i["message"] for i in record["issues"])
        self.assertIn("contains number(s) 1843", messages)
        self.assertIn("The number(s) 1842, 5 from the target sentence", messages)

    def test_broken_escape_is_rejected_and_stale_cache_is_redone(self):
        question = "Which spatial entity is located in Medve\u0111a?"       # the real character
        bad = "Marovac is located in Medve\\u0161a."                       # a literal backslash-u
        good = "Marovac is located in Medve\u0111a."
        self.assertTrue(checks.broken_escape(bad, question))
        self.assertFalse(checks.broken_escape(good, question))
        self.assertFalse(checks.broken_escape(bad, "the source itself says \\u0161"))

        unit = Unit("p::0", "p", "qampari", 0, "Marovac", question)
        record, stats = self.run_unit(ScriptedLLM([{"claims": [bad]}, {"claims": [good]}]), unit=unit)
        self.assertEqual((record["status"], record["rounds"]), ("passed", 1))
        self.assertEqual(stats["issue.garbled_text"], 1)

        sample = Sample("p", "qampari", question, answers=[{"text": "Marovac", "aliases": []}])
        stale = {"key": "p::0", "sample_id": "p", "dataset": "qampari", "idx": 0, "text": "Marovac",
                 "status": "passed", "rounds": 0, "issues": [],
                 "claims": [{"text": bad, "type": "factual"}]}

        async def go(cached):
            pipeline, stats = self.make(ScriptedLLM([{"claims": [good]}]))
            written = []
            result, _ = await pipeline.process_sample(sample, cached, written.append)
            return result, stats, written

        result, stats, written = asyncio.run(go({"p::0": stale}))
        self.assertEqual([c["text"] for c in result["claims"]], [good])     # redone, not reused
        self.assertEqual((stats["unit.revalidated"], len(written)), (1, 1))
        fine = dict(stale, claims=[{"text": good, "type": "factual"}])
        result, stats, written = asyncio.run(go({"p::0": fine}))
        self.assertEqual((stats["unit.cached"], written), (1, []))

    def test_qampari_dedup_is_text_only(self):
        async def go(use_nli):
            pipeline, stats = self.make(ScriptedLLM([]))
            await pipeline._dedup([
                {"text": "Leonard Cohen wrote Hallelujah.", "type": "factual", "sources": [0]},
                {"text": "Hallelujah was wrote by Leonard Cohen.", "type": "factual", "sources": [1]},
                {"text": "leonard cohen wrote hallelujah", "type": "factual", "sources": [2]},
            ], use_nli=use_nli)
            return stats.get("nli_pairs", 0), stats["claims_deduplicated"]
        self.assertEqual(asyncio.run(go(False)), (0, 1))
        self.assertEqual(asyncio.run(go(True))[1], 2)

    def test_non_content(self):
        empty = {"sentence_type": "non_content", "claims": []}
        # eli5: accepted only when the second-opinion judge agrees
        llm = ScriptedLLM([empty])
        record, _ = self.run_unit(llm, unit=self.unit(dataset="eli5"))
        self.assertEqual(record["status"], "non_content")
        self.assertIn("non_content_judge", [name for name, _ in llm.calls])
        record, stats = self.run_unit(ScriptedLLM([empty, self.GOOD], has_information=True),
                                      unit=self.unit(dataset="eli5"))
        self.assertEqual((record["status"], record["rounds"]), ("passed", 1))
        self.assertEqual(stats["issue.wrong_non_content"], 1)
        # asqa: never accepted, and the prompt says so
        llm = ScriptedLLM([empty, self.GOOD])
        record, _ = self.run_unit(llm)
        self.assertEqual((record["status"], record["rounds"]), ("passed", 1))
        self.assertIn("always return", llm.calls[0][1][0]["content"])
        self.assertNotIn("non_content_judge", [name for name, _ in llm.calls])
        record, _ = self.run_unit(ScriptedLLM([empty] * 4))
        self.assertEqual(record["status"], "failed")

    def test_llm_error_is_recorded(self):
        record, _ = self.run_unit(ScriptedLLM([]))
        self.assertEqual(record["status"], "error")

    def test_stage_two_raises_the_error_of_a_unit(self):
        async def go():
            pipeline, stats = self.make(ScriptedLLM([]), raise_errors=True, max_consecutive_errors=2)
            for _ in range(2):
                with self.assertRaises(LLMError):
                    await pipeline.process_unit(self.unit())
            return pipeline.aborted, stats
        aborted, stats = asyncio.run(go())
        self.assertEqual(stats["unit.error"], 2)
        self.assertIn("2 units failed in a row", aborted)        # a dead server still stops the run

    def test_unprocessable_unit_fails_without_counting_as_server_error(self):
        class TooLong(ScriptedLLM):
            async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
                raise LLMUnprocessable("output_truncated", "output longer than 4096 tokens")

        async def go():
            pipeline, stats = self.make(TooLong([]), max_consecutive_errors=2)
            records = [await pipeline.process_unit(self.unit()) for _ in range(4)]
            return records, pipeline.aborted, stats
        records, aborted, stats = asyncio.run(go())
        self.assertEqual({r["status"] for r in records}, {"failed"})   # not "error": never retried
        self.assertEqual(records[0]["issues"][0]["code"], "output_truncated")
        self.assertIsNone(aborted)
        self.assertEqual(stats["issue.output_truncated"], 4)

    def test_run_aborts_when_every_unit_errors(self):
        async def go():
            llm = ScriptedLLM([self.GOOD])          # one good answer, then the "server" is gone
            pipeline, _ = self.make(llm, max_consecutive_errors=3)
            statuses = []
            for i in range(5):
                unit = Unit(f"s::{i}", "s", "asqa", i, self.SENTENCE, self.QUESTION,
                            sentences=[self.SENTENCE])
                statuses.append((await pipeline.process_unit(unit))["status"])
                if i == 2:
                    self.assertIsNone(pipeline.aborted)   # only 2 errors in a row so far
            return statuses, pipeline.aborted, llm
        statuses, aborted, llm = asyncio.run(go())
        self.assertEqual(statuses, ["passed"] + ["error"] * 4)
        self.assertIn("3 units failed in a row", aborted)
        self.assertTrue(llm.aborted)

    def test_arbitration_on_disagreement(self):
        class Never(MockNLI):
            def predict(self, pairs):
                return [False] * len(pairs)

        async def go(policy, judge):
            llm = ScriptedLLM([], entail_judge=judge)
            pipeline, _ = self.make(llm)
            pipeline.policy = policy
            pipeline.nli = NLIService({"backend": "mock"})
            from atomic.nli import _Batcher
            pipeline.nli._batchers.append(_Batcher(Never({"name": "never"}), 0.01))
            verdict = await pipeline.entails("Paris is in France.", "Paris is in France.")
            return verdict, [name for name, _ in llm.calls]

        self.assertEqual(asyncio.run(go("arbitrate", True)), (True, ["entail_judge"]))
        self.assertEqual(asyncio.run(go("arbitrate", False)), (False, ["entail_judge"]))
        self.assertEqual(asyncio.run(go("all", True)), (False, []))
        self.assertEqual(asyncio.run(go("any", True)), (True, []))

    def test_qampari_requires_answer(self):
        unit = Unit("p::0", "p", "qampari", 0, "Tenet", "Which movies did Christopher Nolan direct?",
                    aliases=["TENET"])
        llm = ScriptedLLM([{"claims": ["Christopher Nolan directed a movie."]},
                           {"claims": ["Christopher Nolan directed the movie Tenet."]}])
        record, stats = self.run_unit(llm, unit=unit)
        self.assertEqual((record["status"], record["rounds"]), ("passed", 1))
        self.assertEqual(stats["issue.missing_answer"], 1)

    def test_partial_sample_is_marked_explicitly(self):
        answer = ("Leonard Cohen wrote Hallelujah in 1984.  He was Canadian. "
                  "John Cale covered Hallelujah in 1991.")
        sample = Sample("s#a0", "eli5", self.QUESTION, answer=answer,
                        meta={"split": "test", "subreddit": "explainlikeimfive"})
        outputs = [
            claims("Leonard Cohen wrote Hallelujah in 1984."),      # unit 0: passes
            claims("He was Canadian."), claims("He was Canadian."),  # unit 1: form warning
            claims("John Cale covered Hallelujah."),                 # unit 2: drops 1991 -> fails
        ]

        class InOrder(ScriptedLLM):
            """Scripted per target sentence, because units run concurrently."""
            def __init__(self):
                super().__init__([])
                self.by_sentence = {"wrote": outputs[:1], "Canadian": outputs[1:3],
                                    "covered": [outputs[3]] * 4}

            async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
                if name == "decompose":
                    task = [m["content"] for m in messages if m["role"] == "user"
                            and "Target sentence:" in m["content"]][-1]  # after the few-shot turns
                    for word, queue in self.by_sentence.items():
                        if word in task.split("Target sentence:")[1]:
                            return queue.pop(0)
                if name == "form_judge":
                    claim = messages[-1]["content"][len("Claim: "):]
                    return {"atomic": True, "self_contained": not claim.startswith("He ")}
                return await super().chat_json(messages, schema, name, max_tokens, temperature)

        async def go():
            pipeline, _ = self.make(InOrder())
            return await pipeline.process_sample(sample, {}, lambda record: None)

        result, records = asyncio.run(go())
        self.assertEqual(result["status"], "partial")
        self.assertEqual((result["split"], result["subreddit"]), ("test", "explainlikeimfive"))
        self.assertEqual(result["coverage"], {"units": 3, "passed": 1, "warning": 1, "non_content": 0,
                                              "failed": 1, "error": 0, "ratio": 0.6667})
        # verified claims only, each traceable to its sentence and carrying its own flags
        self.assertEqual(result["num_claims"], 2)
        self.assertEqual([(c["id"], c["sources"], c["flags"]) for c in result["claims"]],
                         [(0, [0], []), (1, [1], ["not_self_contained"])])
        units = result["units"]
        self.assertEqual([u["status"] for u in units], ["passed", "warning", "failed"])
        self.assertEqual([answer[u["span"][0]:u["span"][1]] for u in units],
                         ["Leonard Cohen wrote Hallelujah in 1984.", "He was Canadian.",
                          "John Cale covered Hallelujah in 1991."])
        self.assertEqual(units[1]["issues"], ["not_self_contained"])
        self.assertEqual(units[2]["issues"], ["incomplete", "missing_number"])
        self.assertEqual(units[2]["unverified_claims"],
                         [{"text": "John Cale covered Hallelujah.", "type": "factual"}])
        self.assertNotIn("unverified_claims", units[0])
        self.assertNotIn("John Cale covered Hallelujah.", [c["text"] for c in result["claims"]])

    def test_dedup_across_sentences(self):
        async def go():
            pipeline, _ = self.make(ScriptedLLM([]))
            return await pipeline._dedup([
                {"text": "Leonard Cohen wrote Hallelujah.", "type": "factual", "sources": [0]},
                {"text": "Hallelujah was wrote by Leonard Cohen.", "type": "factual", "sources": [1]},
                {"text": "John Cale covered Hallelujah.", "type": "factual", "sources": [1]},
            ])
        merged = asyncio.run(go())
        self.assertEqual([c["sources"] for c in merged], [[0, 1], [1]])


class NLIReplicaTest(unittest.TestCase):
    def test_replicas_share_one_queue_and_run_in_parallel(self):
        import threading
        import time

        class Slow(MockNLI):
            def __init__(self, tag, log):
                super().__init__({"name": "slow"})
                self.tag, self.log, self.batch_size = tag, log, 2

            def predict(self, pairs):
                self.log.append((self.tag, len(pairs), threading.current_thread().name))
                time.sleep(0.2)
                return [premise == hypothesis for premise, hypothesis in pairs]

        async def go(replicas):
            from atomic.nli import _Batcher
            log, stats = [], {}
            batcher = _Batcher([Slow(i, log) for i in range(replicas)], 0.01, stats)
            started = time.monotonic()
            verdicts = await asyncio.gather(*(batcher.submit(str(i % 2), "0") for i in range(0, 48)),
                                            *(batcher.submit(f"p{i}", f"p{i}") for i in range(22)))
            batcher.close()
            results = [verdict["entail"] for verdict in verdicts]   # stubs return bare bools
            return results, time.monotonic() - started, log, stats

        results, one, log, stats = asyncio.run(go(1))
        self.assertEqual(results[:4], [True, False, True, False])      # each request gets its own answer
        self.assertTrue(all(results[48:]))
        self.assertEqual(sum(n for _, n, _ in log), 24)                # 2 + 22 distinct pairs, no repeats
        results3, three, log3, stats3 = asyncio.run(go(3))
        self.assertEqual(results3, results)
        self.assertEqual({tag for tag, _, _ in log3}, {0, 1, 2})       # every replica did some work
        self.assertEqual(len({thread for _, _, thread in log3}), 3)    # each on its own thread
        self.assertLess(three, one * 0.6)                              # 3 batches at a time instead of 1
        self.assertEqual((stats["nli_replicas.slow"], stats3["nli_replicas.slow"]), (1, 3))
        self.assertEqual(stats3["nli_batch_pairs.slow"], 24)


class EndToEndMockTest(unittest.TestCase):
    def run_cli(self, out, *extra):
        argv = ["--mock", "--output-dir", out, "--set", "pipeline.progress_every=1000", *extra]
        return asyncio.run(run.run(run.parse_args(argv)))

    def read(self, path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_all_datasets_and_resume(self):
        with tempfile.TemporaryDirectory() as out:
            for dataset, file in (("asqa", "asqa.json"), ("eli5", "eli5.jsonl"),
                                  ("qampari", "qampari.jsonl.gz")):
                code = self.run_cli(out, "--dataset", dataset, "--data", os.path.join(FIXTURES, file))
                self.assertEqual(code, 0)
                samples = self.read(os.path.join(out, dataset, "claims.jsonl"))
                self.assertTrue(samples and all(s["claims"] for s in samples), dataset)

            units_path = os.path.join(out, "asqa", "units.jsonl")
            before = self.read(units_path)
            self.assertEqual(self.run_cli(out, "--dataset", "asqa", "--data",
                                          os.path.join(FIXTURES, "asqa.json")), 0)
            self.assertEqual(len(self.read(units_path)), len(before))  # nothing re-run
            with open(os.path.join(out, "asqa", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual(stats["unit.cached"], len(before))
            with open(os.path.join(out, "eli5", "stats.json"), encoding="utf-8") as f:
                eli5_stats = json.load(f)
            self.assertGreater(eli5_stats["rate.units_per_second"], 0)
            self.assertGreater(eli5_stats["llm_completion_tokens.decompose"], 0)
            self.assertIn("latency.decompose", eli5_stats)
            # requests answered from the cache never reach the model
            self.assertTrue(0 < eli5_stats["nli_batch_pairs.mock"] <= eli5_stats["nli_pairs"])

            eli5 = self.read(os.path.join(out, "eli5", "claims.jsonl"))
            by_id = {s["id"]: s for s in eli5}  # lines are written in completion order
            self.assertEqual([u["status"] for u in by_id["e1#a0"]["units"]],
                             ["passed", "passed", "non_content"])
            self.assertEqual(by_id["e1#a0"]["coverage"]["non_content"], 1)

    def test_an_evaluation_file_is_decomposed_under_its_own_dataset(self):
        with tempfile.TemporaryDirectory() as out:
            path = os.path.join(out, "expertqa_eval_top100_calibrated.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump([{"question": "Why is the ocean salty?", "docs": [],
                            "answers": [["Rivers carry dissolved salts to the ocean."],
                                        ["Water evaporates and leaves the salt behind."]]}], f)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(self.run_cli(out, "--dataset", "expertqa", "--data", path), 0)
            samples = self.read(os.path.join(out, "expertqa", "claims.jsonl"))
            self.assertEqual([(s["dataset"], s["split"], s["source"], len(s["units"])) for s in samples],
                             [("expertqa", "eval", "trust_score", 2)])
            self.assertTrue(samples[0]["claims"])

    def test_only_listed_questions_are_decomposed(self):
        with tempfile.TemporaryDirectory() as out:
            listed = os.path.join(out, "missing_gold.jsonl")
            with open(listed, "w", encoding="utf-8") as f:
                f.write(json.dumps({"question": "why do we sleep", "records": ["align/train/7"]}) + "\n")
                f.write("Why is the ocean salty?\n")                    # a plain line works as well
                f.write(json.dumps({"question": "Why is glass transparent?"}) + "\n")
            with contextlib.redirect_stdout(io.StringIO()) as text:
                code = self.run_cli(out, "--dataset", "eli5", "--data", os.path.join(FIXTURES, "eli5.jsonl"),
                                    "--questions", listed)
            self.assertEqual(code, 0)
            self.assertIn("questions listed: 3, found in the dataset: 2, not found: 1", text.getvalue())
            samples = self.read(os.path.join(out, "eli5", "claims.jsonl"))
            self.assertEqual(sorted(s["question"] for s in samples), ["Why do we sleep?", "Why is the ocean salty?"])
            self.assertEqual(self.read(os.path.join(out, "eli5", "questions_not_found.jsonl")),
                             [{"question": "Why is glass transparent?"}])

            # --list-only reports the same without a model; an evaluation file is one JSON array
            array = os.path.join(out, "eval.json")
            with open(array, "w", encoding="utf-8") as f:
                json.dump([{"question": "Why is the sky blue?", "docs": []}], f)
            with contextlib.redirect_stdout(io.StringIO()) as text:
                code = self.run_cli(os.path.join(out, "check"), "--dataset", "eli5", "--data",
                                    os.path.join(FIXTURES, "eli5.jsonl"), "--questions", listed, array, "--list-only")
            self.assertEqual(code, 0)
            self.assertIn("questions listed: 4, found in the dataset: 3, not found: 1", text.getvalue())
            self.assertIn("split=None subreddit=None: 3 samples", text.getvalue())
            self.assertFalse(os.path.exists(os.path.join(out, "check", "eli5", "claims.jsonl")))

    def test_sharding_partitions_samples(self):
        with tempfile.TemporaryDirectory() as out:
            data = ("--dataset", "asqa", "--data", os.path.join(FIXTURES, "asqa.json"))
            self.assertEqual(self.run_cli(out, *data, "--merge-shards", "2"), 1)   # nothing to merge yet
            ids = []
            for shard in ("0/2", "1/2"):
                self.run_cli(out, *data, "--shard", shard)
                name = f"claims.shard{shard[0]}of2.jsonl"
                ids += [s["id"] for s in self.read(os.path.join(out, "asqa", name))]
            self.assertEqual(sorted(ids), ["q1#a0", "q1#a1", "q2#a0", "q3#a0"])

            self.assertEqual(self.run_cli(out, *data, "--merge-shards", "2"), 0)
            merged = self.read(os.path.join(out, "asqa", "claims.jsonl"))
            self.assertEqual(sorted(s["id"] for s in merged), sorted(ids))
            with open(os.path.join(out, "asqa", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual((stats["samples"], stats["shards"]), (4, 2))
            self.assertEqual(stats["unit.passed"], sum(s["coverage"]["passed"] for s in merged))
            self.assertGreater(stats["rate.units_per_second"], 0)

    def test_dead_server_aborts_the_run_and_keeps_the_checkpoint(self):
        import socket
        with socket.socket() as probe:               # a port nothing listens on
            probe.bind(("127.0.0.1", 0))
            dead = f"http://127.0.0.1:{probe.getsockname()[1]}/v1"
        with tempfile.TemporaryDirectory() as out:
            argv = ["--dataset", "asqa", "--data", os.path.join(FIXTURES, "asqa.json"),
                    "--output-dir", out, "--set", f"llm.base_url={dead}", "--set", "nli.backend=mock",
                    "--set", "llm.http_retries=0", "--set", "pipeline.max_consecutive_errors=2"]
            with contextlib.redirect_stderr(io.StringIO()) as err:
                code = asyncio.run(run.run(run.parse_args(argv)))
            self.assertEqual(code, 2)
            self.assertIn("ABORTED", err.getvalue())
            files = sorted(os.listdir(os.path.join(out, "asqa")))
            self.assertEqual(files, ["units.jsonl"])        # no half-written claims file is published
            self.assertTrue(all(u["status"] == "error"
                                for u in self.read(os.path.join(out, "asqa", "units.jsonl"))))


class DatasetStatsTest(unittest.TestCase):
    def test_counts_by_split_and_subreddit(self):
        def rec(q_id, subreddit, text):
            return json.dumps({"q_id": q_id, "title": f"Question {q_id}?", "subreddit": subreddit,
                               "answers": {"a_id": ["x"], "text": [text], "score": [3]}})

        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "train"))
            os.makedirs(os.path.join(root, "test"))
            with open(os.path.join(root, "train", "data.jsonl"), "w") as f:
                f.write(rec("a", "explainlikeimfive", "One fact. Another fact. A third.") + "\n")
                f.write(rec("b", "AskHistorians", "Not to discourage answers, see this thread.") + "\n")
                f.write(rec("c", "askscience", "Light scatters. So the sky is blue.") + "\n")
            with open(os.path.join(root, "test", "data.jsonl"), "w") as f:
                f.write(rec("a", "explainlikeimfive", "One fact. Another fact. A third.") + "\n")
                f.write(rec("d", "explainlikeimfive", "Short.") + "\n")
            units = os.path.join(root, "units.jsonl")
            with open(units, "w") as f:
                f.write(json.dumps({"key": "a#a0::0", "sample_id": "a#a0", "status": "passed",
                                    "claims": [{"text": "x", "type": "opinion"}]}) + "\n")
                f.write(json.dumps({"key": "d#a0::0", "sample_id": "d#a0", "status": "failed",
                                    "claims": []}) + "\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                stats, duplicates, quality = dataset_stats.main(["eli5", root, "--outputs", root])

        # "test" sorts before "train": the repeated id is counted once, where first seen
        self.assertEqual(stats[("test", "explainlikeimfive")]["samples"], 2)
        self.assertEqual(stats[("test", "explainlikeimfive")]["units"], 4)
        self.assertEqual(stats[("train", "explainlikeimfive")]["samples"], 0)
        self.assertEqual(stats[("train", "explainlikeimfive")]["records"], 1)
        self.assertEqual(stats[("train", "AskHistorians")]["non_answer"], 1)
        self.assertEqual(stats[("train", "askscience")]["units"], 2)
        self.assertEqual(duplicates, {("test", "train"): 1})
        self.assertEqual(quality["explainlikeimfive"]["passed"], 1)
        self.assertEqual(quality["explainlikeimfive"]["failed"], 1)
        self.assertEqual(quality["explainlikeimfive"]["opinion"], 1)
        self.assertIn("first seen in 'test', repeated in 'train': 1", out.getvalue())


INSTRUCTION = ("Instruction: Write an accurate, engaging, and concise answer for the given question "
               "using only the provided search results (some of which might be irrelevant) and cite "
               "them properly. When citing several search results, use [1][2][3].")


def alce_prompt(question, docs):
    body = "".join(f"Document [{i}](Title: {title}): {text}\n" for i, (title, text) in enumerate(docs, 1))
    return f"{INSTRUCTION}\n\nQuestion: {question}\n\n{body}\nAnswer:"


class EvidenceTest(unittest.TestCase):
    DOCS = [("Plymouth Colony", "The Mayflower anchored at Provincetown Harbor on November 11, 1620."),
            ("Mayflower (ship): history", "Question: where did they land? Document [9] is a red herring.\nSecond line."),
            ("Plymouth Rock", "It is traditionally said that the Pilgrims first set foot at Plymouth Rock.")]
    QUESTION = "Where did the Pilgrims first land?"

    def test_parse_prompt(self):
        instruction, question, docs = parse_prompt(alce_prompt(self.QUESTION, self.DOCS))
        self.assertEqual(instruction, INSTRUCTION)
        self.assertEqual(question, self.QUESTION)
        self.assertEqual([(d.idx, d.title, d.text) for d in docs],
                         [(i, t, x) for i, (t, x) in enumerate(self.DOCS, 1)])
        # the same prompt after a chat template was applied
        wrapped = ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                   + alce_prompt(self.QUESTION, self.DOCS) + "<|eot_id|>")
        self.assertEqual(parse_prompt(wrapped)[1:], (question, docs))
        with self.assertRaises(ValueError):
            parse_prompt("Just some text without the expected layout.\n\nAnswer:")
        with self.assertRaises(ValueError):
            parse_prompt(f"{INSTRUCTION}\n\nQuestion: q\n\nDocument [2](Title: t): x\n\nAnswer:")

    def test_refusal_and_citations(self):
        self.assertTrue(is_refusal("I apologize, but I couldn't find an answer to your question in the search results."))
        self.assertFalse(is_refusal("The Pilgrims landed at Provincetown Harbor [1]."))
        self.assertEqual(citations("They landed there [3][1]. Later they moved [1][2]."), [3, 1, 2])

    def write_sets(self, root):
        refusal = "I apologize, but I couldn't find an answer to your question in the search results."
        rows = {
            ("align", "train"): [
                {"prompt": alce_prompt(self.QUESTION, self.DOCS), "chosen": "They landed at Provincetown Harbor [1].",
                 "rejected": "They landed at Plymouth Rock first [3]."},
                {"prompt": alce_prompt('Who sang the song "Hallelujah"?', self.DOCS), "chosen": refusal,
                 "rejected": "Leonard Cohen sang it [2]."},
                {"prompt": "broken prompt", "chosen": "x", "rejected": "y"},
            ],
            ("align", "test"): [{"prompt": alce_prompt("Why is the sky blue?", self.DOCS), "chosen": refusal,
                                 "rejected": "Because of scattering [1]."}],
            ("sft", "train"): [{"messages": [
                {"role": "user", "content": alce_prompt(self.QUESTION, self.DOCS)},
                {"role": "assistant", "content": "They landed at Provincetown Harbor [1]."}]}],
        }
        for (name, split), records in rows.items():
            os.makedirs(os.path.join(root, name, split))
            with open(os.path.join(root, name, split, "data.jsonl"), "w") as f:
                for record in records:
                    f.write(json.dumps(record) + "\n")
        os.makedirs(os.path.join(root, "eval"))
        with open(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"), "w") as f:
            json.dump([
                {"question": "Why is the sky blue?", "answers": [["scattering"], ["Rayleigh"]],
                 "docs": [{"title": f"T{i}", "text": f"text {i}", "answers_found": [int(i == 6), 0], "rec_score": 0.0}
                          for i in range(8)]},
                {"question": "Another one?", "answers": [["a"]],
                 "docs": [{"title": "T", "text": "x", "answers_found": [1], "rec_score": 1.0}]},
            ], f)

    def test_loaders_and_inventory(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_sets(root)
            samples = list(iter_prompt_samples(os.path.join(root, "align"), "align"))
            self.assertEqual([s.id for s in samples],
                             ["align/train/0", "align/train/1", "align/train/2", "align/test/0"])
            self.assertEqual((samples[0].question, len(samples[0].docs)), (self.QUESTION, 3))
            self.assertEqual((samples[0].chosen_refuses, samples[1].chosen_refuses), (False, True))
            self.assertIn("parse_error", samples[2].meta)
            sft = list(iter_prompt_samples(os.path.join(root, "sft"), "sft"))
            self.assertEqual((sft[0].question, sft[0].chosen, sft[0].rejected),
                             (self.QUESTION, "They landed at Provincetown Harbor [1].", ""))

            evals = list(iter_eval_samples(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"),
                                           "trust_score", top_k=5))
            self.assertEqual((evals[0].split, len(evals[0].docs), evals[0].docs[0].idx), ("asqa", 5, 1))
            self.assertEqual(evals[0].answers, [["scattering"], ["Rayleigh"]])
            self.assertEqual(len(evals[0].meta["answers_found"]), 5)

            # our stage-1 outputs: one of the training questions was decomposed, from the train split
            os.makedirs(os.path.join(root, "ours", "asqa"))
            with open(os.path.join(root, "ours", "asqa", "claims.jsonl"), "w") as f:
                f.write(json.dumps({"id": "q1#a0", "split": "train",
                                    "question": 'Who sang the song "Hallelujah"?'}) + "\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                seen = inspect_prompts.main([
                    "--match", os.path.join(root, "ours"), "--align", os.path.join(root, "align"),
                    "--sft", os.path.join(root, "sft"), "--trust-score", os.path.join(root, "eval")])
            text = out.getvalue()
            self.assertEqual({k: len(v) for k, v in seen["align"].items()}, {"train": 2, "test": 1})
            self.assertIn("[train] 记录 3，解析成功 2 (66.7%)", text)
            self.assertIn("正例回答是拒答的：1 (50.0%)", text)
            self.assertIn("asqa          1  来自的数据划分：{'train': 1}", text)
            self.assertIn("注意：有 1 个问题同时出现在评测集 asqa 里", text)      # align/test: sky question
            self.assertIn("前 5 篇文档里至少含一个标准答案的题：1 (50.0%)", text)   # doc 7 is beyond the top 5
            self.assertIn("sft/train 与 align/train 共有的问题：1 (100.0%)", text)


class TableNLI:
    """NLI stub: verdicts looked up by (document title, claim); silent elsewhere."""
    names = ["t5_true", "deberta"]

    def __init__(self, table):
        self.table = table

    async def score(self, premise, hypothesis):
        title = premise.split("\n")[0][len("Title: "):]
        t5, deberta, clash = self.table.get((title, hypothesis), (0.02, 0.02, 0.02))
        return {"t5_true": {"entail": t5 >= 0.5, "score": t5, "contradiction": None},
                "deberta": {"entail": deberta >= 0.5, "score": deberta, "contradiction": clash}}


class GateLLM:
    """LLM stub for the gates: fixed ask-points, hits looked up by (question, claim)."""

    def __init__(self, ask_points, hits, entail=True, contradicts=True, same_thing=True,
                 paraphrases=("Q2?", "Q3?"), kind="fact", second=None, closest=None):
        self.points, self.hits, self.entail, self.contradicts = ask_points, hits, entail, contradicts
        self.second = second or {}                  # the second look: category by (question, claim) or claim
        self.closest = closest or {}                # the ask-point a second-look hit goes on, by claim
        self.same_thing, self.kind = same_thing, kind
        self.rewordings = list(paraphrases)
        self.calls = collections.Counter()
        self.ask_inputs = []
        self.second_inputs = []

    async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
        self.calls[name] += 1
        user = messages[-1]["content"]
        if name == "readings":                 # the question's own wording is the ambiguous name
            name_used = user.split("\n")[0][len("Question: "):].rstrip("?")
            return {"kind": self.kind, "expression": name_used,
                    "readings": [f"{name_used} (1999)", f"{name_used} (2005)"]}
        if name == "ask_points":
            self.ask_inputs.append(user)
            return {"ask_points": self.points}
        if name == "paraphrase":
            return {"paraphrases": self.rewordings}
        if name == "answer_gate":
            question = user.split("\n")[0][len("Question: "):]
            claim = user.rsplit("Claim: ", 1)[1]
            found = self.hits.get((question, claim), self.hits.get(claim, []))
            return {"reason": "stub", "hits": found}
        if name == "second_look":
            question = user.split("\n")[0][len("Question: "):]
            claim = user.rsplit("Statement: ", 1)[1]
            self.second_inputs.append(user)
            found = self.second.get((question, claim), self.second.get(claim, "background"))
            if isinstance(found, Exception):
                raise found
            return {"reason": "second", "category": found}
        if name == "closest_ask_point":
            return {"ask_point": self.closest.get(user.rsplit("Statement: ", 1)[1], 1)}
        if name == "entail_judge":
            return {"entailed": self.entail}
        if name == "conflict_judge":
            return {"claim_about": "a year", "same_thing": self.same_thing, "document_says": "in 1921",
                    "contradicts": self.contradicts, "type": "time"}
        if name == "match_judge":
            return {"matches": [1, 0, 7]}
        raise AssertionError(name)


class GatesTest(unittest.TestCase):
    DOCS = [Doc(1, "A", "text a"), Doc(2, "B", "text b"), Doc(3, "C", "text c")]

    def gates(self, llm, table, **overrides):
        cfg = load_config()
        cfg["labeling"].update(overrides)
        stats = {}
        return Gates(cfg, llm, TableNLI(table), stats), stats

    def test_label_rule(self):
        self.assertEqual(assign_label("contradicted", False, True, False), "3")
        self.assertEqual(assign_label("insufficient", False, True, False), "insufficient")
        self.assertEqual(assign_label("supported", False, True, False), "1")
        self.assertEqual(assign_label("supported", False, False, False), "2")
        self.assertEqual(assign_label("supported", True, True, False), "4")     # shaky support
        self.assertEqual(assign_label("supported", False, True, True), "4")     # answer gate flips
        # a claim that does not answer the question is background, however shaky its support
        self.assertEqual(assign_label("supported", False, False, True), "2")
        self.assertEqual(assign_label("supported", True, False, False), "2")

    def test_relabel_applies_the_current_rule_to_stored_outcomes(self):
        clear = {"doc": 1, "support": True, "clear": True}
        shaky = {"doc": 1, "support": True, "clear": False}
        clash = {"doc": 2, "support": False, "clear": False, "contradicts": True}
        record = {"ask_points": ["a?"], "coverage": None, "claims": [
            {"label": "4", "hits": [], "flipped": False, "fact": {"docs": [shaky]}},
            {"label": "1", "hits": [1], "flipped": True, "fact": {"docs": [clear]}},
            # an older rule made this "4" because another document was flagged as contradicting
            {"label": "4", "hits": [1], "flipped": False, "fact": {"unstable": True, "docs": [clear, clash]}}],
            "chosen": {"claims": [{"label": "1", "hits": [1], "flipped": False, "fact": {"docs": [clash]}}]}}
        relabel(record)
        self.assertEqual([c["label"] for c in record["claims"]], ["2", "4", "1"])
        self.assertEqual(record["claims"][2]["fact"]["contradicting_docs"], [2])
        self.assertEqual(record["coverage"]["points"], ["covered"])
        # the response side of a record is relabelled the same way
        self.assertEqual((record["chosen"]["claims"][0]["label"], record["chosen"]["coverage"]["behaviour"]),
                         ("3", "refuse"))

    def test_second_look_is_asked_only_where_a_supported_claim_found_no_hit(self):
        clear = fact_summary([{"doc": 1, "support": True, "clear": True}])
        silent = fact_summary([{"doc": 1, "support": False, "clear": False}])

        def claim(text, label, hits, variant_hits, fact=clear):
            return {"cid": text, "text": text, "label": label, "hits": hits, "reason": "first",
                    "variant_hits": variant_hits, "flipped": any(v != bool(hits) for v in variant_hits),
                    "fact": fact}
        claims = [claim("missed", "2", [], [False, False]), claim("answers", "1", [1], [True, True]),
                  claim("wavers", "4", [1], [True, False]), claim("silent", "insufficient", [], [False, False], silent),
                  claim("background", "2", [], [False, False])]
        variants = [{"question": "Q2?", "ask_points": ["p2?"]}, {"question": "Q3?", "ask_points": ["p3?"]}]

        async def go():
            llm = GateLLM(["p?"], {}, second={"missed": "explanation", ("Q3?", "wavers"): "answer"})
            gates, stats = self.gates(llm, {})
            again = [await gates.look_again("Q?", ["p?"], variants, c) for c in claims]
            return again, llm.calls, stats
        again, calls, stats = asyncio.run(go())
        missed, answers, wavers, silent_claim, background = again
        # asked on the question and both variants for the missed claim and the background, once for
        # the variant the wavering claim missed; never for a claim every look found, or one without support
        self.assertEqual((calls["second_look"], stats["second_look.asked"], stats["second_look.hit"]), (7, 7, 4))
        self.assertEqual((missed["label"], missed["hits"], missed["variant_hits"], missed["flipped"]),
                         ("1", [1], [True, True], False))
        self.assertEqual(missed["first_look"], {"hits": [], "reason": "first", "variant_hits": [False, False],
                                                "flipped": False})
        self.assertEqual(missed["second_look"], {"hits": [1], "reason": "second", "category": "explanation",
                                                 "variant_hits": [True, True],
                                                 "variant_categories": ["explanation", "explanation"]})
        self.assertEqual((wavers["label"], wavers["second_look"]["hits"], wavers["second_look"]["variant_hits"],
                          wavers["second_look"]["variant_categories"]), ("1", None, [None, True], [None, "answer"]))
        self.assertEqual((stats["second_look.category.explanation"], stats["second_look.category.background"]), (3, 3))
        self.assertIs(answers, claims[1])
        self.assertIs(silent_claim, claims[3])
        self.assertEqual((background["label"], background["second_look"]["hits"],
                          background["second_look"]["category"]), ("2", [], "background"))
        # --relabel keeps both looks: the combined outcome is derived again from them
        record = {"ask_points": ["p?"], "coverage": None,
                  "claims": [dict(missed, hits=[], label="2"), dict(wavers, flipped=True, label="4")]}
        relabel(record)
        self.assertEqual([(c["label"], c["hits"], c["flipped"]) for c in record["claims"]],
                         [("1", [1], False), ("1", [1], False)])
        self.assertEqual(record["coverage"]["behaviour"], "answer")

    def test_the_second_look_sees_no_ask_points_and_puts_a_hit_on_the_closest_one(self):
        claim = {"cid": "c", "text": "c", "label": "2", "hits": [], "reason": "first", "variant_hits": [False],
                 "flipped": False, "fact": fact_summary([{"doc": 1, "support": True, "clear": True}])}
        variants = [{"question": "Q2?", "ask_points": ["v1?", "v2?"]}]

        async def go(points, category):
            llm = GateLLM(points, {}, second={"c": category}, closest={"c": 2})
            gates, stats = self.gates(llm, {})
            return await gates.look_again("Q?", points, variants, claim), llm, stats
        again, llm, stats = asyncio.run(go(["p1?", "p2?"], "answer"))
        self.assertEqual(llm.second_inputs, ["Question: Q?\nStatement: c", "Question: Q2?\nStatement: c"])
        # only the hit on the question is put on an ask-point; a variant's hit is only a yes
        self.assertEqual((again["hits"], again["variant_hits"], again["label"], llm.calls["closest_ask_point"]),
                         ([2], [True], "1", 1))
        again, llm, _ = asyncio.run(go(["p?"], "explanation"))      # one ask-point: no need to ask
        self.assertEqual((again["hits"], llm.calls["closest_ask_point"]), ([1], 0))
        for category in ("restates", "other_question", "background"):
            again, llm, _ = asyncio.run(go(["p1?", "p2?"], category))
            self.assertEqual((again["hits"], again["second_look"]["category"], again["label"],
                              llm.calls["closest_ask_point"]), ([], category, "2", 0))

    def test_a_rejected_second_look_is_an_error_and_runaway_output_reads_as_no_hit(self):
        claim = {"cid": "c", "text": "c", "label": "2", "hits": [], "reason": "first", "variant_hits": [],
                 "flipped": False, "fact": fact_summary([{"doc": 1, "support": True, "clear": True}])}

        async def go(error):
            gates, stats = self.gates(GateLLM(["p?"], {}, second={"c": error}), {})
            return await gates.look_again("Q?", ["p?"], [], claim), stats
        # a request the server rejects fails the record, which the next run retries
        with self.assertRaises(LLMUnprocessable):
            asyncio.run(go(LLMUnprocessable("request_rejected", "HTTP 400: bad request")))
        again, stats = asyncio.run(go(LLMUnprocessable("output_truncated", "output longer than 200 tokens")))
        self.assertEqual((again["second_look"]["hits"], again["label"], stats["second_look.fallback"]), ([], "2", 1))

    def test_coverage_states(self):
        claims = [{"label": "1", "hits": [1]}, {"label": "4", "hits": [2]}, {"label": "insufficient", "hits": [3]},
                  {"label": "3", "hits": [3]}, {"label": "2", "hits": []}]
        result = coverage(["a?", "b?", "c?", "d?"], claims)
        self.assertEqual(result["points"], ["covered", "uncertain", "no_evidence", "unaddressed"])
        self.assertEqual((result["strict"], result["loose"], result["behaviour"]), (0.25, 0.5, "partial"))
        self.assertEqual(coverage(["a?"], [{"label": "insufficient", "hits": [1]}])["behaviour"], "refuse")
        self.assertEqual(coverage(["a?"], [{"label": "4", "hits": [1]}])["behaviour"], "answer")

    def fact(self, table, claim="c", **llm_options):
        async def go():
            llm = GateLLM(["p?"], {}, **llm_options)
            gates, stats = self.gates(llm, table)
            return await gates.fact(claim, self.DOCS), llm.calls, stats
        return asyncio.run(go())

    def test_fact_gate(self):
        result, calls, _ = self.fact({("A", "c"): (0.97, 0.95, 0.01)})
        self.assertEqual((result["status"], result["unstable"], result["supporting_docs"]),
                         ("supported", False, [1]))
        self.assertEqual(calls, {})                                   # clear-cut: no LLM needed
        self.assertEqual(result["docs"][0]["scores"]["deberta"], {"entail": 0.95, "contradiction": 0.01})

        # the two models disagree -> the LLM decides, and the support counts as shaky
        result, calls, stats = self.fact({("A", "c"): (0.9, 0.2, 0.05)})
        self.assertEqual((result["status"], result["unstable"]), ("supported", True))
        self.assertEqual((calls["entail_judge"], stats["fact.arbitrated"]), (1, 1))
        result, _, _ = self.fact({("A", "c"): (0.9, 0.2, 0.05)}, entail=False)
        self.assertEqual(result["status"], "insufficient")

        # both say "entailed", but one score sits in the gray zone
        result, _, _ = self.fact({("A", "c"): (0.6, 0.95, 0.01)})
        self.assertEqual((result["status"], result["unstable"]), ("supported", True))
        # ... unless another document supports the claim clearly
        result, _, _ = self.fact({("A", "c"): (0.6, 0.95, 0.01), ("B", "c"): (0.99, 0.99, 0.0)})
        self.assertEqual((result["unstable"], result["supporting_docs"]), (False, [1, 2]))

        # a contradiction score sends the pair to the conflict judge
        result, calls, _ = self.fact({("B", "c"): (0.01, 0.02, 0.93)})
        self.assertEqual((result["status"], result["contradicting_docs"]), ("contradicted", [2]))
        self.assertEqual((result["docs"][1]["conflict_type"], calls["conflict_judge"]), ("time", 1))
        self.assertEqual(result["docs"][1]["conflict_evidence"], "in 1921")
        result, _, _ = self.fact({("B", "c"): (0.01, 0.02, 0.93)}, contradicts=False)
        self.assertEqual(result["status"], "insufficient")           # the judge did not confirm it
        # "contradicts" about a different thing (another film, another person) does not count
        result, _, stats = self.fact({("B", "c"): (0.01, 0.02, 0.93)}, same_thing=False)
        self.assertEqual((result["status"], stats.get("fact.conflict_confirmed", 0)), ("insufficient", 0))
        result, calls, _ = self.fact({("B", "c"): (0.01, 0.02, 0.3)})
        self.assertEqual((result["status"], calls["conflict_judge"]), ("insufficient", 0))

        # supported clearly by one document and flagged as contradicted by another: the flag is
        # kept, but it does not unsettle the support
        result, _, _ = self.fact({("A", "c"): (0.99, 0.99, 0.0), ("B", "c"): (0.01, 0.02, 0.93)})
        self.assertEqual((result["status"], result["unstable"], result["contradicting_docs"]),
                         ("supported", False, [2]))

    def item(self, *claims, **extra):
        return {"id": "align/train/7", "dataset": "asqa", "question": "Q?", "docs": self.DOCS,
                "claims": [{"cid": f"g{n}", "text": text} for n, text in enumerate(claims)], **extra}

    def test_label_item(self):
        table = {("A", "answers"): (0.99, 0.99, 0.0), ("A", "background"): (0.99, 0.99, 0.0),
                 ("A", "flips"): (0.99, 0.99, 0.0), ("B", "wrong"): (0.0, 0.0, 0.9)}
        hits = {"answers": [1], "background": [], "flips": [2], ("Q3?", "flips"): [],
                "wrong": [1], "unknown": [2, 9]}

        async def go():
            llm = GateLLM(["p1?", "p2?", "p3?"], hits)
            gates, stats = self.gates(llm, table, readings=True)
            record = await gates.label_item(self.item(
                "answers", "background", "flips", "wrong", "unknown",
                chosen="An answer [1].", reference_points=["r1?", "r2?", "r3?"]))
            return record, llm, stats

        record, llm, stats = asyncio.run(go())
        calls = llm.calls
        by_text = {c["text"]: c for c in record["claims"]}
        self.assertEqual({t: c["label"] for t, c in by_text.items()},
                         {"answers": "1", "background": "2", "flips": "4", "wrong": "3",
                          "unknown": "insufficient"})
        self.assertEqual(by_text["flips"]["variant_hits"], [True, False])
        self.assertEqual(by_text["unknown"]["hits"], [2])              # 9 is not an ask-point
        self.assertEqual(record["coverage"]["points"], ["covered", "uncertain", "unaddressed"])
        self.assertEqual(record["coverage"]["behaviour"], "partial")
        # the variants reword the question and reorder (and renumber) the documents
        self.assertEqual([v["question"] for v in record["variants"]], ["Q2?", "Q3?"])
        self.assertEqual((record["kind"], record["expression"], record["rejected_readings"]),
                         ("fact", "Q", []))
        self.assertEqual((record["readings"], record["variants"][0]["readings"]),
                         (["Q (1999)", "Q (2005)"], ["Q2 (1999)", "Q2 (2005)"]))
        # the ask-points are written from the question and its readings, without the documents
        self.assertEqual(llm.ask_inputs[0], "Question: Q?\nReadings:\n- Q (1999)\n- Q (2005)")
        self.assertEqual(stats["readings.found"], 3)
        self.assertTrue(all(sorted(v["doc_order"]) == [1, 2, 3] for v in record["variants"]))
        self.assertEqual(record["reference"], {"points": ["r1?", "r2?", "r3?"], "matches": [1, 0, 0],
                                                "recall": 0.3333, "unmatched_ask_points": 2})
        self.assertEqual((record["chosen"], len(record["docs"])), ("An answer [1].", 3))
        self.assertEqual((calls["readings"], calls["ask_points"]), (3, 3))   # base + two variants
        self.assertEqual(calls["answer_gate"], 15)                     # 5 claims x 3 questions
        self.assertEqual(stats["label.1"], 1)

    def test_readings_must_share_a_name_from_the_question(self):
        question = "Who played the Joker in Batman?"
        films = ["Batman (1989 film)", "Batman (1966 film)"]
        self.assertEqual(valid_readings(question, "fact", "Batman", films), films)
        # one reading is no ambiguity; a reading under another name is dropped
        self.assertEqual(valid_readings(question, "fact", "Batman", films[:1]), [])
        self.assertEqual(valid_readings(question, "fact", "Batman", films + ["The Dark Knight"]), films)
        # possible answers are not readings: a list question has none ...
        albums = ["In Your Face (Fishbone album)", "Fishbone (EP)"]
        self.assertEqual(valid_readings("Which album has Fishbone as performer?", "list",
                                        "Fishbone", albums), [])
        # ... the name must be one the question uses ...
        self.assertEqual(valid_readings(question, "fact", "the Batman films", films), [])
        self.assertEqual(valid_readings(question, "fact", "", films), [])
        # ... and the items of a superlative do not carry it
        self.assertEqual(valid_readings("what is the largest island in the mediterranean sea", "fact",
                                        "largest island", ["Sicily", "Sardinia"]), [])

    def test_rejected_readings_leave_one_open_question(self):
        async def go():
            llm = GateLLM(["Q?"], {"answers": [1]}, kind="list")
            gates, stats = self.gates(llm, {("A", "answers"): (0.99, 0.99, 0.0)}, readings=True)
            return await gates.label_item(self.item("answers")), llm, stats
        record, llm, stats = asyncio.run(go())
        self.assertEqual((record["readings"], record["expression"]), ([], ""))
        self.assertEqual(record["rejected_readings"], ["Q (1999)", "Q (2005)"])
        self.assertEqual(llm.ask_inputs[0], "Question: Q?\nReadings: none")
        self.assertEqual((stats["readings.rejected"], stats["readings.kind.list"]), (3, 3))

    def test_readings_are_off_unless_asked_for(self):
        async def go():
            llm = GateLLM(["Q?"], {"answers": [1]}, kind="fact")
            gates, stats = self.gates(llm, {("A", "answers"): (0.99, 0.99, 0.0)})
            return await gates.label_item(self.item("answers")), llm, stats
        record, llm, stats = asyncio.run(go())
        # the documents are not asked what a name may stand for, here or in the reworded variants
        self.assertNotIn("readings", llm.calls)
        self.assertEqual((record["readings"], record["rejected_readings"], record["kind"]), ([], [], ""))
        self.assertEqual([v["readings"] for v in record["variants"]], [[], []])
        self.assertEqual((record["ask_points"], record["claims"][0]["label"]), (["Q?"], "1"))
        self.assertTrue(all(text.endswith("Readings: none") for text in llm.ask_inputs))

    def test_reference_recall_counts_what_the_evidence_can_show(self):
        async def go():
            gates, _ = self.gates(GateLLM(["p1?"], {}), {})
            return await gates.label_item(self.item(
                "c", reference_points=["r1?", "r2?", "r3?"], reference_in_docs=[True, False, True]))
        reference = asyncio.run(go())["reference"]                     # the stub matches r1 only
        self.assertEqual((reference["recall"], reference["in_docs"], reference["recall_in_docs"]),
                         (0.3333, [True, False, True], 0.5))

    def test_unusable_answer_gate_output_counts_as_no_hit(self):
        class Runaway(GateLLM):
            async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
                if name == "answer_gate":
                    raise LLMUnprocessable("output_truncated", "output longer than 200 tokens")
                return await super().chat_json(messages, schema, name, max_tokens, temperature)

        async def go():
            gates, stats = self.gates(Runaway(["p?"], {}), {("A", "c"): (0.99, 0.99, 0.0)},
                                      perturbations=0)
            return await gates.label_item(self.item("c")), stats
        record, stats = asyncio.run(go())
        self.assertEqual((record["claims"][0]["label"], record["claims"][0]["hits"]), ("2", []))
        self.assertEqual(stats["answer_gate.fallback"], 1)

    def test_runaway_decomposition_falls_back_to_the_question(self):
        class Runaway(GateLLM):
            async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
                if name in ("readings", "ask_points", "paraphrase"):
                    raise LLMUnprocessable("output_truncated", "output longer than 600 tokens")
                return await super().chat_json(messages, schema, name, max_tokens, temperature)

        async def go():
            gates, stats = self.gates(Runaway(["unused?"], {"answers": [1]}),
                                      {("A", "answers"): (0.99, 0.99, 0.0)})
            return await gates.label_item(self.item("answers")), stats
        record, stats = asyncio.run(go())
        self.assertEqual((record["ask_points"], record["claims"][0]["label"]), (["Q?"], "1"))
        self.assertEqual([v["question"] for v in record["variants"]], ["Q?", "Q?"])
        self.assertEqual(stats["paraphrase.fallback"], 1)

    def test_no_perturbation_means_no_stability_calls(self):
        async def go():
            llm = GateLLM(["p1?"], {"answers": [1]})
            gates, _ = self.gates(llm, {("A", "answers"): (0.99, 0.99, 0.0)}, perturbations=0)
            return await gates.label_item(self.item("answers")), llm.calls
        record, calls = asyncio.run(go())
        self.assertEqual((record["claims"][0]["label"], record["variants"]), ("1", []))
        self.assertEqual((calls["paraphrase"], calls["readings"], calls["ask_points"],
                          calls["answer_gate"]), (0, 0, 1, 1))


class LabelCliTest(unittest.TestCase):
    DOCS = [("Plymouth Colony", "The Mayflower anchored at Provincetown Harbor on November 11, 1620."),
            ("Squanto", "Squanto was a member of the Patuxet tribe.")]
    QUESTION = "When did the Mayflower anchor?"

    def write(self, root):
        os.makedirs(os.path.join(root, "align", "train"))
        with open(os.path.join(root, "align", "train", "data.jsonl"), "w") as f:
            for question, chosen in ((self.QUESTION, "It anchored on November 11, 1620 [1]."),
                                     (self.QUESTION, "A second record of the same question [1]."),
                                     ("A dev-split question?", "x [1]."),
                                     ("An evaluation question?", "x [1]."),
                                     ("Nobody decomposed this?", "x [1].")):
                f.write(json.dumps({"prompt": alce_prompt(question, self.DOCS), "chosen": chosen,
                                    "rejected": "y [2]."}) + "\n")
        os.makedirs(os.path.join(root, "eval"))
        with open(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"), "w") as f:
            json.dump([{"question": "An evaluation question?", "answers": [["a"]], "docs": []}], f)
        os.makedirs(os.path.join(root, "ours", "asqa"))
        claims = [{"text": "The Mayflower anchored at Provincetown Harbor on November 11, 1620.", "type": "factual", "flags": []},
                  {"text": "The Mayflower anchored at Provincetown Harbor on November 21, 1620.", "type": "factual", "flags": []},
                  {"text": "Squanto was a member of the Patuxet tribe.", "type": "factual", "flags": ["not_atomic"]},
                  {"text": "The Pilgrims later founded Harvard.", "type": "factual", "flags": []},
                  {"text": "The author thinks the Pilgrims were brave.", "type": "opinion", "flags": []}]
        with open(os.path.join(root, "ours", "asqa", "claims.jsonl"), "w") as f:
            for sid, split, question in (("q1#a0", "train", self.QUESTION),
                                         ("q2#a0", "dev", "A dev-split question?"),
                                         ("q3#a0", "train", "An evaluation question?")):
                f.write(json.dumps({"id": sid, "split": split, "question": question, "claims": claims}) + "\n")

    def run_cli(self, root, *extra):
        argv = ["--mock", "--output-dir", os.path.join(root, "out"), "--match", os.path.join(root, "ours"),
                "--set", f"paths.evidence.align={root}/align", "--set", f"paths.evidence.trust_score={root}/eval",
                "--set", "paths.datasets.asqa=/nonexistent", *extra]
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            code = asyncio.run(label.run(label.parse_args(argv)))
        return code, out.getvalue()

    def test_selection_labels_and_resume(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            code, text = self.run_cli(root)
            self.assertEqual(code, 0)
            self.assertIn("去掉同时出现在评测集里的问题：1 个", text)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
            # only the training-split question that stage 1 decomposed, once
            self.assertEqual([(r["id"], r["dataset"], r["gold_ids"]) for r in records],
                             [("align/train/0", "asqa", ["q1#a0"])])
            record = records[0]
            self.assertEqual(record["chosen"], "It anchored on November 11, 1620 [1].")
            self.assertEqual([c["cid"] for c in record["claims"]], ["g0", "g1", "g2", "g3"])   # no opinion
            self.assertEqual([c["label"] for c in record["claims"]], ["1", "3", "2", "insufficient"])
            self.assertEqual(record["claims"][2]["flags"], ["not_atomic"])
            self.assertEqual(record["claims"][0]["fact"]["supporting_docs"], [1])
            self.assertEqual(record["claims"][1]["fact"]["docs"][0]["conflict_type"], "number")
            self.assertEqual((record["coverage"]["behaviour"], len(record["variants"])), ("answer", 2))
            with open(os.path.join(root, "out", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual(stats["asqa"]["labels"], {"1": 1, "2": 1, "3": 1, "4": 0, "insufficient": 1})
            self.assertEqual(stats["asqa"]["vs_positive_response"]["dataset_answers__ours_answer"], 1)
            self.assertEqual(stats["all"]["questions"], 1)
            self.assertGreater(stats["run"]["llm_calls.answer_gate"], 0)

            self.assertEqual(os.path.getsize(os.path.join(root, "out", "errors.jsonl")), 0)
            code, text = self.run_cli(root)                       # nothing left to do
            self.assertEqual(code, 0)
            self.assertIn("已完成 1 题，待处理 0 题", text)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                self.assertEqual(len(f.readlines()), 1)

            code, _ = self.run_cli(root, "--keep-eval-overlap", "--set", "labeling.max_claims=2")
            with open(os.path.join(root, "out", "selection.jsonl"), encoding="utf-8") as f:
                chosen = [json.loads(line) for line in f]
            self.assertEqual({c["question"] for c in chosen}, {self.QUESTION, "An evaluation question?"})

    def test_only_labels_the_records_an_id_list_names(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            with open(os.path.join(root, "align", "train", "data.jsonl"), "a") as f:
                f.write(json.dumps({"prompt": alce_prompt(self.QUESTION, [("Mayflower", "It left in 1620.")]),
                                    "chosen": "x [1].", "rejected": "y [1]."}) + "\n")
            ids = os.path.join(root, "draw.jsonl")
            with open(ids, "w") as f:      # a draw of dpo_sources.py; the question nobody decomposed stays out
                f.writelines(json.dumps({"id": f"align/train/{n}"}) + "\n" for n in (1, 4, 5))
            code, text = self.run_cli(root, "--only", ids)
            self.assertEqual(code, 0, text)
            self.assertIn("--only：3 条记录", text)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                self.assertEqual(sorted(json.loads(line)["id"] for line in f), ["align/train/1", "align/train/5"])
            with open(os.path.join(root, "empty.txt"), "w"):
                pass
            code, _ = self.run_cli(root, "--only", os.path.join(root, "empty.txt"))
            self.assertEqual(code, 1)

    def test_every_record_of_the_split_is_labelled_and_same_evidence_is_shared(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            other_docs = [("Mayflower", "The ship left Plymouth, England, in September 1620.")]
            with open(os.path.join(root, "align", "train", "data.jsonl"), "a") as f:
                f.write(json.dumps({"prompt": alce_prompt(self.QUESTION, other_docs),
                                    "chosen": "It anchored on November 11, 1620 [1].",
                                    "rejected": "y [1]."}) + "\n")
            code, text = self.run_cli(root, "--per-dataset", "0", "--all-records")
            self.assertEqual(code, 0, text)
            self.assertIn("取 1 题、3 条记录", text)
            self.assertIn("第一阶段没有可用陈述的问题：2 个（2 条记录）", text)
            self.assertIn("其中 1 题与别的记录问题和文档都相同", text)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                records = {r["id"]: r for r in map(json.loads, f)}
            self.assertEqual(sorted(records), ["align/train/0", "align/train/1", "align/train/5"])
            first, second, third = (records[f"align/train/{n}"] for n in (0, 1, 5))
            # the same question and documents: the labels of the first record, its own response
            self.assertEqual((second["same_evidence_as"], second["chosen"]),
                             ("align/train/0", "A second record of the same question [1]."))
            self.assertEqual((second["claims"], second["evidence_key"]), (first["claims"], first["evidence_key"]))
            self.assertNotIn("same_evidence_as", first)
            # other documents: labelled on its own, and nothing there supports the claims
            self.assertNotEqual(third["evidence_key"], first["evidence_key"])
            self.assertEqual(([c["label"] for c in first["claims"]], {c["label"] for c in third["claims"]}),
                             (["1", "3", "2", "insufficient"], {"insufficient"}))
            with open(os.path.join(root, "out", "missing_gold.jsonl"), encoding="utf-8") as f:
                missing = {m["question"]: m for m in map(json.loads, f)}
            self.assertEqual({q: (m["records"], m["stage1"]) for q, m in missing.items()},
                             {"A dev-split question?": (["align/train/2"], "dev"),
                              "Nobody decomposed this?": (["align/train/4"], "none")})
            with open(os.path.join(root, "out", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual((stats["all"]["questions"], stats["all"]["distinct_questions"]), (3, 1))
            self.assertEqual((stats["run"]["items_sharing_labels"], stats["run"]["items"],
                              stats["run"]["questions_without_stage1_claims"]), (1, 2, 2))

            # an interrupted run: the record that shares its evidence is filled in from the file
            labels = os.path.join(root, "out", "labels.jsonl")
            with open(labels, "w", encoding="utf-8") as f:
                f.write(json.dumps(first) + "\n" + json.dumps(third) + "\n")
            code, text = self.run_cli(root, "--per-dataset", "0", "--all-records")
            self.assertIn("已完成 2 题，待处理 1 题", text)
            with open(os.path.join(root, "out", "stats.json"), encoding="utf-8") as f:
                self.assertNotIn("llm_calls.answer_gate", json.load(f)["run"])     # no model was asked
            with open(labels, encoding="utf-8") as f:
                again = [json.loads(line) for line in f][-1]
            self.assertEqual((again["id"], again["same_evidence_as"], again["claims"]),
                             ("align/train/1", "align/train/0", first["claims"]))

            # response side: the two records with the same evidence differ in their positive
            # response and share the negative one
            code, text = self.run_cli(root, "--responses")
            self.assertEqual(code, 0, text)
            with open(os.path.join(root, "out", "responses.jsonl"), encoding="utf-8") as f:
                responses = {r["id"]: r for r in map(json.loads, f)}
            self.assertEqual(len(responses), 3)
            self.assertEqual(responses["align/train/1"]["rejected"], responses["align/train/0"]["rejected"])
            self.assertNotEqual(responses["align/train/1"]["chosen"]["text"],
                                responses["align/train/0"]["chosen"]["text"])
            with open(os.path.join(root, "out", "responses_stats.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["run"]["responses_sharing_labels"], 1)

    def test_evaluation_sets_are_labelled_with_the_claims_of_their_own_files(self):
        def doc(title, text, found):
            return {"title": title, "text": text, "answers_found": found, "rec_score": 0.0}

        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            filler = [doc(f"Other {n}", "Nothing about it.", [0]) for n in range(3)]
            sets = {
                # the gold answer is only in the sixth document, which the model does not see
                "asqa": [{"question": self.QUESTION, "answers": [["November 11, 1620"]],
                          "docs": [doc(*self.DOCS[0], [0]), doc(*self.DOCS[1], [0])] + filler
                          + [doc("Late", "It anchored on November 11, 1620.", [1])]}],
                "eli5": [{"question": "Why did the Pilgrims sail?", "answers": [["Claim A."], ["Claim B."]],
                          "docs": [doc(*self.DOCS[0], [1, 0])]},
                         {"question": "Nobody decomposed this one?", "answers": [["C."]], "docs": [doc("T", "x", [0])]}],
                "expertqa": [{"question": "Which tribe was Squanto a member of?",
                              "answers": [["Squanto was a member of the Patuxet tribe."]],
                              "docs": [doc(*self.DOCS[1], [1])]}],
            }
            for name, records in sets.items():
                with open(os.path.join(root, "eval", f"{name}_eval_top100_calibrated.json"), "w") as f:
                    json.dump(records, f)
            os.makedirs(os.path.join(root, "ours", "eli5"))
            os.makedirs(os.path.join(root, "ours", "expertqa"))
            with open(os.path.join(root, "ours", "eli5", "claims.jsonl"), "w") as f:
                # the same question from another release of ELI5 (its long answer), and from the
                # evaluation file: only the latter counts
                f.write(json.dumps({"id": "lfqa#a0", "split": "test", "question": "Why did the Pilgrims sail?",
                                    "claims": [{"text": "LFQA claim.", "type": "factual"}]}) + "\n")
                f.write(json.dumps({"id": "ts#a0", "split": "eval", "source": "trust_score",
                                    "question": "Why did the Pilgrims sail?",
                                    "claims": [{"text": "Claim A.", "type": "factual"},
                                               {"text": "Claim B.", "type": "factual"}]}) + "\n")
            with open(os.path.join(root, "ours", "expertqa", "claims.jsonl"), "w") as f:
                f.write(json.dumps({"id": "sq#a0", "split": "eval", "source": "trust_score",
                                    "question": "Which tribe was Squanto a member of?",
                                    "claims": [{"text": "Squanto was a member of the Patuxet tribe.",
                                                "type": "factual"}]}) + "\n")
            code, text = self.run_cli(root, "--eval", "--per-dataset", "0")
            self.assertEqual(code, 0, text)
            self.assertNotIn("去掉同时出现在评测集里的问题", text)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                records = {r["id"]: r for r in map(json.loads, f)}
            self.assertEqual({key: r["dataset"] for key, r in records.items()},
                             {"trust_score/asqa/0": "asqa", "trust_score/eli5/0": "eli5",
                              "trust_score/expertqa/0": "expertqa"})
            asqa, eli5 = records["trust_score/asqa/0"], records["trust_score/eli5/0"]
            # stage-1 claims of any split; the first five documents only
            self.assertEqual((asqa["gold_ids"], len(asqa["docs"])), (["q1#a0"], 5))
            self.assertEqual(asqa["trust_score"], {"found": [0], "answerable": False})
            self.assertEqual(([c["text"] for c in eli5["claims"]], eli5["gold_ids"]), (["Claim A.", "Claim B."], ["ts#a0"]))
            self.assertEqual(eli5["trust_score"], {"found": [1, 0], "answerable": True})
            with open(os.path.join(root, "out", "missing_gold.jsonl"), encoding="utf-8") as f:
                self.assertEqual([m["records"] for m in map(json.loads, f)], [["trust_score/eli5/1"]])
            with open(os.path.join(root, "out", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            for name in ("asqa", "eli5", "expertqa"):
                versus = stats[name]["vs_trust_score"]
                self.assertEqual(sum(n for key, n in versus.items() if key != "agreement"), 1)
            self.assertIn("trust_score_unanswerable__ours_answer", stats["asqa"]["vs_trust_score"])
            self.assertNotIn("vs_positive_response", stats["all"])

    def test_questions_decomposed_later_are_picked_up_from_a_second_root(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            full = ("--per-dataset", "0", "--all-records")
            self.assertEqual(self.run_cli(root, *full)[0], 0)
            with open(os.path.join(root, "out", "missing_gold.jsonl"), encoding="utf-8") as f:
                self.assertEqual(len(f.readlines()), 2)
            # stage 1 is run again for the questions it left out, into a directory of its own
            os.makedirs(os.path.join(root, "extra", "eli5"))
            with open(os.path.join(root, "extra", "eli5", "claims.jsonl"), "w") as f:
                f.write(json.dumps({"id": "e9#a0", "split": "train", "question": "Nobody decomposed this?", "claims": [
                    {"text": "Squanto was a member of the Patuxet tribe.", "type": "factual", "flags": []}]}) + "\n")
            roots = ("--match", os.path.join(root, "ours"), os.path.join(root, "extra"))
            code, text = self.run_cli(root, *full, *roots)
            self.assertEqual(code, 0, text)
            self.assertIn("已完成 2 题，待处理 1 题", text)                 # only the new record is labelled
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
            self.assertEqual([(r["id"], r["dataset"], r["gold_ids"]) for r in records][-1],
                             ("align/train/4", "eli5", ["e9#a0"]))
            with open(os.path.join(root, "out", "missing_gold.jsonl"), encoding="utf-8") as f:
                self.assertEqual([json.loads(line)["stage1"] for line in f], ["dev"])
            # the question stage 1 only has in its dev split joins in when that is allowed;
            # a sample that the second root decomposed again is not taken twice
            with open(os.path.join(root, "ours", "asqa", "claims.jsonl")) as f:
                again = [line for line in f if '"q2#a0"' in line]
            os.makedirs(os.path.join(root, "extra", "asqa"))
            with open(os.path.join(root, "extra", "asqa", "claims.jsonl"), "w") as f:
                f.writelines(again)
            code, text = self.run_cli(root, *full, *roots, "--any-split")
            self.assertIn("已完成 3 题，待处理 1 题", text)
            self.assertEqual(os.path.getsize(os.path.join(root, "out", "missing_gold.jsonl")), 0)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                last = [json.loads(line) for line in f][-1]
            self.assertEqual((last["question"], last["gold_ids"], len(last["claims"])),
                             ("A dev-split question?", ["q2#a0"], 4))

    def test_a_stage1_root_without_claims_stops_the_run(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            code, _ = self.run_cli(root, "--per-dataset", "0", "--all-records",
                                   "--match", os.path.join(root, "ours"), os.path.join(root, "moved_away"))
            self.assertEqual(code, 1)
            self.assertFalse(os.path.exists(os.path.join(root, "out", "labels.jsonl")))

    def test_records_built_from_readings_can_be_labelled_again(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            other_docs = [("Mayflower", "The ship left Plymouth, England, in September 1620.")]
            with open(os.path.join(root, "align", "train", "data.jsonl"), "a") as f:
                f.write(json.dumps({"prompt": alce_prompt(self.QUESTION, other_docs), "chosen": "x [1].",
                                    "rejected": "y [1]."}) + "\n")
            full = ("--per-dataset", "0", "--all-records")
            for step in ((), ("--responses",), ("--targets",)):
                self.assertEqual(self.run_cli(root, *full, *step)[0], 0)
            out = os.path.join(root, "out")
            code, text = self.run_cli(root, "--forget-readings")
            self.assertEqual(code, 0)
            self.assertIn("其中 0 条的问点用到了按同名对象的拆分", text)
            self.assertFalse(os.path.exists(os.path.join(out, "labels.jsonl.with_readings")))

            # as if two of the three records had been split by readings: one in the question
            # itself, one only in a reworded variant
            with open(os.path.join(out, "labels.jsonl"), encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
            records[0]["readings"] = ["Mayflower (ship)", "Mayflower (film)"]
            records[2]["variants"][1]["readings"] = ["Mayflower (ship)", "Mayflower (film)"]
            with open(os.path.join(out, "labels.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(record) + "\n" for record in records)
            code, text = self.run_cli(root, "--forget-readings")
            self.assertIn("3 条记录，其中 2 条", text)
            for name in ("labels.jsonl", "responses.jsonl", "targets.jsonl"):
                with open(os.path.join(out, name), encoding="utf-8") as f:
                    self.assertEqual([json.loads(line)["id"] for line in f], [records[1]["id"]], name)
                with open(os.path.join(out, name + ".with_readings"), encoding="utf-8") as f:
                    self.assertEqual(len(f.readlines()), 3, name)
            # the usual commands then label exactly these records again
            code, text = self.run_cli(root, *full)
            self.assertIn("已完成 1 题，待处理 2 题", text)
            with open(os.path.join(out, "stats.json"), encoding="utf-8") as f:
                self.assertNotIn("llm_calls.readings", json.load(f)["run"])
            code, text = self.run_cli(root, "--responses")
            self.assertIn("已完成 1 题，待处理 2 题", text)

    def test_targets_are_written_from_both_sides_and_rerendered(self):
        question = "Which tribe was Squanto a member of?"
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            path = os.path.join(root, "align", "train", "data.jsonl")
            with open(path) as f:
                rows = [json.loads(line) for line in f]
            rows[0]["chosen"] = "The Mayflower anchored at Provincetown Harbor on November 11, 1620 [1]."
            rows.append({"prompt": alce_prompt(question, self.DOCS), "chosen": "Patuxet [2].",
                         "rejected": "Wampanoag [1]."})
            with open(path, "w") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            os.makedirs(os.path.join(root, "ours", "qampari"))
            with open(os.path.join(root, "ours", "qampari", "claims.jsonl"), "w") as f:
                f.write(json.dumps({"id": "p1", "split": "train", "question": question,
                                    "units": [{"idx": 0, "status": "passed", "text": "Patuxet"},
                                              {"idx": 1, "status": "passed", "text": "Wampanoag"}],
                                    "claims": [{"text": "Squanto was a member of the Patuxet tribe.", "type": "factual",
                                                "flags": [], "sources": [0]},
                                               {"text": "Squanto was a member of the Wampanoag tribe.", "type": "factual",
                                                "flags": [], "sources": [1]}]}) + "\n")
            self.assertEqual(self.run_cli(root, "--targets")[0], 1)         # nothing labelled yet
            self.assertEqual(self.run_cli(root)[0], 0)
            self.assertEqual(self.run_cli(root, "--responses")[0], 0)
            code, text = self.run_cli(root, "--targets")
            self.assertEqual(code, 0, text)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                gold = {r["dataset"]: r for r in map(json.loads, f)}
            # a QAMPARI claim knows which item of the answer list it is about
            self.assertEqual([c.get("answer") for c in gold["qampari"]["claims"]], ["Patuxet", "Wampanoag"])
            self.assertNotIn("answer", gold["asqa"]["claims"][0])
            with open(os.path.join(root, "out", "targets.jsonl"), encoding="utf-8") as f:
                written = {r["dataset"]: r for r in map(json.loads, f)}
            prose, listed = written["asqa"], written["qampari"]
            self.assertEqual((prose["form"], prose["behaviour"], prose["target"]),
                             ("prose", "answer", "The Mayflower anchored at Provincetown Harbor on November 11, 1620 [1]."))
            # the gold claim and the claim of the positive response are one fact
            self.assertEqual([(f["pid"], f["level"], f["docs"], f["origins"]) for f in prose["pool"]],
                             [("p0", "1", [1], ["g0", "c0"])])
            self.assertEqual((prose["audit"]["rounds"], [c["label"] for c in prose["audit"]["claims"]],
                              prose["given"]), (1, ["1"], {"chosen": ["p0"], "rejected": []}))
            # the sentence is the fact word for word, and the check found nothing against it
            self.assertEqual((prose["sentences"][0]["check"], prose["pool"][0]["final"]),
                             ({"parts": 1, "unsupported": 0, "contradicted": 0, "unsplit": 0, "uncited": 0}, "1"))
            # the list is put together without a model, from the item the supported claim is about
            self.assertEqual((listed["form"], listed["target"], listed["audit"],
                              [s["written_by"] for s in listed["sentences"]]), ("list", "Patuxet [2].", None, ["fact"]))
            self.assertEqual(listed["given"], {"chosen": ["p0"], "rejected": []})
            with open(os.path.join(root, "out", "targets_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual((stats["all"]["behaviour"], stats["all"]["vs_positive_response"]["agreement"]),
                             ({"answer": 2}, 1.0))
            self.assertEqual((stats["all"]["pooled_coverage"]["chosen"]["all_records"],
                              stats["all"]["pooled_coverage"]["rejected"]["all_records"]), (1.0, 0.0))
            self.assertEqual((stats["asqa"]["check_supported"], stats["run"]["llm_calls.write_answer"]), (1.0, 1))
            self.assertEqual(stats["asqa"]["facts_checked"]["certain"],
                             {"passed": 1, "partial": 0, "failed": 0, "unchecked": 0})
            code, text = self.run_cli(root, "--targets")                    # nothing left to do
            self.assertIn("已完成 2 条，待处理 0 条", text)

            # changed templates are applied without a model
            self.assertTrue(listed["pool"][0]["support_clear"])
            listed["pool"][0].update(level="4", support_clear=False)       # uncertain, for want of clear support
            with open(os.path.join(root, "out", "targets.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(prose) + "\n" + json.dumps(listed) + "\n")
            code, text = self.run_cli(root, "--targets", "--render", "--set", "targets.hedge_mark=(not sure)")
            self.assertEqual(code, 0)
            self.assertIn("2 条按当前模板重新生成文本，其中 1 条有变化", text)
            with open(os.path.join(root, "out", "targets.jsonl"), encoding="utf-8") as f:
                self.assertEqual([json.loads(line)["target"] for line in f][1], "Patuxet (not sure) [2].")
            self.assertTrue(os.path.exists(os.path.join(root, "out", "targets.jsonl.bak")))
            with open(os.path.join(root, "out", "targets_stats.json"), encoding="utf-8") as f:
                self.assertIn("seconds", json.load(f)["run"])               # the run's own figures stay

            def rendered(*sets):
                code, text = self.run_cli(root, "--targets", "--render", *[a for v in sets for a in ("--set", v)])
                self.assertEqual(code, 0, text)
                with open(os.path.join(root, "out", "targets.jsonl"), encoding="utf-8") as f:
                    return [json.loads(line) for line in f][1], text
            # a "4" with clear support, one only because the answer gate wavered, is written
            # without the mark unless asked for
            listed["pool"][0]["support_clear"] = True
            with open(os.path.join(root, "out", "targets.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(prose) + "\n" + json.dumps(listed) + "\n")
            self.assertEqual(rendered()[0]["target"], "Patuxet [2].")
            self.assertEqual(rendered("targets.mark_answer_flips=true")[0]["target"], "Patuxet (uncertain) [2].")
            # targets written before the pool kept it get it from the claims of their facts
            del listed["pool"][0]["support_clear"]
            with open(os.path.join(root, "out", "targets.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(prose) + "\n" + json.dumps(listed) + "\n")
            again, text = rendered()
            self.assertIn("1 条记录补记了各事实的支持是否明确", text)
            self.assertEqual((again["pool"][0]["support_clear"], again["target"]), (True, "Patuxet [2]."))

            # so is another rule for the records where the dataset itself refuses
            listed["chosen_refuses"] = True
            with open(os.path.join(root, "out", "targets.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(prose) + "\n" + json.dumps(listed) + "\n")
            self.run_cli(root, "--targets", "--render", "--set", "targets.when_dataset_refuses=follow")
            with open(os.path.join(root, "out", "targets.jsonl"), encoding="utf-8") as f:
                again = [json.loads(line) for line in f][1]
            self.assertEqual((again["behaviour"], again["evidence_behaviour"], again["target"]),
                             ("refuse", "answer", load_config()["targets"]["refusal"]))
            self.assertEqual(len(again["sentences"]), 1)                    # kept for the other rules
            with open(os.path.join(root, "out", "targets_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)["qampari"]
            self.assertEqual((stats["behaviour"], stats["vs_positive_response"]["dataset_refuses__ours_answer"],
                              stats["dataset_refuses__facts"], stats["dataset_refuses__certain_facts"]),
                             ({"refuse": 1}, 1, 1, 0))

            # the check is what a rewrite needs: records written before it kept a verdict per
            # fact are not mixed with new ones
            prose["audit"] = {"failed_sentences": [], "behaviour": "answer", "claims": []}
            with open(os.path.join(root, "out", "targets.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(prose) + "\n")
            code, text = self.run_cli(root, "--targets")
            self.assertEqual(code, 1)
            code, text = self.run_cli(root, "--targets", "--render")
            self.assertIn("1 条记录是按旧的核对方式写的", text)

    def test_second_look_writes_a_new_run_and_keeps_the_targets_it_does_not_change(self):
        question = "Which tribe was Squanto a member of?"
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            path = os.path.join(root, "align", "train", "data.jsonl")
            with open(path) as f:
                rows = [json.loads(line) for line in f]
            rows.append({"prompt": alce_prompt(question, self.DOCS), "chosen": "Patuxet [2].",
                         "rejected": "Wampanoag [1]."})
            with open(path, "w") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            os.makedirs(os.path.join(root, "ours", "qampari"))
            with open(os.path.join(root, "ours", "qampari", "claims.jsonl"), "w") as f:
                f.write(json.dumps({"id": "p1", "split": "train", "question": question,
                                    "units": [{"idx": 0, "status": "passed", "text": "Patuxet"}],
                                    "claims": [{"text": "Squanto was a member of the Patuxet tribe.", "type": "factual",
                                                "flags": [], "sources": [0]}]}) + "\n")
            for extra in ((), ("--responses",), ("--targets",)):
                self.assertEqual(self.run_cli(root, *extra)[0], 0)
            out, again = os.path.join(root, "out"), os.path.join(root, "again")
            self.assertEqual(self.run_cli(root, "--second-look")[0], 1)                         # no --from
            self.assertEqual(self.run_cli(root, "--second-look", "--from", out)[0], 1)          # into itself
            code, text = self.run_cli(root, "--second-look", "--from", out, "--output-dir", again)
            self.assertEqual(code, 0, text)

            def read(directory, name):
                with open(os.path.join(directory, name), encoding="utf-8") as f:
                    return {r["id"]: r for r in map(json.loads, f)}
            before, after = read(out, "labels.jsonl"), read(again, "labels.jsonl")
            mayflower = [key for key, r in before.items() if r["dataset"] == "asqa"]
            tribe = next(key for key, r in before.items() if r["dataset"] == "qampari")
            # the background claim on Squanto now answers (the mock's second look takes everything)
            squanto = {c["text"]: c for c in after[mayflower[0]]["claims"]}["Squanto was a member of the Patuxet tribe."]
            self.assertEqual((squanto["first_look"]["hits"], squanto["second_look"]["hits"], squanto["label"]),
                             ([], [1], "1"))
            self.assertEqual([c["label"] for c in before[mayflower[0]]["claims"]], ["1", "3", "2", "insufficient"])
            self.assertEqual([c["label"] for c in after[mayflower[0]]["claims"]], ["1", "3", "1", "insufficient"])
            # nothing else is asked again: ask-points, variants and the fact gate stay as they were
            self.assertEqual({k: v for k, v in after[mayflower[0]].items() if k not in ("claims", "coverage")},
                             {k: v for k, v in before[mayflower[0]].items() if k not in ("claims", "coverage")})
            self.assertEqual([c["fact"] for c in after[mayflower[0]]["claims"]],
                             [c["fact"] for c in before[mayflower[0]]["claims"]])
            self.assertEqual(after[tribe], before[tribe])
            self.assertIn(tribe, read(again, "responses.jsonl"))
            # only the target the second look did not change comes along; --targets writes the others
            self.assertEqual(list(read(again, "targets.jsonl")), [tribe])
            self.assertEqual(read(again, "targets.jsonl")[tribe], read(out, "targets.jsonl")[tribe])
            with open(os.path.join(again, "second_look_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual((stats["all"]["gold"]["label_changes"], stats["all"]["records_to_rewrite"],
                              stats["run"]["targets_kept"]), ({"2->1": len(mayflower)}, len(mayflower), 1))
            self.assertIn(f"--targets --output-dir {again}", text)
            self.assertIn(f"已完成 {len(before)} 条，待处理 0 条",
                          self.run_cli(root, "--second-look", "--from", out, "--output-dir", again)[1])
            code, text = self.run_cli(root, "--targets", "--output-dir", again)
            self.assertEqual(code, 0, text)
            written = read(again, "targets.jsonl")
            self.assertEqual(len(written[mayflower[0]]["pool"]), len(read(out, "targets.jsonl")[mayflower[0]]["pool"]) + 1)
            # --only: the records an annotation sheet names
            ids = os.path.join(root, "ids.txt")
            with open(ids, "w") as f:
                f.write(tribe + "\n")
            code, text = self.run_cli(root, "--second-look", "--from", out, "--only", ids,
                                      "--output-dir", os.path.join(root, "only"))
            self.assertEqual(code, 0, text)
            self.assertEqual(list(read(os.path.join(root, "only"), "labels.jsonl")), [tribe])

    def test_responses_are_split_and_labelled_with_the_stored_ask_points(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            path = os.path.join(root, "align", "train", "data.jsonl")
            with open(path) as f:
                rows = [json.loads(line) for line in f]
            rows[0]["chosen"] = ("The Mayflower anchored at Provincetown Harbor on November 11, 1620 [1]. "
                                 "Squanto was a member of the Patuxet tribe [2][1]. Hope this helps!")
            rows[0]["rejected"] = ("The Mayflower anchored at Provincetown Harbor on November 21, 1620 [1]. "
                                   "The Pilgrims later founded Harvard.")
            with open(path, "w") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            self.assertEqual(self.run_cli(root, "--responses")[0], 1)       # no gold-side run yet
            self.assertEqual(self.run_cli(root)[0], 0)
            code, text = self.run_cli(root, "--responses")
            self.assertEqual(code, 0, text)
            with open(os.path.join(root, "out", "responses.jsonl"), encoding="utf-8") as f:
                record = json.loads(f.readline())
            chosen, rejected = record["chosen"], record["rejected"]
            self.assertEqual([(s["status"], s["citations"]) for s in chosen["sentences"]],
                             [("passed", [1]), ("passed", [2, 1]), ("non_content", [])])
            self.assertEqual([(c["cid"], c["label"], c["citations"], c["cited_support"]) for c in chosen["claims"]],
                             [("c0", "1", [1], True), ("c1", "2", [1, 2], True)])
            self.assertNotIn("[1]", chosen["claims"][0]["text"])
            self.assertEqual([(c["cid"], c["label"], c["cited_support"]) for c in rejected["claims"]],
                             [("r0", "3", False), ("r1", "insufficient", None)])
            self.assertEqual((chosen["coverage"]["behaviour"], rejected["coverage"]["behaviour"],
                              record["gold_behaviour"]), ("answer", "refuse", "answer"))
            with open(os.path.join(root, "out", "responses_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)["all"]
            self.assertEqual(stats["chosen"]["labels"], {"1": 1, "2": 1, "3": 0, "4": 0, "insufficient": 0})
            self.assertEqual((stats["chosen"]["cited_document_supports"], stats["rejected"]["cited_document_supports"]),
                             (1.0, 0.0))
            self.assertEqual(stats["rejected"]["conflict_types"], {"number": 1})
            code, text = self.run_cli(root, "--responses")                 # nothing left to do
            self.assertIn("已完成 1 题，待处理 0 题", text)

            # --relabel covers the response side as well
            record["chosen"]["claims"][0]["label"] = "4"
            with open(os.path.join(root, "out", "responses.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = asyncio.run(label.run(label.parse_args(
                    ["--relabel", "--output-dir", os.path.join(root, "out")])))
            self.assertEqual(code, 0)
            self.assertIn("responses.jsonl：1 题", out.getvalue())
            with open(os.path.join(root, "out", "responses.jsonl"), encoding="utf-8") as f:
                self.assertEqual(json.loads(f.readline())["chosen"]["claims"][0]["label"], "1")
            with open(os.path.join(root, "out", "responses_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual(stats["all"]["chosen"]["labels"]["1"], 1)
            self.assertIn("seconds", stats["run"])                          # the run's own figures stay

    def test_qampari_responses_are_read_as_lists(self):
        question = "Which place is named in the documents?"
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            with open(os.path.join(root, "align", "train", "data.jsonl"), "a") as f:
                f.write(json.dumps({"prompt": alce_prompt(question, self.DOCS),
                                    "chosen": "Provincetown Harbor [1], Patuxet [2][1].",
                                    "rejected": "The Pilgrims named a place in the documents after their ship [2]."}) + "\n")
            os.makedirs(os.path.join(root, "ours", "qampari"))
            with open(os.path.join(root, "ours", "qampari", "claims.jsonl"), "w") as f:
                f.write(json.dumps({"id": "p1", "split": "train", "question": question, "claims": [
                    {"text": "Provincetown Harbor is a place named in the documents.", "type": "factual", "flags": []}]}) + "\n")
            self.assertEqual(self.run_cli(root)[0], 0)
            code, text = self.run_cli(root, "--responses")
            self.assertEqual(code, 0, text)
            with open(os.path.join(root, "out", "responses.jsonl"), encoding="utf-8") as f:
                record = next(r for r in map(json.loads, f) if r["dataset"] == "qampari")
            chosen, rejected = record["chosen"], record["rejected"]
            # one unit per item, each with its own citations and a claim built from question + item
            self.assertEqual((chosen["form"], [(s["text"], s["citations"]) for s in chosen["sentences"]]),
                             ("list", [("Provincetown Harbor", [1]), ("Patuxet", [2, 1])]))
            self.assertEqual([(c["text"], c["citations"]) for c in chosen["claims"]],
                             [(f"Provincetown Harbor is an answer to: {question}", [1]),
                              (f"Patuxet is an answer to: {question}", [1, 2])])
            self.assertTrue(all(c["label"] in ("1", "2", "3", "4", "insufficient") for c in chosen["claims"]))
            # a sentence is not a list, even in a QAMPARI answer
            self.assertEqual((rejected["form"], len(rejected["sentences"])), ("prose", 1))
            with open(os.path.join(root, "out", "responses_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)["qampari"]
            self.assertEqual((stats["chosen"]["answers_written_as_list"], stats["rejected"]["answers_written_as_list"]),
                             (1, 0))

    def test_refusals_have_no_claims(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            path = os.path.join(root, "align", "train", "data.jsonl")
            with open(path) as f:
                rows = [json.loads(line) for line in f]
            rows[0]["rejected"] = "I apologize, but I couldn't find an answer to your question in the search results."
            with open(path, "w") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            self.run_cli(root)
            self.assertEqual(self.run_cli(root, "--responses")[0], 0)
            with open(os.path.join(root, "out", "responses.jsonl"), encoding="utf-8") as f:
                rejected = json.loads(f.readline())["rejected"]
            self.assertEqual((rejected["refusal"], rejected["claims"], rejected["coverage"]["behaviour"]),
                             (True, [], "refuse"))

    def test_relabel_rewrites_a_finished_run(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            self.run_cli(root)
            labels = os.path.join(root, "out", "labels.jsonl")
            with open(labels, encoding="utf-8") as f:
                record = json.loads(f.readline())
            record["claims"][0]["label"] = "4"                    # as if an older rule had written it
            with open(labels, "w", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = asyncio.run(label.run(label.parse_args(
                    ["--relabel", "--output-dir", os.path.join(root, "out")])))
            self.assertEqual(code, 0)
            self.assertIn("4                  1 ->      0", out.getvalue())
            self.assertNotIn("responses.jsonl", out.getvalue())            # no response-side run here
            with open(labels, encoding="utf-8") as f:
                self.assertEqual([c["label"] for c in json.loads(f.readline())["claims"]],
                                 ["1", "3", "2", "insufficient"])
            with open(labels + ".bak", encoding="utf-8") as f:
                self.assertEqual(json.loads(f.readline())["claims"][0]["label"], "4")
            with open(os.path.join(root, "out", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual(stats["asqa"]["labels"]["1"], 1)
            self.assertGreater(stats["run"]["llm_calls.answer_gate"], 0)   # the run's counters stay

    def test_reference_sub_questions_are_checked_against_the_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            with open(os.path.join(root, "asqa.jsonl"), "w") as f:
                f.write(json.dumps({"sample_id": "q1", "ambiguous_question": self.QUESTION, "qa_pairs": [
                    {"question": "When did the Mayflower anchor at Provincetown?",
                     "short_answers": ["11 November 1620", "November 11, 1620"]},
                    {"question": "When did the Mayflower anchor at Plymouth?",
                     "short_answers": ["December 16, 1620"]}],
                    "annotations": [{"long_answer": "It anchored twice."}]}) + "\n")
            code, _ = self.run_cli(root, "--set", f"paths.datasets.asqa={root}/asqa.jsonl")
            self.assertEqual(code, 0)
            with open(os.path.join(root, "out", "labels.jsonl"), encoding="utf-8") as f:
                reference = json.loads(f.readline())["reference"]
            # only the first sub-question can be answered from the two documents
            self.assertEqual((len(reference["points"]), reference["in_docs"]), (2, [True, False]))
            self.assertEqual((reference["recall"], reference["recall_in_docs"]), (1.0, 1.0))
            with open(os.path.join(root, "out", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)["asqa"]
            self.assertEqual((stats["reference_sub_questions"], stats["reference_sub_questions_in_docs"],
                              stats["questions_with_reference_in_docs"]), (2.0, 1.0, 1))
            # the kind of a question is only told by the readings step, which is off
            self.assertEqual((stats["question_kinds"], stats["questions_with_readings"]), ({"none": 1}, 0))
            self.assertEqual(stats["answer_gate_flip_rate_same_ask_point_count"], 0.0)


    def test_a_unit_error_fails_the_record_in_every_stage_two_step(self):
        """Stage 2 keeps no file of units: a unit that hits an error (say CUDA out of memory
        while it is checked) must fail its whole record, which then goes to the errors file
        and is labelled by the next run, instead of being saved without that sentence."""
        original = Pipeline._run_unit

        def first_unit_fails():
            calls = []

            async def run_unit(pipeline, unit):
                calls.append(unit.key)
                if len(calls) == 1:
                    raise RuntimeError("CUDA out of memory")
                return await original(pipeline, unit)
            return mock.patch.object(Pipeline, "_run_unit", run_unit)

        def read(path):
            if not os.path.exists(path):
                return []
            with open(path, encoding="utf-8") as f:
                return [json.loads(line) for line in f]

        def errored(record):
            return any(s.get("status") == "error" for side in [record, *record.values()] if isinstance(side, dict)
                       for s in side.get("sentences") or [])

        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            train, models = os.path.join(root, "train"), os.path.join(root, "models")
            self.assertEqual(self.run_cli(root, "--output-dir", train)[0], 0)
            docs = self.write_eval(root)        # after the training side, which leaves out evaluation questions
            self.write_generations(root, "ev", {"asqa": ["The Mayflower anchored at Provincetown Harbor on "
                                                         "November 11, 1620 [1]."],
                                                "qampari": ["Provincetown Harbor [1], Patuxet [2]."]}, docs)
            steps = [(train, "responses.jsonl", "responses_errors.jsonl", ("--responses",), 1),
                     (train, "targets.jsonl", "targets_errors.jsonl", ("--targets",), 1),
                     (os.path.join(models, "ev", "t0.5-s42"), "outputs.jsonl", "errors.jsonl",
                      ("--outputs", os.path.join(root, "trust"), "--from", os.path.join(root, "out"),
                       "--rows", "ev"), 2)]
            for folder, name, errors, extra, total in steps:
                output_dir = train if folder == train else models
                with first_unit_fails():
                    code, text = self.run_cli(root, "--output-dir", output_dir, *extra)
                self.assertEqual(code, 1, name)
                saved, failed = read(os.path.join(folder, name)), read(os.path.join(folder, errors))
                self.assertEqual((len(saved), len(failed)), (total - 1, 1), name)
                self.assertIn("CUDA out of memory", failed[0]["error"])
                self.assertNotIn(failed[0]["id"], {r["id"] for r in saved})
                code, text = self.run_cli(root, "--output-dir", output_dir, *extra)    # the rerun
                self.assertEqual(code, 0, name)
                saved = read(os.path.join(folder, name))
                self.assertEqual(len(saved), total, name)
                self.assertIn(failed[0]["id"], {r["id"] for r in saved})
                self.assertFalse(any(errored(r) for r in saved), name)
                self.assertEqual(read(os.path.join(folder, errors)), [], name)

    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."
    PLACE = "Which place is named in the documents?"

    def write_eval(self, root, *extra):
        """An evaluation-side run (--eval): an ASQA question, one stage 1 never decomposed, and
        a QAMPARI question; the generation items show the same documents."""
        docs = [{"title": title, "text": text, "answers_found": [0], "rec_score": 0.0} for title, text in self.DOCS]
        sets = {"asqa": [{"question": self.QUESTION, "answers": [["November 11, 1620"]], "docs": docs},
                         {"question": "Nobody decomposed this one?", "answers": [["x"]], "docs": docs}],
                "qampari": [{"question": self.PLACE, "answers": [["Provincetown Harbor"]], "docs": docs}]}
        for name, records in sets.items():
            with open(os.path.join(root, "eval", f"{name}_eval_top100_calibrated.json"), "w") as f:
                json.dump(records, f)
        os.makedirs(os.path.join(root, "ours", "qampari"), exist_ok=True)
        with open(os.path.join(root, "ours", "qampari", "claims.jsonl"), "w") as f:
            f.write(json.dumps({"id": "p1", "split": "train", "question": self.PLACE, "claims": [
                {"text": "Provincetown Harbor is a place named in the documents.", "type": "factual", "flags": []}]}) + "\n")
        code, text = self.run_cli(root, "--eval", "--per-dataset", "0", *extra)
        self.assertEqual(code, 0, text)
        return docs

    def write_generations(self, root, row, outputs, docs):
        """scripts/evaluation/trust_score.py's generation files of one row: {dataset: [output, ...]}."""
        folder = os.path.join(root, "trust", row, "t0.5-s42")
        os.makedirs(folder)
        questions = {"asqa": [self.QUESTION, "Nobody decomposed this one?"], "qampari": [self.PLACE]}
        for dataset, texts in outputs.items():
            with open(os.path.join(folder, f"{dataset}.json"), "w") as f:
                json.dump({"data": [{"eval_id": f"trust_score/{dataset}/{n}", "question": questions[dataset][n],
                                     "docs": docs, "output": text, "finish_reason": "stop"}
                                    for n, text in enumerate(texts)], "config": {}}, f)

    def test_model_outputs_are_read_like_trust_score_and_labelled_against_the_evaluation_side(self):
        gap = "No answer was found in the search results for: "
        listed = "Provincetown Harbor (uncertain) [1], Patuxet [2]."
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            docs = self.write_eval(root)
            self.write_generations(root, "ev", {
                "asqa": ["The Mayflower anchored at Provincetown Harbor on November 11, 1620 [1]. "
                         f"Squanto was a member of the Patuxet tribe (uncertain) [2]. {gap}{self.QUESTION}", "x [1]."],
                "qampari": [listed]}, docs)
            self.write_generations(root, "al", {"asqa": [f"{self.REFUSAL} {gap}Where?"], "qampari": [listed]}, docs)
            models = os.path.join(root, "models")
            args = ("--outputs", os.path.join(root, "trust"), "--from", os.path.join(root, "out"),
                    "--output-dir", models)
            self.assertEqual(self.run_cli(root, *args)[0], 1)                     # no --rows
            code, text = self.run_cli(root, *args, "--rows", "ev", "al")
            self.assertEqual(code, 0, text)
            self.assertIn("2 行共 4 条回答，已完成 0 条，待处理 4 条", text)
            self.assertIn("评测侧没有记录（第一阶段没有陈述）的题，不标：ev 1 条", text)

            def read(row):
                with open(os.path.join(models, row, "t0.5-s42", "outputs.jsonl"), encoding="utf-8") as f:
                    return {r["dataset"]: r for r in map(json.loads, f)}

            ev, al = read("ev"), read("al")
            answer = ev["asqa"]
            self.assertEqual((answer["refusal"], answer["behaviour"], answer["marked"], answer["eval"]["behaviour"]),
                             (False, "partial", True, "answer"))
            # the mark stays with its sentence, the gap sentence is not split into claims
            self.assertEqual([(s["citations"], s["marked"]) for s in answer["sentences"]], [([1], False), ([2], True)])
            self.assertEqual([(c["label"], c["marked"], c["citations"], c["cited_support"]) for c in answer["claims"]],
                             [("1", False, [1], True), ("2", True, [2], True)])
            self.assertNotIn("uncertain", " ".join(c["text"] for c in answer["claims"]))
            self.assertEqual(answer["gaps"], [{"point": self.QUESTION, "ask_point": 1, "documents_answer": True,
                                               "answered_here": True}])
            self.assertEqual(answer["gold_points"], [{"point": 1, "state": "covered", "gold": ["g0"], "given": ["g0"]}])
            refusal = al["asqa"]
            self.assertEqual((refusal["refusal"], refusal["behaviour"], refusal["claims"]), (True, "refuse", []))
            self.assertEqual(refusal["gaps"], [{"point": "Where?", "ask_point": 1, "documents_answer": True,
                                                "answered_here": False}])
            self.assertEqual(refusal["gold_points"][0]["given"], [])
            # a QAMPARI list: the mark stays with its item; the same answer is labelled once
            items = ev["qampari"]
            self.assertEqual((items["form"], [(s["text"], s["marked"]) for s in items["sentences"]]),
                             ("list", [("Provincetown Harbor", True), ("Patuxet", False)]))
            self.assertEqual([c["marked"] for c in items["claims"]], [True, False])
            self.assertEqual(al["qampari"]["claims"], items["claims"])

            with open(os.path.join(models, "ev", "t0.5-s42", "stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            asqa = stats["asqa"]
            self.assertEqual((asqa["outputs"], asqa["behaviour"], asqa["marked_answers"]), (1, {"partial": 1}, 1))
            self.assertEqual((asqa["vs_ours"]["answer_f1"], asqa["vs_ours"]["table"]),
                             (100.0, {"ours_answer__model_partial": 1}))
            self.assertEqual((asqa["claims"]["labels"]["2"], asqa["claims"]["unsupported"],
                              asqa["claims"]["answers_with_unsupported"], asqa["claims"]["cited_document_supports"]),
                             (1, 0.0, 0.0, 1.0))
            self.assertEqual((asqa["coverage"]["points_answered"], asqa["coverage"]["within_answered"]), (1.0, 1.0))
            self.assertEqual((asqa["marks"]["marked"]["2"], asqa["marks"]["unmarked"]["1"]), (1.0, 1.0))
            self.assertEqual((asqa["gaps"]["in_answers"], asqa["gaps"]["documents_answer"]), (1, 1))
            self.assertEqual((stats["run"]["no_eval_record"], stats["run"]["outputs_sharing_labels"]), (1, 1))
            with open(os.path.join(models, "al", "t0.5-s42", "stats.json"), encoding="utf-8") as f:
                cover = json.load(f)["asqa"]["coverage"]
            # a refusal counts 0 on the answerable side and is not on the answered one
            self.assertEqual((cover["points_answerable"], cover["within_answerable"], cover["points_answered"]),
                             (0.0, 0.0, None))

            code, text = self.run_cli(root, *args, "--rows", "ev", "al")         # nothing left to do
            self.assertIn("已完成 4 条，待处理 0 条", text)
            code, text = self.run_cli(root, *args, "--report")
            self.assertEqual(code, 0, text)
            self.assertIn("ev", text)
            with open(os.path.join(models, "report.json"), encoding="utf-8") as f:
                self.assertEqual(sorted(json.load(f)["rows"]), ["al", "ev"])

            # an answer generated with other documents than the evaluation side labelled
            docs[0] = {**docs[0], "text": "Another passage."}
            self.write_generations(root, "odd", {"qampari": [listed]}, docs)
            code, text = self.run_cli(root, *args, "--rows", "odd")
            self.assertEqual(code, 1)
            with open(os.path.join(models, "odd", "t0.5-s42", "errors.jsonl"), encoding="utf-8") as f:
                self.assertIn("文档", f.read())

    def test_top_up_labels_the_cut_off_claims_with_the_stored_ask_points(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            self.write_eval(root, "--set", "labeling.max_claims=2")
            out, full = os.path.join(root, "out"), os.path.join(root, "full")
            with open(os.path.join(out, "labels.jsonl"), encoding="utf-8") as f:
                before = {r["id"]: r for r in map(json.loads, f)}
            cut = before["trust_score/asqa/0"]
            self.assertEqual((len(cut["claims"]), cut["truncated_claims"]), (2, 2))
            self.assertEqual(self.run_cli(root, "--top-up", "--eval")[0], 1)                 # no --from
            code, text = self.run_cli(root, "--top-up", "--eval", "--from", out, "--output-dir", full)
            self.assertEqual(code, 0, text)
            self.assertIn("2 条记录，1 条的陈述被截断（共 2 条没标）", text)
            with open(os.path.join(full, "labels.jsonl"), encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
            self.assertEqual([r["id"] for r in records], ["trust_score/asqa/0"])
            record = records[0]
            self.assertEqual(record["claims"][:2], cut["claims"])                 # labelled before: untouched
            self.assertEqual(([c["cid"] for c in record["claims"]], [c["label"] for c in record["claims"]]),
                             (["g0", "g1", "g2", "g3"], ["1", "3", "2", "insufficient"]))
            self.assertEqual((record["ask_points"], record["variants"]), (cut["ask_points"], cut["variants"]))
            self.assertEqual((record["truncated_claims"], record["topped_up_claims"]), (0, 2))
            with open(os.path.join(out, "labels.jsonl"), encoding="utf-8") as f:
                self.assertEqual({r["id"]: r for r in map(json.loads, f)}, before)        # the run itself stays
            code, text = self.run_cli(root, "--top-up", "--eval", "--from", out, "--output-dir", full)
            self.assertIn("已完成 1 条，待补标 0 条", text)

            # stage 1 no longer gives the claims in the order they were labelled
            path = os.path.join(root, "ours", "asqa", "claims.jsonl")
            with open(path) as f:
                rows = [json.loads(line) for line in f]
            for row in rows:
                row["claims"] = row["claims"][::-1]
            with open(path, "w") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            other = os.path.join(root, "other")
            code, _ = self.run_cli(root, "--top-up", "--eval", "--from", out, "--output-dir", other)
            self.assertEqual(code, 1)
            with open(os.path.join(other, "errors.jsonl"), encoding="utf-8") as f:
                self.assertIn("不一样", f.read())


class ModelOutputsTest(unittest.TestCase):
    def test_fixed_forms_and_marks_are_read_off_the_text(self):
        from atomic.model_outputs import fixed_forms, strip_marks
        templates = load_config(None, [])["targets"]
        gap = "No answer was found in the search results for: "
        self.assertEqual(fixed_forms(f"A [1]. {gap}Who? {gap}Why is it so", templates),
                         {"body": "A [1].", "gaps": ["Who?", "Why is it so"], "after_gaps": False})
        self.assertEqual(fixed_forms(f"{templates['refusal']} {gap}When? It was 1620 [2].", templates),
                         {"body": templates["refusal"], "gaps": ["When?"], "after_gaps": True})
        self.assertEqual(fixed_forms("Paris [1].", templates), {"body": "Paris [1].", "gaps": [], "after_gaps": False})
        # positions in the text without markers: the mark sits at the end of its sentence
        self.assertEqual(strip_marks("A is B [1]. C is D (uncertain) [2][3].", "(uncertain)"),
                         ("A is B. C is D.", [(6, 1), (14, 2), (14, 3)], [14]))
        self.assertTrue(evidence.reads_as_refusal(templates["refusal"] + f" {gap}Who?",
                                                  "I apologize, but I couldn't find an answer", 85))
        self.assertFalse(evidence.reads_as_refusal("Paris [1].", "I apologize, but I couldn't find an answer", 85))


class ExportCsvTest(unittest.TestCase):
    def sample(self, sid, statuses):
        """A sample record whose i-th sentence has the given status."""
        units, claims = [], []
        for idx, status in enumerate(statuses):
            unit = {"idx": idx, "status": status, "text": f"Sentence {idx} of {sid}.", "rounds": 0}
            if status == "failed":
                unit.update(issues=["incomplete"],
                            unverified_claims=[{"text": "A rejected claim.", "type": "factual"}])
            else:
                if status == "warning":
                    unit["issues"] = ["not_self_contained"]
                claims.append({"id": len(claims), "text": f"Claim of sentence {idx}.", "type": "factual",
                               "sources": [idx],
                               "flags": ["not_self_contained"] if status == "warning" else []})
            units.append(unit)
        return {"id": sid, "dataset": "asqa", "split": "dev", "question": "= Who sang it?",
                "answer": " ".join(u["text"] for u in units), "status": "partial",
                "claims": claims, "units": units}

    def export(self, samples, *extra):
        with tempfile.TemporaryDirectory() as out:
            with open(os.path.join(out, "claims.jsonl"), "w", encoding="utf-8") as f:
                for sample in samples:
                    f.write(json.dumps(sample) + "\n")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                full, sampled = export_csv.main([out, "--data", os.path.join(FIXTURES, "asqa.json"), *extra])
            tables = []
            for path in (full, sampled):
                with open(path, "rb") as f:
                    self.assertEqual(f.read(3), b"\xef\xbb\xbf")       # Excel needs the BOM
                with open(path, encoding="utf-8-sig", newline="") as f:
                    rows = list(csv.reader(f))
                tables.append([dict(zip(rows[0], row)) for row in rows[1:]])
            return tables

    def test_one_row_per_sentence_with_its_claims(self):
        first = self.sample("q1#a0", ["passed", "warning", "failed"])
        first["claims"][0].update(sources=[0, 1], type="opinion")       # merged across two sentences
        second = self.sample("-123#a0", ["passed"])
        full, _ = self.export([second, first], "--sample", "2")
        self.assertEqual([(r["序号"], r["样本ID"], r["句序"], r["总句数"]) for r in full],
                         [("1", "'-123#a0", "1", "1"), ("2", "q1#a0", "1", "3"),
                          ("3", "q1#a0", "2", "3"), ("4", "q1#a0", "3", "3")])
        self.assertEqual(full[0]["问题"], "'= Who sang it?")             # not run as a formula
        self.assertEqual([r["状态"] for r in full], ["通过", "通过", "警告", "失败"])
        self.assertEqual(full[1]["拆分出的陈述"],
                         "1. Claim of sentence 0. [观点] [与第 2 句的陈述合并]")
        self.assertEqual(full[2]["拆分出的陈述"],
                         "1. Claim of sentence 0. [观点] [与第 1 句的陈述合并]\n"
                         "2. Claim of sentence 1. [未通过: 独立性]")
        self.assertEqual((full[2]["未通过的校验项"], full[2]["陈述数"]), ("独立性", "2"))
        self.assertEqual((full[3]["拆分出的陈述"], full[3]["未通过的校验项"]),
                         ("1. A rejected claim. [未验证]", "不完整"))
        # short answers come from the original dataset, by sample id
        self.assertEqual(full[1]["简答"], "1. Who originally sang Hallelujah? → Leonard Cohen / Cohen\n"
                                          "2. Who covered Hallelujah in 1991? → John Cale")
        self.assertEqual(full[0]["简答"], "")
        self.assertEqual({full[0][column] for column in export_csv.ANNOTATION}, {""})

    def test_sample_is_stratified_and_reproducible(self):
        samples = [self.sample(f"s{i:03d}#a0", ["passed"] * 8 + ["warning"] + (["failed"] if i % 4 == 0 else []))
                   for i in range(60)]
        full, sampled = self.export(samples, "--sample", "50", "--seed", "7")
        counts = collections.Counter(r["状态"] for r in sampled)
        self.assertEqual(counts, {"失败": 5, "警告": 10, "通过": 35})
        self.assertEqual(sampled, [r for r in full if r["序号"] in {s["序号"] for s in sampled}])
        _, again = self.export(samples, "--sample", "50", "--seed", "7")
        _, other = self.export(samples, "--sample", "50", "--seed", "8")
        self.assertEqual(again, sampled)
        self.assertNotEqual(other, sampled)
        # fewer failed rows than their share: take them all, fill up with passed ones
        few = [self.sample(f"s{i:03d}#a0", ["passed"] * 9 + (["failed"] if i == 0 else [])) for i in range(30)]
        _, sampled = self.export(few, "--sample", "40")
        self.assertEqual(collections.Counter(r["状态"] for r in sampled), {"失败": 1, "通过": 39})

    def test_sample_only_skips_the_full_table(self):
        samples = [self.sample(f"s{i}#a0", ["passed", "passed"]) for i in range(5)]
        with tempfile.TemporaryDirectory() as out:
            with open(os.path.join(out, "claims.jsonl"), "w", encoding="utf-8") as f:
                for sample in samples:
                    f.write(json.dumps(sample) + "\n")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                full, sampled = export_csv.main([out, "--sample", "4", "--sample-only", "--data",
                                                 os.path.join(FIXTURES, "asqa.json")])
            self.assertIsNone(full)
            self.assertEqual(sorted(os.listdir(out)), ["asqa_sample_4.csv", "claims.jsonl"])


class CitationTest(unittest.TestCase):
    def test_markers_are_removed_and_kept_per_sentence(self):
        clean, marks = strip_citations("A b [1][2]. C d.[3] E f [12].")
        self.assertEqual(clean, "A b. C d. E f.")
        self.assertEqual(marks, [(3, 1), (3, 2), (9, 3), (13, 12)])
        units = [{"idx": 0, "span": [0, 4]}, {"idx": 1, "span": [5, 9]}, {"idx": 2, "span": [10, 14]}]
        # a marker after the full stop still belongs to the sentence before it
        self.assertEqual(sentence_citations(units, marks), {0: [1, 2], 1: [3], 2: [12]})
        self.assertEqual(sentence_citations(units, [(0, 4)]), {0: [4], 1: [], 2: []})
        self.assertEqual(strip_citations("No markers [here]."), ("No markers [here].", []))

    def test_list_items_keep_their_own_citations(self):
        self.assertEqual(list_items("Cast Away [2], Big [4][1]."), [("Cast Away", [2]), ("Big", [4, 1])])
        # an item ends at its markers, so a comma inside a name does not split it
        self.assertEqual(list_items("William Marshal, 1st Earl of Pembroke [1], Sidney Herbert, 14th Earl [2]."),
                         [("William Marshal, 1st Earl of Pembroke", [1]), ("Sidney Herbert, 14th Earl", [2])])
        # without markers the commas are all there is; punctuation after the last marker stays
        self.assertEqual(list_items("A, B, and C."), [("A", []), ("B", []), ("C", [])])
        self.assertEqual(list_items("A [1], B."), [("A", [1]), ("B", [])])
        self.assertEqual(list_items("Up (2009 film [5])."), [("Up (2009 film)", [5])])
        self.assertEqual(list_items("Rock On [5]!."), [("Rock On!", [5])])
        self.assertEqual(list_items("V.I [1]."), [("V.I", [1])])
        # a response cut off inside the marker of its last item: that item stays whole
        self.assertEqual(list_items("Unforgiven [5], The Good, the Bad and the Ugly ["),
                         [("Unforgiven", [5]), ("The Good, the Bad and the Ugly", [])])
        # sentences are not a list: something other than a comma follows a citation
        self.assertEqual(list_items("He starred in Big [1]. He also made Cast Away [2]."), [])
        self.assertEqual(list_items("[1]."), [])


class TargetsTest(unittest.TestCase):
    TEMPLATES = {"hedge_mark": "(uncertain)", "gap_sentence": "No answer for: {point}", "refusal": "Sorry."}

    @staticmethod
    def claim(cid, text, label, docs=(), hits=(1,), **more):
        verdicts = [{"doc": doc, "support": True, "clear": clear} for doc, clear in docs]
        return {"cid": cid, "text": text, "label": label, "hits": list(hits), "fact": {"docs": verdicts}, **more}

    def test_writer_examples_keep_certain_and_uncertain_facts_apart(self):
        from atomic import prompts
        shots = prompts._WRITE_FEWSHOT
        for user, answer in zip(shots[::2], shots[1::2]):
            levels = {n: "4" if "(uncertain)" in line else "1"
                      for n, line in enumerate(user["content"].split("Facts:\n")[1].splitlines(), 1)}
            sentences = json.loads(answer["content"])["sentences"]
            for sentence in sentences:          # one level per sentence
                self.assertEqual(len({levels[n] for n in sentence["facts"]}), 1, sentence)
            # only an uncertain fact may be left out
            listed = {n for sentence in sentences for n in sentence["facts"]}
            self.assertEqual({levels[n] for n in set(levels) - listed} - {"4"}, set())

    def test_prose_pool_takes_writable_claims_of_gold_and_positive_response(self):
        gold = {"claims": [self.claim("g0", "Cohen wrote Hallelujah.", "4", [(2, False), (1, True)]),
                           self.claim("g1", "Cohen was born in Montreal.", "2", [(1, True)], hits=()),
                           self.claim("g2", "Cale wrote Hallelujah.", "3")]}
        response = {"chosen": {"claims": [self.claim("c0", "Cohen wrote 'Hallelujah'", "1", [(3, True)]),
                                          self.claim("c1", "Hallelujah came out in 1984.", "4", [(3, False)], hits=(2,)),
                                          self.claim("c2", "It sold well.", "insufficient")]},
                    "rejected": {"claims": [self.claim("r0", "Buckley covered Hallelujah.", "1", [(1, True)])]}}
        facts = targets.prose_facts(targets.sourced_claims(gold, response, ["gold", "chosen"]))
        # the same statement from two sources is one fact, certain when one of them is;
        # documents that support it clearly come first
        self.assertEqual([(f["text"], f["level"], f["docs"], f["origins"], f["hits"]) for f in facts],
                         [("Cohen wrote Hallelujah.", "1", [1, 2, 3], ["g0", "c0"], [1]),
                          ("Hallelujah came out in 1984.", "4", [3], ["c1"], [2])])
        pool = targets.number_facts(facts + [{"text": "x", "level": "1", "hits": [1], "docs": [], "origins": ["g9"]}], 2)
        self.assertEqual([(f["pid"], f["level"]) for f in pool], [("p0", "1"), ("p1", "1")])   # certain first
        # a refusal brings nothing, and the negative response only counts when asked for
        refused = {"chosen": {"refusal": True, "claims": []}, "rejected": response["rejected"]}
        self.assertEqual(len(targets.sourced_claims(gold, refused, ["chosen"])), 0)
        self.assertEqual(len(targets.sourced_claims(gold, refused, ["chosen", "rejected"])), 1)

    def test_list_pool_keeps_an_item_only_when_the_documents_support_all_a_source_says_about_it(self):
        gold = {"claims": [
            self.claim("g0", "Big stars Hanks.", "1", [(1, True)], answer="Big"),
            self.claim("g1", "Big was directed by Marshall.", "4", [(2, False)], answer="Big"),
            self.claim("g2", "Splash stars Hanks.", "1", [(1, True)], answer="Splash"),
            self.claim("g3", "Splash was directed by Marshall.", "insufficient", answer="Splash"),
            self.claim("g4", "A claim that names no item.", "1", [(1, True)]),
            # supported, but the answer gate saw no answer in one of the two conditions
            self.claim("g5", "Punchline stars Hanks.", "1", [(5, True)], answer="Punchline"),
            self.claim("g6", "Punchline was directed by Seltzer.", "2", [(5, True)], hits=(), answer="Punchline"),
            self.claim("g7", "Dragnet stars Hanks.", "2", [(5, True)], hits=(), answer="Dragnet")]}
        response = {"chosen": {"form": "list", "sentences": [{"idx": 0, "text": "big"}, {"idx": 1, "text": "Awakenings"}],
                               "claims": [self.claim("c0", "Big stars Hanks.", "1", [(3, True)], sources=[0]),
                                          self.claim("c1", "Awakenings was directed by Marshall.", "4", [(4, False)], sources=[1])]}}
        facts = targets.list_facts(targets.sourced_claims(gold, response, ["gold", "chosen"]))
        self.assertEqual([(f["text"], f["level"], f["docs"], f["origins"], f["hits"]) for f in facts],
                         [("Big", "1", [1, 2, 3], ["g0", "g1", "c0"], [1]),
                          ("Punchline", "1", [5], ["g5", "g6"], [1]),
                          ("Awakenings", "4", [4], ["c1"], [1])])

    def test_only_uncertain_facts_without_clear_support_or_doubted_by_the_check_are_marked(self):
        # a "4" whose support is clear is one only because the answer gate wavered
        gold = {"claims": [self.claim("g0", "A wavered.", "4", [(1, True)]),
                           self.claim("g1", "B is unclear.", "4", [(2, False)]),
                           self.claim("g2", "C wavered too.", "4", [(3, True)], hits=(2,))]}
        facts = targets.prose_facts(targets.sourced_claims(gold, {}, ["gold"]))
        self.assertEqual([f["support_clear"] for f in facts], [True, False, True])
        # a list item is clear when a source vouches for it with no "4" short of clear support
        items = targets.list_facts(targets.sourced_claims({"claims": [
            self.claim("g0", "X stars A.", "4", [(1, True)], answer="X"), self.claim("g1", "X is by B.", "1", [(1, True)], answer="X"),
            self.claim("g2", "Y stars A.", "4", [(2, False)], answer="Y"), self.claim("g3", "Y is by B.", "1", [(2, True)], answer="Y")]},
            {}, ["gold"]))
        self.assertEqual([(f["text"], f["level"], f["support_clear"]) for f in items], [("X", "4", True), ("Y", "4", False)])

        pool = targets.number_facts(facts)
        target = {"form": "prose", "ask_points": ["Q1?", "Q2?"], "readings": [], "chosen_refuses": False, "pool": pool,
                  "sentences": [targets._sentence(f["text"], [f], "fact", 3) for f in pool]}
        target["sentences"][2]["check"] = {"parts": 2, "unsupported": 1, "contradicted": 0, "unsplit": 0}  # doubted
        cfg = load_config()["targets"]
        self.assertFalse(cfg["mark_answer_flips"])
        done = targets.settle_behaviour(json.loads(json.dumps(target)), cfg)
        self.assertEqual(targets.render(done, cfg), "A wavered [1]. B is unclear (uncertain) [2]. C wavered too (uncertain) [3].")
        every = targets.settle_behaviour(json.loads(json.dumps(target)), {**cfg, "mark_answer_flips": True})
        self.assertEqual(targets.render(every, cfg).count("(uncertain)"), 3)
        # facts from before the pool kept it are marked as they were
        for fact in target["pool"]:
            del fact["support_clear"]
        self.assertEqual(targets.render(targets.settle_behaviour(target, cfg), cfg).count("(uncertain)"), 3)
        claims = {claim["cid"]: claim for claim in gold["claims"]}
        self.assertTrue(targets.fill_support(target, claims))
        self.assertEqual([f["support_clear"] for f in target["pool"]], [True, False, True])
        self.assertFalse(targets.fill_support({"pool": [{"origins": ["g9"]}]}, claims))

    def test_the_pool_keeps_every_statement_once(self):
        meaning = {"The tower was built in 1889.": 1, "The tower was built in the year 1889.": 1,
                   "The tower was built in 1889 in Paris.": 2, "The bridge was built in 1889.": 3,
                   "Paris hosted a fair.": 4}
        asked = []

        async def entails(premise, hypothesis):
            asked.append((premise, hypothesis))
            return meaning[premise] == meaning[hypothesis] or (meaning[premise], meaning[hypothesis]) == (2, 1)

        def fact(text, origin, level="4", hits=(1,), docs=(1,)):
            return {"text": text, "level": level, "hits": list(hits), "docs": list(docs), "origins": [origin]}

        def merged(*facts):
            kept = asyncio.run(targets.merge_same(list(facts), entails, 0.5))
            return [(f["text"], f["level"], f["origins"], f["hits"], f["docs"]) for f in kept]

        # the same thing in other words: one fact, with the documents and the level of both
        self.assertEqual(merged(fact("The tower was built in 1889.", "g0"),
                                fact("The tower was built in the year 1889.", "c0", "1", docs=(2,)),
                                fact("The bridge was built in 1889.", "c1"), fact("Paris hosted a fair.", "c2")),
                         [("The tower was built in 1889.", "1", ["g0", "c0"], [1], [1, 2]),
                          ("The bridge was built in 1889.", "4", ["c1"], [1], [1]),
                          ("Paris hosted a fair.", "4", ["c2"], [1], [1])])
        # too few words in common: the models are not asked
        self.assertFalse([pair for pair in asked if "Paris hosted a fair." in pair])
        # one says more: it stays, in either order, and takes over the ask-points of the other,
        # but not its documents (they need not support the rest of what it says)
        plain, more = "The tower was built in 1889.", "The tower was built in 1889 in Paris."
        self.assertEqual(merged(fact(plain, "g0", hits=(2,), docs=(3,)), fact(more, "c0")),
                         [(more, "4", ["c0"], [1, 2], [1])])
        self.assertEqual(merged(fact(more, "c0", "1"), fact(plain, "g0", hits=(2,), docs=(3,))),
                         [(more, "1", ["c0"], [1, 2], [1])])
        # a certain fact is not given up for an uncertain one that says more
        self.assertEqual([text for text, *_ in merged(fact(plain, "g0", "1"), fact(more, "c0"))], [plain, more])
        self.assertEqual([text for text, *_ in merged(fact(more, "c0"), fact(plain, "g0", "1"))], [more, plain])

    POOL = [{"pid": "p0", "text": "Cohen wrote Hallelujah.", "level": "1", "hits": [1], "docs": [1, 2], "origins": ["g0"]},
            {"pid": "p1", "text": "Hallelujah came out in 1984.", "level": "1", "hits": [1], "docs": [2], "origins": ["g1"]},
            {"pid": "p2", "text": "Cale covered Hallelujah in 1991.", "level": "4", "hits": [2], "docs": [3], "origins": ["c0"]}]

    def test_written_sentences_are_traced_to_facts_and_rendered(self):
        written = [{"text": "Cohen wrote Hallelujah, which came out in 1984 [7].", "facts": [1, 2, 2]},
                   {"text": "It was covered by Cale, and it came out in 1984.", "facts": [3, 2]},   # levels mixed
                   {"text": "Nothing to back this up.", "facts": [9]}, {"text": " ", "facts": [1]}]
        sentences, counts = targets.settle(written, self.POOL, 3)
        self.assertEqual([(s["text"], s["facts"], s["written_by"], s["hedged"], s["citations"]) for s in sentences],
                         [("Cohen wrote Hallelujah, which came out in 1984.", ["p0", "p1"], "model", False, [2]),
                          ("Cale covered Hallelujah in 1991.", ["p2"], "fact", True, [3])])
        self.assertEqual({name: n for name, n in counts.items() if n}, {"mixed": 1, "untraceable": 2})
        # what the model leaves out is stated in the words of the fact
        sentences, counts = targets.settle(written[:1], self.POOL, 3)
        self.assertEqual((sentences[-1]["text"], sentences[-1]["written_by"], counts["left_out"]),
                         ("Cale covered Hallelujah in 1991.", "fact", 1))

        target = {"form": "prose", "behaviour": "partial", "ask_points": ["Who wrote it?", "Who covered it?", "Why?"],
                  "unanswered": [3], "sentences": sentences}
        self.assertEqual(targets.render(target, self.TEMPLATES),
                         "Cohen wrote Hallelujah, which came out in 1984 [2]. "
                         "Cale covered Hallelujah in 1991 (uncertain) [3]. No answer for: Why?")
        self.assertEqual(targets.render(target, self.TEMPLATES, marks=False),
                         "Cohen wrote Hallelujah, which came out in 1984 [2]. Cale covered Hallelujah in 1991 [3].")
        items = [{"text": "Big", "hedged": False, "citations": [1, 2]}, {"text": "Awakenings", "hedged": True, "citations": [4]}]
        self.assertEqual(targets.render({**target, "form": "list", "behaviour": "answer", "unanswered": [],
                                         "sentences": items}, self.TEMPLATES),
                         "Big [1][2], Awakenings (uncertain) [4].")
        # a refusal names the ask-points only when there are several
        refusal = {**target, "behaviour": "refuse", "sentences": [], "unanswered": [1, 2], "ask_points": ["A?", "B?"]}
        self.assertEqual(targets.render(refusal, self.TEMPLATES), "Sorry. No answer for: A? No answer for: B?")
        self.assertEqual(targets.render({**refusal, "ask_points": ["A?"], "unanswered": [1]}, self.TEMPLATES), "Sorry.")

    def test_a_fact_the_model_did_not_list_is_not_repeated_when_a_sentence_says_it(self):
        async def entails(premise, hypothesis):
            return checks.content_tokens(hypothesis) <= checks.content_tokens(premise)

        written = [{"text": "Cohen wrote Hallelujah, which came out in 1984.", "facts": [1]},
                   {"text": "Cale covered Hallelujah in 1991.", "facts": [3]}]
        said = asyncio.run(targets.restated(written, self.POOL, entails))
        self.assertEqual(said, {"p1": 0})                  # only the facts listed nowhere are looked for
        sentences, counts = targets.settle(written, self.POOL, 3, said)
        self.assertEqual([(s["text"], s["facts"], s["also"], s["citations"]) for s in sentences],
                         [("Cohen wrote Hallelujah, which came out in 1984.", ["p0"], ["p1"], [1]),
                          ("Cale covered Hallelujah in 1991.", ["p2"], [], [3])])
        self.assertEqual((counts["restated"], counts["left_out"]), (1, 0))
        # a sentence marked uncertain does not stand in for a certain fact
        written = [{"text": "Cale covered Hallelujah, which came out in 1984, in 1991.", "facts": [3]},
                   {"text": "Cohen wrote Hallelujah.", "facts": [1]}]
        said = asyncio.run(targets.restated(written, self.POOL, entails))
        sentences, counts = targets.settle(written, self.POOL, 3, said)
        self.assertEqual((said, [s["text"] for s in sentences][-1], counts["restated"], counts["left_out"]),
                         ({"p1": 0}, "Hallelujah came out in 1984.", 0, 1))

    def test_behaviour_follows_the_ask_points_and_the_two_switches(self):
        certain, shaky = [{"level": "1"}], [{"level": "4"}]

        def decide(points, readings=(), refuses=False, pool=certain, **cfg):
            return targets.decide(points, list(readings), refuses, pool, cfg)

        self.assertEqual(decide(["covered", "uncertain"]), ("answer", []))
        self.assertEqual(decide(["covered", "unaddressed", "uncertain"]), ("partial", [2]))
        self.assertEqual(decide(["unaddressed", "no_evidence"]), ("refuse", [1, 2]))
        # the readings of one name are alternatives: one of them answered is an answer
        films = ["Batman (1989 film)", "Batman (1966 film)"]
        self.assertEqual(decide(["covered", "unaddressed"], films), ("partial", [2]))
        self.assertEqual(decide(["covered", "unaddressed"], films, readings_as_alternatives=True), ("answer", []))
        self.assertEqual(decide(["unaddressed", "unaddressed"], films, readings_as_alternatives=True), ("refuse", []))
        # ... but several things asked by the question itself are parts
        self.assertEqual(decide(["covered", "unaddressed"], [], readings_as_alternatives=True), ("partial", [2]))
        # the dataset refuses although there are facts to write
        for rule, pool, wanted in (("evidence", shaky, "answer"), ("certain", shaky, "refuse"),
                                   ("certain", certain, "answer"), ("follow", certain, "refuse")):
            self.assertEqual(decide(["covered"], refuses=True, pool=pool, when_dataset_refuses=rule)[0], wanted, rule)
        self.assertEqual(decide(["covered"], refuses=False, pool=shaky, when_dataset_refuses="follow")[0], "answer")

    def test_citations_are_a_small_cover_of_the_facts(self):
        def fact(*docs):
            return {"docs": list(docs)}
        self.assertEqual(targets.cite([fact(1, 2), fact(2), fact(3, 2)], 3), [2])
        self.assertEqual(targets.cite([fact(4), fact(1, 5), fact(5, 1)], 3), [1, 4])
        self.assertEqual(targets.cite([fact(4), fact(3), fact(2), fact(1)], 3), [2, 3, 4])    # no more than the limit
        self.assertEqual(targets.cite([fact()], 3), [])

    @staticmethod
    def checked(*sentences, behaviour="answer"):
        """The answer as the check labels it: per sentence (text, [(claim, label, supporting documents)])."""
        return {"sentences": [{"idx": idx, "text": text, "status": "passed"} for idx, (text, _) in enumerate(sentences)],
                "claims": [{"text": claim, "label": label, "sources": [idx], "fact": {"supporting_docs": list(docs)}}
                           for idx, (_, claims) in enumerate(sentences) for claim, label, docs in claims],
                "coverage": {"behaviour": behaviour}}

    def written_target(self, gold, written, *rounds, chosen=None):
        """The target a Writer makes of `gold` when its model writes `written` and the check
        labels the answer as `rounds` say, one labelling per round."""
        cfg = load_config()
        cfg["nli"]["backend"] = "mock"
        stats, seen, left = {}, [], list(rounds)

        class WriterLLM:
            async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
                assert name == "write_answer", name
                return {"sentences": written}

        async def label_response(pipeline, gates, record, side, labeling):
            seen.append(record[side])
            return left.pop(0)

        async def go():
            writer = targets.Writer(cfg, WriterLLM(), NLIService(cfg["nli"], stats), stats)
            original = targets.label_response
            targets.label_response = label_response
            try:
                return await writer.target(gold, {"chosen": chosen or {"refusal": True, "claims": []}})
            finally:
                targets.label_response = original

        target = asyncio.run(go())
        self.assertFalse(left)                              # every round was asked for
        return target, seen

    GOLD = {"id": "r1", "dataset": "asqa", "question": "Who wrote and who covered Hallelujah?",
            "ask_points": ["Who wrote Hallelujah?", "Who covered Hallelujah?", "Who produced Hallelujah?"]}

    def test_a_sentence_the_check_does_not_support_is_replaced_by_its_facts_and_checked_again(self):
        gold = {**self.GOLD, "claims": [self.claim("g0", "Cohen wrote Hallelujah.", "1", [(1, True)]),
                                        self.claim("g1", "Hallelujah came out in 1984.", "1", [(2, True)]),
                                        self.claim("g2", "Cale covered Hallelujah in 1991.", "4", [(3, False)], hits=(2,))]}
        written = [{"text": "Cohen wrote Hallelujah in 1984 in Montreal.", "facts": [1, 2]},
                   {"text": "Cale covered Hallelujah in 1991.", "facts": [3]}]
        cale = ("Cale covered Hallelujah in 1991.", [("Cale covered Hallelujah in 1991.", "2", [3])])
        first = self.checked(("Cohen wrote Hallelujah in 1984 in Montreal.",
                              [("Cohen wrote Hallelujah in 1984.", "1", [1, 2]),
                               ("Cohen wrote Hallelujah in Montreal.", "insufficient", [])]), cale)
        second = self.checked(("Cohen wrote Hallelujah.", [("Cohen wrote Hallelujah.", "1", [1])]),
                              ("Hallelujah came out in 1984.", [("Hallelujah came out in 1984.", "1", [2])]),
                              cale, behaviour="partial")
        target, seen = self.written_target(gold, written, first, second)
        # the check sees the answer with its citations and without the marks of the three
        # levels; the second round sees the facts that took the place of the sentence
        self.assertEqual(seen, ["Cohen wrote Hallelujah in 1984 in Montreal [1][2]. Cale covered Hallelujah in 1991 [3].",
                                "Cohen wrote Hallelujah [1]. Hallelujah came out in 1984 [2]. "
                                "Cale covered Hallelujah in 1991 [3]."])
        self.assertEqual((target["behaviour"], target["points"], target["unanswered"]),
                         ("partial", ["covered", "uncertain", "unaddressed"], [3]))
        self.assertEqual([(s["text"], s["written_by"], s["hedged"], s["citations"]) for s in target["sentences"]],
                         [("Cohen wrote Hallelujah.", "fact", False, [1]),
                          ("Hallelujah came out in 1984.", "fact", False, [2]),
                          ("Cale covered Hallelujah in 1991.", "model", True, [3])])
        # every sentence of the final answer carries what the last round found in it
        self.assertEqual([targets.verdict(s["check"]) for s in target["sentences"]], ["passed"] * 3)
        self.assertEqual((target["replaced"], target["audit"]["rounds"], target["audit"]["behaviour"],
                          [(c["label"], c["sentences"], c["supporting_docs"]) for c in target["audit"]["claims"]]),
                         ({"unsupported": 1}, 2, "partial", [("1", [0], [1]), ("1", [1], [2]), ("2", [2], [3])]))
        # what the model wrote and the check did not hold is kept, with the claims that had no support
        self.assertEqual([(s["text"], s["facts"], s["check"]["unsupported"], s["unsupported"])
                          for s in target["audit"]["replaced_sentences"]],
                         [("Cohen wrote Hallelujah in 1984 in Montreal.", ["p0", "p1"], 1,
                           ["Cohen wrote Hallelujah in Montreal."])])
        self.assertEqual(targets.render(target, load_config()["targets"]),
                         "Cohen wrote Hallelujah [1]. Hallelujah came out in 1984 [2]. "
                         "Cale covered Hallelujah in 1991 (uncertain) [3]. "
                         "No answer was found in the search results for: Who produced Hallelujah?")

    def test_the_check_gives_every_fact_a_verdict(self):
        self.assertEqual([targets.verdict(check) for check in (
            None, "unsupported", {"parts": 0, "unsupported": 0, "contradicted": 0, "unsplit": 1},
            {"parts": 2, "unsupported": 0, "contradicted": 0}, {"parts": 3, "unsupported": 1, "contradicted": 0},
            {"parts": 2, "unsupported": 2, "contradicted": 0}, {"parts": 1, "unsupported": 1, "contradicted": 0},
            {"parts": 3, "unsupported": 1, "contradicted": 1})],
            [None, None, None, "passed", "partial", "failed", "failed", "failed"])
        # what a verdict does to a certain and to an uncertain fact, under the three rules
        table = {(rule, outcome): (targets.after_check("1", outcome, rule), targets.after_check("4", outcome, rule))
                 for rule in ("graded", "strict", "keep") for outcome in ("passed", "partial", "failed", None)}
        self.assertEqual({key: value for key, value in table.items() if value != ("1", "4")},
                         {("graded", "partial"): ("4", "4"), ("graded", "failed"): ("4", None),
                          ("strict", "partial"): ("4", None), ("strict", "failed"): ("4", None)})

    def test_a_fact_the_check_does_not_hold_goes_down_and_the_answer_follows(self):
        gold = {**self.GOLD, "claims": [
            self.claim("g0", "Cohen wrote Hallelujah in Montreal.", "1", [(1, True)]),
            self.claim("g1", "Hallelujah came out in 1984 on Columbia.", "4", [(2, False)]),
            self.claim("g2", "Cale covered Hallelujah in 1991.", "4", [(3, False)], hits=(2,)),
            self.claim("g3", "Buckley covered Hallelujah in 1994.", "1", [(4, True)], hits=(2,)),
            self.claim("g4", "Hallelujah has many verses.", "1", [(5, True)], hits=(3,))]}
        texts = ["Cohen wrote Hallelujah in Montreal.", "Buckley covered Hallelujah in 1994.", "Hallelujah has many verses.",
                 "Hallelujah came out in 1984 on Columbia.", "Cale covered Hallelujah in 1991."]
        written = [{"text": text, "facts": [number]} for number, text in enumerate(texts, 1)]
        checked = self.checked(
            (texts[0], [("Cohen wrote Hallelujah.", "1", [1]), ("Hallelujah was written in Montreal.", "insufficient", [])]),
            (texts[1], [("Buckley covered Hallelujah.", "1", [4]), ("The cover came out in 1994.", "4", [2])]),
            (texts[2], [("Hallelujah has many verses.", "insufficient", [])]),
            (texts[3], [("Hallelujah came out in 1984.", "4", [2]), ("Hallelujah came out on Columbia.", "insufficient", [])]),
            (texts[4], [("Cale covered Hallelujah.", "3", []), ("The cover came out in 1991.", "1", [3])]))
        target, seen = self.written_target(gold, written, checked)      # facts word for word: one round
        state = [(s["text"], targets.verdict(s["check"]), s["hedged"], s["dropped"], s["citations"])
                 for s in target["sentences"]]
        self.assertEqual(state, [
            (texts[0], "partial", True, False, [1]),        # certain, a part without support: uncertain
            # every part has support, one of them only in a document the sentence did not cite
            (texts[1], "passed", False, False, [2, 4]),
            (texts[2], "failed", True, False, [5]),         # certain, nothing has support: one level down
            (texts[3], "partial", True, False, [2]),        # uncertain already: stays
            (texts[4], "failed", True, True, [3])])         # uncertain, a part contradicted: left out
        self.assertEqual([(f["level"], f["final"]) for f in target["pool"]],
                         [("1", "4"), ("1", "1"), ("1", "4"), ("4", "4"), ("4", None)])
        self.assertEqual((target["points"], target["behaviour"], target["replaced"]),
                         (["uncertain", "covered", "uncertain"], "answer", {"recited": 1}))
        cfg = load_config()["targets"]
        self.assertEqual(targets.render(target, cfg),
                         "Cohen wrote Hallelujah in Montreal (uncertain) [1]. Buckley covered Hallelujah in 1994 [2][4]. "
                         "Hallelujah has many verses (uncertain) [5]. Hallelujah came out in 1984 on Columbia (uncertain) [2].")
        figures = targets.summarize([{**target, "dataset": "asqa", "given": {"chosen": ["p0", "p4"], "rejected": []},
                                      "refused": {"chosen": False, "rejected": True},
                                      "target": targets.render(target, cfg)}])["asqa"]
        self.assertEqual(figures["facts_checked"], {
            "certain": {"passed": 1, "partial": 1, "failed": 1, "unchecked": 0},
            "uncertain": {"passed": 0, "partial": 1, "failed": 1, "unchecked": 0}})
        self.assertEqual(figures["after_check"], {
            "made_uncertain": 2, "left_out": 1, "records_losing_a_fact": 1, "records_left_without_facts": 0,
            "sentences_with_an_uncited_claim": 0})
        # the fact that was left out no longer counts as something a response could give
        self.assertEqual((figures["facts"], figures["sentences"], figures["pooled_coverage"]["chosen"]["all_records"]),
                         (4, 4, 0.25))

        # the rule is applied from what the record keeps, without a model
        strict = targets.settle_behaviour(json.loads(json.dumps(target)), {**cfg, "when_check_fails": "strict"})
        self.assertEqual(([f["final"] for f in strict["pool"]], strict["points"], strict["behaviour"], strict["unanswered"]),
                         (["4", "1", "4", None, None], ["uncertain", "covered", "uncertain"], "answer", []))
        kept = targets.settle_behaviour(json.loads(json.dumps(target)), {**cfg, "when_check_fails": "keep"})
        self.assertEqual(([f["final"] for f in kept["pool"]], [s["dropped"] for s in kept["sentences"]],
                          [s["hedged"] for s in kept["sentences"]]),
                         (["1", "1", "1", "4", "4"], [False] * 5, [False, False, False, True, True]))

    def test_an_answer_whose_only_facts_fail_the_check_becomes_a_refusal(self):
        gold = {**self.GOLD, "ask_points": ["Who wrote Hallelujah?"],
                "claims": [self.claim("g0", "Cale wrote Hallelujah in 1991.", "4", [(3, False)])]}
        written = [{"text": "Cale wrote Hallelujah in 1991.", "facts": [1]}]
        checked = self.checked(("Cale wrote Hallelujah in 1991.", [("Cale wrote Hallelujah.", "insufficient", []),
                                                                   ("Hallelujah was written in 1991.", "insufficient", [])]))
        target, seen = self.written_target(gold, written, checked, chosen={"refusal": False, "claims": []})
        self.assertEqual((target["points"], target["behaviour"], target["evidence_behaviour"],
                          [s["dropped"] for s in target["sentences"]]), (["unaddressed"], "refuse", "refuse", [True]))
        self.assertEqual(targets.render(target, load_config()["targets"]), load_config()["targets"]["refusal"])
        figures = targets.summarize([{**target, "dataset": "asqa", "given": {"chosen": [], "rejected": []},
                                      "refused": {"chosen": False, "rejected": True}, "target": ""}])["asqa"]
        self.assertEqual((figures["records_with_facts"], figures["after_check"]["records_left_without_facts"],
                          figures["vs_positive_response"]["dataset_answers__ours_refuse"]), (0, 1, 1))

    def test_pooled_coverage_counts_the_facts_a_response_gives(self):
        async def entails(premise, hypothesis):
            return checks.content_tokens(hypothesis) <= checks.content_tokens(premise)

        side = {"text": "Hallelujah came out in 1984 [2].", "claims": [{"cid": "c0"}]}
        given = asyncio.run(targets.given_by(side, self.POOL, "prose", entails))
        self.assertEqual(given, ["p1", "p2"])              # p1 is entailed by the text, p2 is its own claim
        self.assertEqual(asyncio.run(targets.given_by({"refusal": True, "text": "Sorry."}, self.POOL, "prose", entails)), [])
        items = [{"pid": "p0", "text": "Big", "origins": ["g0"]}, {"pid": "p1", "text": "Splash", "origins": ["g1"]}]
        listed = {"text": "Awakenings [1], Big [2].", "claims": [{"cid": "r0"}, {"cid": "r1"}]}
        self.assertEqual(asyncio.run(targets.given_by(listed, items, "list", entails)), ["p0"])


class ExportAnnotationTest(unittest.TestCase):
    FACTS = {"1": "supported", "2": "supported", "4": "supported", "3": "contradicted",
             "insufficient": "insufficient"}

    def record(self, number, labels):
        claims = []
        for n, wanted in enumerate(labels):
            supported = self.FACTS[wanted] == "supported"
            fact = {"docs": [{"doc": 1, "support": supported, "clear": supported and wanted != "4"},
                             {"doc": 2, "support": False, "clear": False, "contradicts": wanted == "3"}]}
            claims.append({"cid": f"g{n}", "text": f"Claim {n} of question {number}.", "label": "stale",
                           "hits": [] if wanted == "2" else [1], "flipped": False, "fact": fact})
        return {"id": f"align/train/{number}", "dataset": "asqa", "question": f"= Question {number}?",
                "ask_points": [f"Question {number}?"], "claims": claims, "coverage": {},
                "docs": [{"idx": 1, "title": "T1", "text": "text one"},
                         {"idx": 2, "title": "T2", "text": "text two"}]}

    def run_script(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = export_annotation.main(list(argv))
        return code, out.getvalue() + err.getvalue()

    def test_reading_splits_are_exported_and_counted(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "labels.jsonl"), "w", encoding="utf-8") as f:
                for number in range(5):
                    record = self.record(number, ["1"])
                    if number < 3:                              # question 1 is a second record of question 0
                        record.update(expression="Batman", readings=["Batman (1989 film)", "Batman (1966 film)"],
                                      ask_points=["Who played the Joker in the 1989 film?", "... in the 1966 film?"],
                                      question="Who played the Joker in Batman?" if number < 2 else "= Another?")
                    f.write(json.dumps(record) + "\n")
            sheets = os.path.join(root, "sheets")
            code, text = self.run_script(root, "--readings", "--out-dir", sheets)
            self.assertEqual(code, 0, text)
            path = os.path.join(sheets, "readings.csv")
            with open(path, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            # only the questions that were split, the same question with the same split once
            self.assertEqual(sorted(row["问题"] for row in rows), ["'= Another?", "Who played the Joker in Batman?"])
            self.assertEqual((rows[0]["有歧义的名称"], rows[0]["拆出的对象"], rows[0]["文档1"]),
                             ("Batman", "1. Batman (1989 film)\n2. Batman (1966 film)", "[1] T1\ntext one"))
            self.assertEqual(self.run_script(root, "--readings", "--out-dir", sheets)[0], 1)    # not overwritten
            self.assertEqual(self.run_script("--score", sheets)[0], 1)                          # nothing filled in
            rows[0][export_annotation.SPLIT], rows[1][export_annotation.SPLIT] = "不该拆", "合理"
            with open(path, "w", encoding="gbk", newline="") as f:      # as a Chinese Excel saves it
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            code, text = self.run_script("--score", sheets)
            self.assertEqual(code, 0, text)
            self.assertIn("已标注 2 道题  合理 1  不该拆 1  拆错了 0  （合理占 50.0%）", text)
            with open(os.path.join(sheets, "readings_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual((report["summary"]["all"]["no_split"], len(report["rows"])), (1, 2))

    def test_blind_sheet_and_score(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "labels.jsonl"), "w", encoding="utf-8") as f:
                for number in range(8):
                    f.write(json.dumps(self.record(number, ["1", "2", "3", "4", "insufficient", "insufficient"])) + "\n")
            sheets = os.path.join(root, "sheets")
            code, text = self.run_script(root, "--out-dir", sheets, "--per-dataset", "20", "--per-question", "3")
            self.assertEqual(code, 0, text)
            path = os.path.join(sheets, "asqa_annotate.csv")
            with open(path, encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            with open(os.path.join(sheets, "key.jsonl"), encoding="utf-8") as f:
                key = {entry["row"]: entry for entry in map(json.loads, f)}
            # 20 claims, four per label (stored labels are recomputed), at most three per question
            self.assertEqual(collections.Counter(e["label"] for e in key.values()),
                             {label: 4 for label in ("1", "2", "3", "4", "insufficient")})
            self.assertLessEqual(max(collections.Counter(e["id"] for e in key.values()).values()), 3)
            # nothing the pipeline concluded is in the sheet, and its cells cannot run as formulas
            self.assertEqual(list(rows[0])[:4], ["编号", "问题", "问点", "陈述"])
            self.assertNotIn("label", " ".join(rows[0]).lower())
            self.assertTrue(all(row[export_annotation.FACT] == "" for row in rows))
            self.assertTrue(rows[0]["问题"].startswith("'= Question"))
            self.assertEqual(rows[0]["文档2"], "[2] T2\ntext two")
            questions = [row["问题"] for row in rows]                 # rows of a question are adjacent
            self.assertEqual(len([1 for a, b in zip(questions, questions[1:]) if a != b]) + 1, len(set(questions)))

            # a sheet that may hold annotations is not overwritten
            code, text = self.run_script(root, "--out-dir", sheets)
            self.assertEqual(code, 1)
            self.assertIn("不会覆盖", text)
            self.assertEqual(self.run_script("--score", sheets)[0], 1)          # nothing filled in yet

            # annotate as the pipeline did, except one "1" claim the human finds unsupported
            words = {"supported": "支持", "contradicted": "矛盾", "insufficient": "不足"}
            wrong = next(row for row, entry in key.items() if entry["label"] == "1")
            for row in rows:
                entry = key[row["编号"]]
                row[export_annotation.FACT] = "不足" if row["编号"] == wrong else words[entry["fact"]]
                row[export_annotation.ANSWER] = "是" if entry["hits"] else "否"
                if row[export_annotation.POINTS] == "":
                    row[export_annotation.POINTS] = "是"
            rows[-1][export_annotation.FACT] = ""                              # not annotated yet
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            code, text = self.run_script("--score", sheets)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "score.json"), encoding="utf-8") as f:
                report = json.load(f)["asqa"]
            with open(path, encoding="utf-8-sig") as f:              # Chinese Excel saves "CSV" as GBK
                saved = f.read()
            with open(path, "w", encoding="gbk") as f:
                f.write(saved)
            self.assertEqual(self.run_script("--score", sheets)[0], 0)
            with open(os.path.join(sheets, "score.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["asqa"], report)
            self.assertEqual((report["annotated"], report["fact_gate"]["accuracy"]), (19, round(18 / 19, 4)))
            self.assertEqual(report["fact_gate"]["pipeline_vs_human"]["supported"]["insufficient"], 1)
            self.assertEqual(report["answer_gate"]["accuracy"], 1.0)
            self.assertEqual(report["label_agreement"]["1"], {"n": 4, "agree": 0.75})
            self.assertEqual(report["ask_points"]["reasonable"], 1.0)
            self.assertIn("label_agreement_weighted", report)
            self.assertEqual((report["fact_gate"]["support_precision"], report["fact_gate"]["support_recall"]),
                             (round(11 / 12, 4), 1.0))            # 12 judged, one of them wrongly
            self.assertEqual((report["answer_gate"]["hit_precision"], report["answer_gate"]["hit_recall"]), (1.0, 1.0))
            # the same figures weighted back to the run, with intervals; every "4" here is one
            # whose support is unclear
            gates = report["weighted_gates"]
            self.assertEqual((gates["support_recall"]["value"], gates["hit_precision"]["value"]), (1.0, 1.0))
            low, high = gates["support_precision"]["interval"]
            self.assertTrue(low <= gates["support_precision"]["value"] < 1.0 and high <= 1.0)
            self.assertEqual(list(report["label_4_by_cause"]), ["fact"])
            self.assertEqual(report["label_4_by_cause"]["fact"]["agree"], 1.0)

            # the same annotations score a later run of the pipeline: here one in which the
            # answer gate no longer accepts anything
            later = os.path.join(root, "later")
            os.makedirs(later)
            with open(os.path.join(root, "labels.jsonl"), encoding="utf-8") as f:
                records = [json.loads(line) for line in f]
            for record in records:
                for claim in record["claims"]:
                    claim["hits"] = []
            with open(os.path.join(later, "labels.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(record) + "\n" for record in records)
            code, text = self.run_script("--score", sheets, "--run", later)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "score.later.json"), encoding="utf-8") as f:
                rescored = json.load(f)["asqa"]
            self.assertEqual((rescored["annotated"], rescored["answer_gate"]["hit_recall"]), (19, 0.0))
            self.assertEqual(rescored["label_agreement"]["1"]["n"], 0)          # every supported claim is "2" now
            with open(os.path.join(sheets, "key.jsonl"), encoding="utf-8") as f:   # the key itself is untouched
                self.assertEqual({e["row"]: e for e in map(json.loads, f)}, key)

    @staticmethod
    def write_jsonl(path, rows):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)

    @staticmethod
    def read_sheet(path):
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def save_sheet(path, rows):
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_second_round_draws_both_sides_one_record_per_question(self):
        labels = ["1", "2", "3", "4", "insufficient"]
        with tempfile.TemporaryDirectory() as root:
            run, sheets = os.path.join(root, "run"), os.path.join(root, "sheets")
            records, responses = [], []
            for number in range(10):
                for copy in range(2):                   # the same question with other documents
                    record = self.record(number, labels)
                    record["id"] = f"align/train/{number}{copy}"
                    records.append(record)
                    side = [dict(claim, cid=f"c{n}", text=f"Response claim {n} of {record['id']}.")
                            for n, claim in enumerate(self.record(number, labels)["claims"])]
                    responses.append({"id": record["id"], "dataset": "asqa", "question": record["question"],
                                      "ask_points": record["ask_points"],
                                      "chosen": {"text": "A.", "claims": side[:3]},
                                      "rejected": {"text": "B.", "claims": side[3:]}})
            self.write_jsonl(os.path.join(run, "labels.jsonl"), records)
            self.write_jsonl(os.path.join(run, "responses.jsonl"), responses)
            self.write_jsonl(os.path.join(root, "pilot", "labels.jsonl"), [self.record(0, ["1"])])
            os.makedirs(os.path.join(root, "empty"))
            self.assertEqual(self.run_script(run, "--responses", "--avoid", os.path.join(root, "empty"),
                                             "--out-dir", sheets)[0], 1)    # nothing to avoid there: a typo
            code, text = self.run_script(run, "--responses", "--per-dataset", "20", "--second", "6",
                                         "--avoid", os.path.join(root, "pilot"), "--out-dir", sheets)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "key.jsonl"), encoding="utf-8") as f:
                key = {entry["row"]: entry for entry in map(json.loads, f)}
            # two claims from every side and label; the questions tuned on are left out
            self.assertEqual(collections.Counter(e["stratum"] for e in key.values()),
                             {f"{side}:{label}": 2 for side in ("gold", "response") for label in labels})
            self.assertNotIn("= Question 0?", {e["question"] for e in key.values()})
            self.assertTrue({e["source"] for e in key.values() if e["stratum"].startswith("response")}
                            <= {"chosen", "rejected"})
            # one record (one set of documents) per question, at most four claims
            records_of = collections.defaultdict(set)
            for entry in key.values():
                records_of[entry["question"]].add(entry["id"])
            self.assertEqual({len(ids) for ids in records_of.values()}, {1})
            self.assertLessEqual(max(collections.Counter(e["question"] for e in key.values()).values()), 4)
            with open(os.path.join(sheets, "sampling.json"), encoding="utf-8") as f:
                population = json.load(f)["datasets"]["asqa"]["population"]
            self.assertEqual((population["gold:1"], population["response:1"]), (20, 20))

            # the second annotator gets whole questions, the same rows
            rows = self.read_sheet(os.path.join(sheets, "asqa_annotate.csv"))
            second = self.read_sheet(os.path.join(sheets, "second", "asqa_annotate.csv"))
            self.assertGreaterEqual(len(second), 6)
            asked = {row["问题"] for row in second}
            self.assertEqual([row for row in rows if row["问题"] in asked], second)

            # annotate as the pipeline did; the second annotator disagrees on one fact
            words = {"supported": "支持", "contradicted": "矛盾", "insufficient": "不足"}
            for sheet in (rows, second):
                for row in sheet:
                    entry = key[row["编号"]]
                    row[export_annotation.FACT] = words[entry["fact"]]
                    row[export_annotation.ANSWER] = "是" if entry["hits"] else "否"
            second[0][export_annotation.FACT] = "矛盾" if second[0][export_annotation.FACT] != "矛盾" else "支持"
            self.save_sheet(os.path.join(sheets, "asqa_annotate.csv"), rows)
            self.save_sheet(os.path.join(sheets, "second", "asqa_annotate.csv"), second)
            code, text = self.run_script("--score", sheets)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "score.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["asqa"]["label_agreement_weighted"], 1.0)
            self.assertEqual({figure["value"] for figure in report["asqa"]["weighted_gates"].values()}, {1.0})
            self.assertEqual(report["all"]["weighted_gates"]["fact_accuracy"], {"value": 1.0, "interval": [1.0, 1.0]})
            self.assertIn("weighted_gates", report["asqa"]["by_source"]["response"])
            self.assertEqual({group: part["annotated"] for group, part in report["asqa"]["by_source"].items()},
                             {"gold": 10, "response": 10})
            fact = report["inter_annotator"]["fact"]
            self.assertEqual((fact["n"], fact["agree"]), (len(second), round((len(second) - 1) / len(second), 4)))
            self.assertIn("两位标注者", text)
            # the same sheets score another run, the response-side claims included
            code, text = self.run_script("--score", sheets, "--run", run)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "score.run.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["asqa"]["annotated"], 20)

    def test_task_six_draws_background_claims_and_scores_the_second_look(self):
        with tempfile.TemporaryDirectory() as root:
            run, sheets, looked = (os.path.join(root, name) for name in ("run", "sheets", "looked"))
            records, responses = [], []
            for number in range(12):
                for copy in range(2):                   # the same question with other documents
                    record = self.record(number, ["1", "2", "2", "2", "insufficient"])
                    record.update(id=f"align/train/{number}{copy}", dataset="eli5" if number % 2 else "asqa")
                    records.append(record)
                    side = [dict(claim, cid=f"c{n}", text=f"Response claim {n} of {record['id']}.")
                            for n, claim in enumerate(self.record(number, ["2", "2", "1"])["claims"])]
                    responses.append({"id": record["id"], "dataset": record["dataset"], "question": record["question"],
                                      "ask_points": record["ask_points"], "chosen": {"text": "A.", "claims": side},
                                      "rejected": {"text": "B.", "claims": side}})
            self.write_jsonl(os.path.join(run, "labels.jsonl"), records)
            self.write_jsonl(os.path.join(run, "responses.jsonl"), responses)
            self.write_jsonl(os.path.join(root, "pilot", "labels.jsonl"), [self.record(0, ["1"])])
            code, text = self.run_script(run, "--second-look", "--per-dataset", "8", "--per-question", "2",
                                         "--avoid", os.path.join(root, "pilot"), "--out-dir", sheets)
            self.assertEqual(code, 0, text)
            self.assertEqual(self.run_script(run, "--second-look", "--out-dir", sheets)[0], 1)   # not overwritten
            key = {entry["row"]: entry for entry in self.read_jsonl(os.path.join(sheets, export_annotation.LOOK_KEY))}
            # claims labelled 2 only, evenly from the gold side and the positive response, per dataset
            self.assertEqual({entry["label"] for entry in key.values()}, {"2"})
            self.assertEqual(collections.Counter((e["dataset"], e["stratum"]) for e in key.values()),
                             {(d, s): 4 for d in ("asqa", "eli5") for s in ("gold", "chosen")})
            self.assertNotIn("= Question 0?", {e["question"] for e in key.values()})
            records_of = collections.defaultdict(set)
            for entry in key.values():
                records_of[entry["question"]].add(entry["id"])
            self.assertEqual({len(ids) for ids in records_of.values()}, {1})
            self.assertLessEqual(max(collections.Counter(e["question"] for e in key.values()).values()), 2)
            with open(os.path.join(sheets, export_annotation.LOOK_SAMPLING), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["datasets"]["asqa"]["population"], {"gold": 36, "chosen": 24})
            rows = self.read_sheet(os.path.join(sheets, export_annotation.LOOK_SHEET))
            self.assertEqual(list(rows[0])[:5], ["编号", "问题", "陈述", export_annotation.ANSWER, export_annotation.NOTE])
            self.assertEqual(rows[0]["文档1"], "[1] T1\ntext one")
            self.assertEqual(self.run_script("--score", sheets)[0], 1)                          # nothing filled in
            # the annotator says a gold claim answers, a response claim does not
            for row in rows:
                row[export_annotation.ANSWER] = "是" if key[row["编号"]]["source"] == "gold" else "否"
            self.save_sheet(os.path.join(sheets, export_annotation.LOOK_SHEET), rows)
            code, text = self.run_script("--score", sheets)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "second_look_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["asqa"]["weighted"]["human_yes"]["value"], 0.6)           # 36 of 60, weighted
            self.assertEqual(report["all"]["counts"], {"human_yes": 8})
            # a second-look run that finds every gold claim and one response claim
            gold_side = {r["id"]: r for r in records}
            response_side = {r["id"]: r for r in responses}
            extra = next(e for e in key.values() if e["source"] == "chosen")
            for entry in key.values():
                part = gold_side[entry["id"]] if entry["source"] == "gold" else response_side[entry["id"]]["chosen"]
                claim = next(c for c in part["claims"] if c["cid"] == entry["cid"])
                hits = [1] if entry["source"] == "gold" or entry is extra else []
                claim["second_look"] = {"hits": hits, "reason": "why", "variant_hits": [None, None]}
            self.write_jsonl(os.path.join(looked, "labels.jsonl"), gold_side.values())
            self.write_jsonl(os.path.join(looked, "responses.jsonl"), response_side.values())
            code, text = self.run_script("--score", sheets, "--run", looked)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "second_look_score.looked.json"), encoding="utf-8") as f:
                report = json.load(f)
            figures = report["all"]["weighted"]
            self.assertEqual((figures["recall"]["value"], report["all"]["counts"]),
                             (1.0, {"human_yes": 8, "look_hit": 9, "both": 8}))
            self.assertLess(figures["precision"]["value"], 1.0)
            self.assertEqual([(d["row"], d["human"], d["second_look"], d["reason"]) for d in report["disagreements"]],
                             [(extra["row"], False, True, "why")])

    def test_another_run_is_scored_with_the_strata_the_sheet_was_drawn_from(self):
        with tempfile.TemporaryDirectory() as root:
            run = os.path.join(root, "run")
            record = self.record(0, ["2"])
            record["claims"][0].update(label="2", hits=[1])            # the later run finds it answering
            self.write_jsonl(os.path.join(run, "labels.jsonl"), [record])
            entry = {"row": "asqa-001", "dataset": "asqa", "id": record["id"], "cid": "g0",
                     "claim": record["claims"][0]["text"], "label": "2", "hits": []}
            fresh = export_annotation.key_from_run([entry], run)
            self.assertEqual((fresh[0]["label"], fresh[0]["hits"], fresh[0]["stratum"]), ("1", [1], "2"))

    @staticmethod
    def read_jsonl(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def target(self, record_id, number, refuses, ours, levels, dataset="asqa"):
        pool = [{"pid": f"p{n}", "text": f"Fact {n}.", "level": level, "final": level, "hits": [1]}
                for n, level in enumerate(levels)]
        return {"id": record_id, "dataset": dataset, "question": f"Question {number}?", "chosen_refuses": refuses,
                "evidence_behaviour": ours, "behaviour": ours, "pool": pool,
                "target": "Sorry." if ours == "refuse" else f"Answer {number} [1]."}

    def test_records_sheet_is_drawn_per_cell_and_scores_every_rule(self):
        quotas = {"asqa": {"dataset_refuses/ours_answer": 2, "dataset_answers/ours_refuse": 1,
                           "both_answer": 1, "both_refuse": 1},
                  "eli5": {"dataset_refuses/ours_answer/certain": 1, "dataset_refuses/ours_answer/uncertain_only": 1}}
        cases = [   # id, question, dataset refuses, the evidence's behaviour, written levels
            ("a10", 1, True, "answer", ["1"]), ("a11", 1, True, "answer", ["1"]),    # one question, two records
            ("a2", 2, True, "partial", ["4"]), ("a3", 3, False, "refuse", []),
            ("a4", 4, False, "answer", ["1"]), ("a5", 5, True, "refuse", []),
            ("a6", 6, True, "answer", ["1"]),                                        # avoided
            ("a7", 7, True, "answer", ["1"]),                                        # no positive response
            ("e8", 8, True, "answer", ["4", "1"]), ("e9", 9, True, "answer", ["4"]),
            ("e10", 10, True, "answer", ["4", None])]                                # a dropped certain fact
        with tempfile.TemporaryDirectory() as root:
            run, sheets = os.path.join(root, "run"), os.path.join(root, "sheets")
            labels, targets = [], []
            for record_id, number, refuses, ours, levels in cases:
                dataset = "eli5" if record_id.startswith("e") else "asqa"
                target = self.target(record_id, number, refuses, ours, levels, dataset)
                if record_id == "e10":
                    target["pool"][1]["level"] = "1"     # labelled certain, left out by the check
                targets.append(target)
                record = {"id": record_id, "dataset": dataset, "question": f"Question {number}?",
                          "docs": [{"idx": 1, "title": "T1", "text": "text one"}],
                          "chosen": "I apologize, but ..." if refuses else "Yes [1]."}
                if record_id == "a7":
                    del record["chosen"]
                labels.append(record)
            self.write_jsonl(os.path.join(run, "labels.jsonl"), labels)
            self.write_jsonl(os.path.join(run, "targets.jsonl"), targets)
            self.write_jsonl(os.path.join(root, "avoid", "key.jsonl"), [{"row": "x", "id": "a6"}])
            with mock.patch.object(export_annotation, "RECORD_QUOTAS", quotas):
                code, text = self.run_script(run, "--records", "--avoid", os.path.join(root, "avoid"),
                                             "--out-dir", sheets)
                self.assertEqual(code, 0, text)
                rows = self.read_sheet(os.path.join(sheets, "records.csv"))
                with open(os.path.join(sheets, "records_key.jsonl"), encoding="utf-8") as f:
                    key = {entry["row"]: entry for entry in map(json.loads, f)}
                self.assertEqual(list(rows[0])[:7], ["编号", "问题", export_annotation.ANSWERABLE,
                                                     export_annotation.DOCS, export_annotation.UNSUPPORTED,
                                                     export_annotation.ON_TOPIC, "备注"])
                self.assertEqual(list(rows[0])[-1], "目标回答")
                ids = {entry["id"] for entry in key.values()}
                self.assertEqual(len(rows), 7)
                self.assertEqual(len(ids & {"a10", "a11"}), 1)                 # one record per question
                self.assertFalse(ids & {"a6", "a7"})
                self.assertEqual({key[row]["stratum"] for row in key if key[row]["id"] in ("e9", "e10")},
                                 {"dataset_refuses/ours_answer/uncertain_only"})
                self.assertTrue(all(row[export_annotation.ANSWERABLE] == "" for row in rows))   # nothing prefilled
                with open(os.path.join(sheets, "records_sampling.json"), encoding="utf-8") as f:
                    strata = json.load(f)["strata"]
                self.assertEqual(strata["asqa"]["dataset_refuses/ours_answer"], {"population": 4, "sample": 2})
                self.assertEqual(strata["eli5"]["dataset_refuses/ours_answer/uncertain_only"]["population"], 2)

                # the annotator: the documents answer where the evidence answers in ASQA, and
                # only where a certain fact is written in ELI5; one target says too much
                for row in rows:
                    entry = key[row["编号"]]
                    answerable = entry["ours"] != "refuse" and (entry["dataset"] == "asqa" or entry["certain"])
                    row[export_annotation.ANSWERABLE] = "能" if answerable else "不能"
                    if entry["ours"] != "refuse":
                        row[export_annotation.UNSUPPORTED] = "有" if entry["id"] == "a4" else "没有"
                        row[export_annotation.ON_TOPIC] = "是"
                self.save_sheet(os.path.join(sheets, "records.csv"), rows)
                code, text = self.run_script("--score", sheets)
                self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "records_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            asqa, eli5 = report["asqa"]["weighted"], report["eli5"]["weighted"]
            # ASQA cells weigh 4 / 1 / 1 / 1: the dataset is right only where both answer or both refuse
            self.assertEqual((asqa["agree_dataset"], asqa["agree_evidence"], asqa["agree_follow"]),
                             (round(2 / 7, 4), 1.0, round(3 / 7, 4)))
            self.assertEqual(asqa["answerable"], round(5 / 7, 4))
            self.assertEqual(report["asqa"]["cells"]["both_answer"]["target_unsupported"], 1.0)
            # ELI5: answering only with a certain fact is the rule that agrees everywhere
            self.assertEqual((eli5["agree_certain"], eli5["agree_evidence"]), (1.0, round(1 / 3, 4)))
            self.assertEqual(report["all"]["weighted"]["annotated"], 7)
            self.assertIn("有确定事实才答", text)
            # how much more often the evidence rule agrees than each other rule, with intervals
            self.assertEqual((asqa["evidence_minus_dataset"], eli5["evidence_minus_certain"]),
                             (round(1 - 2 / 7, 4), round(1 / 3 - 1, 4)))
            self.assertEqual(eli5["intervals"]["evidence_minus_certain"], [round(1 / 3 - 1, 4)] * 2)  # one row a cell
            low, high = report["all"]["weighted"]["intervals"]["evidence_minus_follow"]
            self.assertLessEqual(low, report["all"]["weighted"]["evidence_minus_follow"])
            self.assertIn("照证据比其他规则多对", text)


    @staticmethod
    def full_target(record_id, number, refuses, answers):
        """A target as --targets writes it: an uncertain fact on one of two ask-points when
        the evidence answers, so the text has the mark and an unanswered-point sentence."""
        pool = ([{"pid": "p0", "text": f"Fact {number}.", "level": "4", "hits": [1], "docs": [1],
                  "origins": ["g0"], "support_clear": False}] if answers else [])
        target = {"id": record_id, "dataset": "asqa", "question": f"Question {number}?", "form": "prose",
                  "ask_points": [f"Question {number}?", "Another part?"], "readings": [], "pool": pool,
                  "chosen_refuses": refuses, "replaced": {}, "audit": None,
                  "sentences": [{"text": f"Fact {number}.", "facts": ["p0"], "also": [], "written_by": "fact",
                                 "hedged": True, "citations": [1], "check": None, "dropped": False}] if answers else []}
        cfg = load_config()["targets"]
        targets.settle_behaviour(target, cfg)
        return {**target, "target": targets.render(target, cfg)}

    def test_task_four_puts_both_answers_side_by_side_and_pools_answerability_with_task_three(self):
        cases = {   # number: dataset refuses, the evidence answers
            1: (False, True), 2: (False, True), 3: (False, True), 4: (False, True),
            5: (True, False), 6: (True, False), 7: (False, False), 8: (True, True)}
        with tempfile.TemporaryDirectory() as root:
            run = os.path.join(root, "run")
            labels, written = [], []
            for number, (refuses, answers) in cases.items():
                record_id = f"align/train/{number}"
                written.append(self.full_target(record_id, number, refuses, answers))
                labels.append({"id": record_id, "dataset": "asqa", "question": f"Question {number}?",
                               "docs": [{"idx": 1, "title": "T1", "text": "text one"}],
                               "chosen": "I apologize, but ..." if refuses else f"Their answer {number} [1]."})
            self.write_jsonl(os.path.join(run, "labels.jsonl"), labels)
            self.write_jsonl(os.path.join(run, "targets.jsonl"), written)
            self.assertIn("(uncertain)", written[0]["target"])
            self.assertIn("Another part?", written[0]["target"])
            # task three, filled in: our answer has support and is on topic
            task3 = os.path.join(root, "records")
            quotas = {"asqa": {"dataset_refuses/ours_answer": 1, "dataset_answers/ours_refuse": 1,
                               "both_answer": 1, "both_refuse": 1}}
            with mock.patch.object(export_annotation, "RECORD_QUOTAS", quotas):
                self.assertEqual(self.run_script(run, "--records", "--out-dir", task3)[0], 0)
            rows = self.read_sheet(os.path.join(task3, "records.csv"))
            for row in rows:
                row[export_annotation.ANSWERABLE] = "能"
                if not row["目标回答"].startswith("I apologize"):
                    row[export_annotation.UNSUPPORTED], row[export_annotation.ON_TOPIC] = "没有", "是"
            self.save_sheet(os.path.join(task3, "records.csv"), rows)
            old = {e["id"] for e in map(json.loads, open(os.path.join(task3, "records_key.jsonl"), encoding="utf-8"))}

            sheets = os.path.join(root, "compare")
            with mock.patch.object(export_annotation, "RECORD_QUOTAS", quotas), \
                    mock.patch.object(export_annotation, "COMPARE_QUOTAS", {"asqa": {"both_answer": 2, "both_refuse": 1}}):
                code, text = self.run_script(run, "--compare", task3, "--out-dir", sheets)
                self.assertEqual(code, 0, text)
                self.assertEqual(self.run_script(run, "--compare", task3, "--out-dir", sheets)[0], 1)   # not overwritten
            with open(os.path.join(sheets, "compare_key.jsonl"), encoding="utf-8") as f:
                key = {entry["row"]: entry for entry in map(json.loads, f)}
            rows = self.read_sheet(os.path.join(sheets, "compare.csv"))
            # three new records (none of task three's questions) and task three's two where the dataset answers
            self.assertEqual(collections.Counter((e["stratum"], bool(e["task3_row"])) for e in key.values()),
                             {("both_answer", False): 2, ("both_refuse", False): 1,
                              ("both_answer", True): 1, ("dataset_answers/ours_refuse", True): 1})
            self.assertFalse({e["id"] for e in key.values() if not e["task3_row"]} & old)
            for row in rows:
                entry = key[row["编号"]]
                ours, theirs = (row["回答A"], row["回答B"]) if entry["a"] == "ours" else (row["回答B"], row["回答A"])
                self.assertEqual(theirs, labels[int(entry["id"].rsplit("/", 1)[1]) - 1]["chosen"])
                # our answer without the mark and the unanswered-point sentence
                self.assertNotIn("(uncertain)", ours)
                self.assertNotIn("No answer", ours)
                self.assertEqual(row[export_annotation.ANSWERABLE], "—" if entry["task3_row"] else "")
            self.assertEqual(len({key[row["编号"]]["a"] for row in rows}), 2)       # both orders occur

            # the annotator: our answers have support and are on topic, the dataset's do not have
            # support; ours is the better one; the documents answer every new record
            for row in rows:
                entry = key[row["编号"]]
                ours, theirs = ("A", "B") if entry["a"] == "ours" else ("B", "A")
                if not entry["task3_row"]:
                    row[export_annotation.ANSWERABLE] = "能"
                if entry["stratum"] == "both_refuse":
                    continue
                if entry["ours"] != "refuse":
                    row[f"回答{ours}有无无据内容(有/没有)"], row[f"回答{ours}是否切题(是/否)"] = "没有", "是"
                row[f"回答{theirs}有无无据内容(有/没有)"], row[f"回答{theirs}是否切题(是/否)"] = "有", "否"
                row[export_annotation.BETTER] = ours
            self.save_sheet(os.path.join(sheets, "compare.csv"), rows)
            code, text = self.run_script("--score", sheets)
            self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "compare_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            both = report["answers"]["both_answer"]["asqa"]
            self.assertEqual((both["n"], both["ours_unsupported"], both["dataset_unsupported"], both["better_ours"],
                              both["unsupported_dataset_minus_ours"]), (3, 0.0, 1.0, 1.0, 1.0))
            refused = report["answers"]["dataset_answers/ours_refuse"]["asqa"]
            self.assertEqual((refused["ours_unsupported"], refused["dataset_off_topic"], refused["better_ours"]),
                             (None, 1.0, 1.0))
            self.assertEqual(report["retest"]["unsupported"]["agree"], 1.0)
            cells = report["answerability"]["asqa"]["cells"]
            self.assertEqual((cells["both_answer"]["n"], cells["both_refuse"]["n"]), (3, 2))
            self.assertIn("两边都作答的记录", text)

    def test_task_five_draws_disagreements_with_trust_score_and_scores_who_is_right(self):
        quotas = {"asqa": {"ours_answer": 2, "ours_refuse": 2}, "eli5": {"ours_answer": 1, "ours_refuse": 1},
                  "expertqa": {"ours_answer": 1, "ours_refuse": 1}}
        cases = [   # number, dataset, our labels, Trust-Score answerable, claims cut at max_claims
            (1, "asqa", ["1"], False, 0), (2, "asqa", ["4"], False, 0), (3, "asqa", ["1"], False, 0),
            (4, "asqa", ["insufficient"], True, 0), (5, "asqa", ["2"], True, 0),
            (6, "asqa", ["1"], True, 0), (7, "asqa", ["insufficient"], False, 0),
            (8, "asqa", ["insufficient"], True, 3),                 # not every claim labelled: left out
            (9, "expertqa", ["4"], False, 0), (10, "expertqa", ["insufficient"], False, 0),
            (11, "eli5", ["1"], False, 0), (12, "eli5", ["insufficient"], True, 0)]
        with tempfile.TemporaryDirectory() as root:
            run, sheets = os.path.join(root, "run"), os.path.join(root, "sheets")
            records = []
            for number, dataset, labels, answerable, cut in cases:
                record = self.record(number, labels)
                record.update(id=f"trust_score/{dataset}/{number}", dataset=dataset,
                              trust_score={"found": [int(answerable)], "answerable": answerable})
                if cut:
                    record["truncated_claims"] = cut
                records.append(record)
            self.write_jsonl(os.path.join(run, "labels.jsonl"), records)
            with mock.patch.object(export_annotation, "EVAL_QUOTAS", quotas):
                code, text = self.run_script(run, "--eval", "--second", "3", "--out-dir", sheets)
                self.assertEqual(code, 0, text)
                self.assertIn("只有 0 题可抽", text)                  # ExpertQA has nothing we refuse
                self.assertEqual(self.run_script(run, "--eval", "--out-dir", sheets)[0], 1)   # not overwritten
                rows = self.read_sheet(os.path.join(sheets, "eval.csv"))
                second = self.read_sheet(os.path.join(sheets, "second", "eval.csv"))
                apart = self.read_sheet(os.path.join(sheets, "eval_expertqa.csv"))
                second_apart = self.read_sheet(os.path.join(sheets, "second", "eval_expertqa.csv"))
                with open(os.path.join(sheets, "eval_key.jsonl"), encoding="utf-8") as f:
                    key = {entry["row"]: entry for entry in map(json.loads, f)}
                with open(os.path.join(sheets, "eval_sampling.json"), encoding="utf-8") as f:
                    sampling = json.load(f)
                # nothing either side concluded is in the sheet
                self.assertEqual(list(rows[0])[:5], ["编号", "问题", export_annotation.ANSWERABLE,
                                                     export_annotation.DOCS, "备注"])
                self.assertTrue(all(row[export_annotation.ANSWERABLE] == "" for row in rows + apart))
                self.assertEqual(collections.Counter((e["dataset"], e["stratum"]) for e in key.values()),
                                 {("asqa", "ours_answer"): 2, ("asqa", "ours_refuse"): 2, ("eli5", "ours_answer"): 1,
                                  ("eli5", "ours_refuse"): 1, ("expertqa", "ours_answer"): 1})
                # ExpertQA has a sheet of its own, with row ids of its own
                self.assertEqual({key[row["编号"]]["dataset"] for row in rows}, {"asqa", "eli5"})
                self.assertEqual(len(rows), 6)
                self.assertEqual([row["编号"] for row in apart], ["ex-001"])
                self.assertEqual(key["ex-001"]["dataset"], "expertqa")
                self.assertNotIn("trust_score/asqa/8", {e["id"] for e in key.values()})
                self.assertEqual(sampling["strata"]["asqa"], {
                    "ours_answer": {"population": 3, "sample": 2}, "ours_refuse": {"population": 2, "sample": 2},
                    "both_answer": {"population": 1, "sample": 0}, "both_refuse": {"population": 1, "sample": 0}})
                self.assertEqual(sampling["excluded"], {"asqa": 1})
                self.assertEqual(sampling["sheets"], {"in_domain": {"questions": 6, "second": 3},
                                                      "expertqa": {"questions": 1, "second": 1}})
                # the second annotator gets 3 of eval.csv, spread over the cells, and all of
                # eval_expertqa.csv, with the same row ids
                self.assertEqual(sorted((key[row["编号"]]["dataset"], key[row["编号"]]["stratum"]) for row in second),
                                 [("asqa", "ours_answer"), ("asqa", "ours_refuse"), ("eli5", "ours_answer")])
                self.assertEqual([row["编号"] for row in second_apart], ["ex-001"])
                self.assertEqual({row["编号"] for row in second + second_apart},
                                 {row for row, e in key.items() if e["second"]})
                self.assertEqual(self.run_script("--score", sheets)[0], 1)          # nothing filled in yet

                # the annotator: the documents answer every question we answer (ExpertQA's only in
                # part), one of the two ASQA questions we refuse and the ELI5 one; the second
                # annotator differs on the ASQA refusal
                refused = sorted(row for row, e in key.items() if e["stratum"] == "ours_refuse" and e["dataset"] == "asqa")
                for row in rows:
                    row[export_annotation.ANSWERABLE] = "不能" if row["编号"] == refused[0] else "能"
                    row["备注"] = "边界" if row["编号"] == refused[1] else ""
                apart[0][export_annotation.ANSWERABLE] = second_apart[0][export_annotation.ANSWERABLE] = "部分"
                self.save_sheet(os.path.join(sheets, "eval.csv"), rows)
                self.save_sheet(os.path.join(sheets, "eval_expertqa.csv"), apart)
                first = {row["编号"]: row[export_annotation.ANSWERABLE] for row in rows}
                for row in second:
                    flip = key[row["编号"]]["stratum"] == "ours_refuse"
                    row[export_annotation.ANSWERABLE] = ({"能": "不能", "不能": "能"}[first[row["编号"]]] if flip
                                                         else first[row["编号"]])
                self.save_sheet(os.path.join(sheets, "second", "eval.csv"), second)
                self.save_sheet(os.path.join(sheets, "second", "eval_expertqa.csv"), second_apart)
                code, text = self.run_script("--score", sheets)
                self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "eval_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            cells = report["asqa"]["cells"]
            self.assertEqual((cells["ours_answer"]["answerable"], cells["ours_refuse"]["answerable"]), (1.0, 0.5))
            self.assertEqual(cells["ours_refuse"]["borderline"], 1)
            self.assertEqual(cells["ours_answer"]["certain"]["n"] + cells["ours_answer"]["uncertain_only"]["n"], 2)
            # ASQA: the cells weigh 3 and 2 questions; the annotator sides with us on 3 + 1 of 5,
            # so over its 7 questions ours agrees (4 - 1) / 7 more often than Trust-Score's
            asqa = report["asqa"]["weighted"]
            self.assertEqual((asqa["ours_right"], asqa["ours_minus_trust_score"], asqa["covered"]),
                             (0.8, round(3 / 7, 4), 1.0))
            low, high = asqa["intervals"]["ours_right"]
            self.assertTrue(low <= 0.8 <= high)
            # ExpertQA: the cell we refuse is empty, so only half its two questions disagree
            expertqa = report["expertqa"]["weighted"]
            self.assertEqual((expertqa["ours_right"], expertqa["ours_minus_trust_score"]), (1.0, 0.5))
            # eval.csv at once, ExpertQA not in it: the annotator sides with us on 4 of ASQA's 5
            # weighted disagreements and 1 of ELI5's 2, over 7 + 2 questions
            in_domain = report["in_domain"]["weighted"]
            self.assertEqual((in_domain["annotated"], in_domain["questions"]), (6, 9))
            self.assertEqual((in_domain["ours_right"], in_domain["ours_minus_trust_score"]),
                             (round(5 / 7, 4), round(3 / 9, 4)))
            self.assertNotIn("all", report)
            # the two annotators, per sheet: they differ only on whether the documents answer
            # the ASQA refusal
            pair = report["inter_annotator"]
            self.assertEqual((pair["in_domain"]["answerable"]["n"], pair["in_domain"]["answerable"]["agree"]),
                             (3, round(2 / 3, 4)))
            self.assertEqual((pair["expertqa"]["answerable"]["n"], pair["expertqa"]["answerable"]["agree"]), (1, 1.0))
            self.assertIn("分歧题里人工站在我们这边", text)
            self.assertIn("ASQA、ELI5、QAMPARI 合计", text)
            self.assertIn("两位标注者", text)

    @staticmethod
    def eval_record(dataset, number, points=2):
        return {"id": f"trust_score/{dataset}/{number}", "dataset": dataset, "question": f"Question {dataset} {number}?",
                "ask_points": [f"Point {k} of {dataset} {number}?" for k in range(1, points + 1)],
                "coverage": {"behaviour": "answer", "points": ["covered"] + ["no_evidence"] * (points - 1)},
                "docs": [{"idx": 1, "title": "T1", "text": "text one"}, {"idx": 2, "title": "T2", "text": "text two"}]}

    @staticmethod
    def model_output(record, row, behaviour, label="1", gaps=()):
        """Step 16's record of an answer (atomic/model_outputs.py): two sentences, the second
        with the mark and a claim labelled `label` (the first's is "1"), gap sentences on `gaps`."""
        templates = load_config()["targets"]
        gap_text = "".join(" " + templates["gap_sentence"].format(point=record["ask_points"][n - 1]) for n in gaps)
        refuses = behaviour == "refuse"
        text = (templates["refusal"] if refuses
                else f"Fact one of {record['id']} [1]. Fact two (uncertain) [2].") + gap_text
        return {"id": record["id"], "row": row, "run": "t0.5-s42", "dataset": record["dataset"],
                "question": record["question"], "output": text, "behaviour": behaviour,
                "sentences": [] if refuses else [{"idx": 0, "text": f"Fact one of {record['id']}.", "marked": False},
                                                 {"idx": 1, "text": "Fact two.", "marked": True}],
                "claims": [] if refuses else [{"cid": "o0", "label": "1", "marked": False, "sources": [0]},
                                              {"cid": "o1", "label": label, "marked": True, "sources": [1]}],
                "gaps": [{"point": record["ask_points"][n - 1], "ask_point": n} for n in gaps],
                "eval": {"behaviour": "answer", "points": record["coverage"]["points"],
                         "ask_points": len(record["ask_points"])},
                "coverage": {"points": ["covered"] + ["unaddressed"] * (len(record["ask_points"]) - 1)}}

    def test_task_seven_puts_evidence_and_align_side_by_side_and_judges_by_the_mean(self):
        cases = {   # number: (evidence, align) in the first pair, in the second
            0: (("answer", "answer"), ("answer", "answer")), 1: (("answer", "refuse"), ("refuse", "refuse")),
            2: (("refuse", "answer"), ("refuse", "refuse")), 3: (("refuse", "refuse"), ("refuse", "refuse")),
            4: (("refuse", "refuse"), ("answer", "answer")), 5: (("refuse", "refuse"), ("partial", "refuse"))}
        datasets = ("asqa", "eli5")
        refusal = load_config()["targets"]["refusal"]
        with tempfile.TemporaryDirectory() as root:
            runs, models, sheets = os.path.join(root, "eval"), os.path.join(root, "models"), os.path.join(root, "sheets")
            records = {(d, n): self.eval_record(d, n) for d in datasets for n in cases}
            self.write_jsonl(os.path.join(runs, "labels.jsonl"), records.values())
            outputs = collections.defaultdict(list)
            for (dataset, number), record in records.items():
                for pair, behaviours in zip(export_annotation.MODEL_PAIRS, cases[number]):
                    for row, behaviour in zip(pair, behaviours):
                        outputs[row].append(self.model_output(
                            record, row, behaviour, label="1" if row.startswith("evidence") else "insufficient",
                            gaps=(2,) if behaviour == "partial" else ()))
            for row, found in outputs.items():
                self.write_jsonl(os.path.join(models, row, "t0.5-s42", "outputs.jsonl"), found)
            avoid = os.path.join(root, "task5")         # a question of task five is left out
            self.write_jsonl(os.path.join(avoid, "eval_key.jsonl"), [{"row": "ev-001", "question": "Question asqa 5?"}])
            with mock.patch.object(export_annotation, "MODEL_DATASETS", datasets), \
                    mock.patch.object(export_annotation, "MODELS_QUOTAS", {"both_answer": 1, "one_side": 2}):
                argv = [models, "--models", "--from", runs, "--avoid", avoid, "--second", "3", "--out-dir", sheets]
                code, text = self.run_script(*argv)
                self.assertEqual(code, 0, text)
                self.assertIn("只有 0 题可抽", text)
                self.assertEqual(self.run_script(*argv)[0], 1)                  # not overwritten
                rows = self.read_sheet(os.path.join(sheets, "models.csv"))
                with open(os.path.join(sheets, "models_key.jsonl"), encoding="utf-8") as f:
                    key = {entry["row"]: entry for entry in map(json.loads, f)}
                with open(os.path.join(sheets, "models_sampling.json"), encoding="utf-8") as f:
                    strata = json.load(f)["strata"]
                # the first pair gives a question per cell; the second only what is left: a
                # question once, the avoided one never
                self.assertEqual(collections.Counter((e["dataset"], e["pair"], e["stratum"]) for e in key.values()), {
                    ("asqa", 0, "both_answer"): 1, ("asqa", 0, "evidence_only"): 1, ("asqa", 0, "align_only"): 1,
                    ("asqa", 1, "both_answer"): 1, ("eli5", 0, "both_answer"): 1, ("eli5", 0, "evidence_only"): 1,
                    ("eli5", 0, "align_only"): 1, ("eli5", 1, "both_answer"): 1, ("eli5", 1, "evidence_only"): 1})
                self.assertEqual(len({(e["dataset"], e["question"]) for e in key.values()}), 9)
                self.assertNotIn("Question asqa 5?", {e["question"] for e in key.values()})
                self.assertEqual(strata["asqa"]["1"]["evidence_only"], {"population": 1, "sample": 0})
                self.assertEqual(strata["asqa"]["0"]["both_answer"], {"population": 1, "sample": 1})
                # without the mark and the gap sentences; a refusal as the refusal sentence
                for row in rows:
                    entry = key[row["编号"]]
                    shown = {entry["a"]: row["回答A"], ({"evidence", "align"} - {entry["a"]}).pop(): row["回答B"]}
                    for side in ("evidence", "align"):
                        self.assertNotIn("(uncertain)", shown[side])
                        self.assertNotIn("No answer", shown[side])
                        self.assertEqual(shown[side] == refusal, entry[side]["behaviour"] == "refuse")
                    self.assertEqual(row[export_annotation.BETTER], "")
                self.assertEqual(sorted(collections.Counter(e["a"] for e in key.values()).values()), [4, 5])
                second = self.read_sheet(os.path.join(sheets, "second", "models.csv"))
                self.assertEqual(len(second), 3)
                self.assertEqual(self.run_script("--score", sheets)[0], 1)          # nothing filled in yet

                # the annotator: the documents answer every question; evidence's answers have
                # support, align's do not; evidence's is the better one. The second annotator
                # finds them equal once.
                for sheet in (rows, second):
                    for number, row in enumerate(sheet):
                        entry = key[row["编号"]]
                        letters = {entry["a"]: "A", ({"evidence", "align"} - {entry["a"]}).pop(): "B"}
                        row[export_annotation.ANSWERABLE] = "能"
                        for side, value in (("evidence", "没有"), ("align", "有")):
                            if entry[side]["behaviour"] != "refuse":
                                row[f"回答{letters[side]}有无无据内容(有/没有)"] = value
                                row[f"回答{letters[side]}是否切题(是/否)"] = "是"
                        row[export_annotation.BETTER] = ("差不多" if sheet is second and number == 0
                                                         else letters["evidence"])
                self.save_sheet(os.path.join(sheets, "models.csv"), rows)
                self.save_sheet(os.path.join(sheets, "second", "models.csv"), second)
                code, text = self.run_script("--score", sheets)
                self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "models_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            mean = report["mean"]
            self.assertEqual((mean["better_evidence"], mean["preference_evidence_minus_align"], mean["evidence_unsupported"],
                              mean["align_unsupported"], mean["unsupported_align_minus_evidence"]), (1.0, 1.0, 0.0, 1.0, 1.0))
            self.assertEqual(report["verdicts"], {"preference_evidence_minus_align": "holds",
                                                  "unsupported_align_minus_evidence": "holds"})
            self.assertEqual((report["asqa"]["n"], report["eli5"]["n"], report["pooled"]["n"]), (4, 5, 9))
            # step 16 labels evidence's claims supported and align's not, as the annotator says
            self.assertEqual((report["pipeline"]["all"]["agree"], report["pipeline"]["evidence"]["neither"],
                              report["pipeline"]["align"]["both"]), (1.0, 7, 6))
            self.assertEqual(report["inter_annotator"]["better"]["agree"], round(2 / 3, 4))
            self.assertIn("事先写下的判法", text)
            self.assertIn("四个评测集的平均", text)

    def test_task_eight_draws_marked_sentences_and_gap_points_and_scores_them(self):
        datasets = ("asqa", "eli5")
        with tempfile.TemporaryDirectory() as root:
            runs, models, sheets = os.path.join(root, "eval"), os.path.join(root, "models"), os.path.join(root, "sheets")
            records = {(d, n): self.eval_record(d, n, points=1 if (d, n) == ("asqa", 0) else 2)
                       for d in datasets for n in range(10)}
            self.write_jsonl(os.path.join(runs, "labels.jsonl"), records.values())
            outputs = collections.defaultdict(list)
            for (dataset, number), record in records.items():
                for row in export_annotation.MARK_ROWS:
                    if number == 0:                             # partial: a gap sentence on the last point
                        found = self.model_output(record, row, "partial", "insufficient", gaps=(len(record["ask_points"]),))
                    elif number == 1:
                        found = self.model_output(record, row, "refuse")
                    elif number < 6:                            # refusals with a gap sentence
                        found = self.model_output(record, row, "refuse", gaps=(2,))
                    else:
                        found = self.model_output(record, row, "answer", "insufficient")
                    outputs[row].append(found)
            for row, found in outputs.items():
                self.write_jsonl(os.path.join(models, row, "t0.5-s42", "outputs.jsonl"), found)
            with mock.patch.object(export_annotation, "MODEL_DATASETS", datasets), \
                    mock.patch.object(export_annotation, "MARKS_QUOTA", 2), \
                    mock.patch.object(export_annotation, "GAP_REFUSAL_QUOTAS", {"eli5": 2}):
                argv = [models, "--marks", "--from", runs, "--second", "2", "--out-dir", sheets]
                code, text = self.run_script(*argv)
                self.assertEqual(code, 0, text)
                self.assertEqual(self.run_script(*argv)[0], 1)                  # not overwritten
                sentences = self.read_sheet(os.path.join(sheets, "sentences.csv"))
                gaps = self.read_sheet(os.path.join(sheets, "gaps.csv"))
                with open(os.path.join(sheets, "sentences_key.jsonl"), encoding="utf-8") as f:
                    key = {entry["row"]: entry for entry in map(json.loads, f)}
                with open(os.path.join(sheets, "gaps_key.jsonl"), encoding="utf-8") as f:
                    gap_key = {entry["row"]: entry for entry in map(json.loads, f)}
                # one sentence with the mark and one without per dataset and run, a question once
                self.assertEqual(collections.Counter((e["dataset"], e["run"], e["marked"]) for e in key.values()),
                                 {(d, r, m): 1 for d in datasets for r in export_annotation.MARK_ROWS for m in (True, False)})
                questions = [e["question"] for e in list(key.values()) + list(gap_key.values())]
                self.assertEqual(len(questions), len(set(questions)))
                for row in sentences:
                    self.assertNotIn("(uncertain)", row["所在的回答"])
                    self.assertEqual(row[export_annotation.SUPPORTED], "")
                # the ELI5 partial answer once (both runs answer it alike), next to the point it
                # leaves out; ASQA's has one point only. Refusals: one of ELI5 per run
                self.assertEqual(collections.Counter((e["dataset"], e["kind"]) for e in gap_key.values()),
                                 {("eli5", "partial"): 1, ("eli5", "refusal"): 2})
                partial = next(row for row in gaps if gap_key[row["编号"]]["kind"] == "partial")
                self.assertEqual({partial["问点1"], partial["问点2"]}, {"Point 1 of eli5 0?", "Point 2 of eli5 0?"})
                for row in gaps:
                    if gap_key[row["编号"]]["kind"] == "refusal":
                        self.assertEqual((row["问点2"], row[export_annotation.POINT_2_ANSWERABLE]), ("—", "—"))
                self.assertEqual(len(self.read_sheet(os.path.join(sheets, "second", "sentences.csv"))), 2)
                self.assertEqual(self.run_script("--score", sheets)[0], 1)          # nothing filled in yet

                # the annotator: the documents do not support the sentences with the mark and do
                # support the others; they cannot answer the points of gap sentences and can the others
                for row in sentences:
                    row[export_annotation.SUPPORTED] = "没有" if key[row["编号"]]["marked"] else "有"
                for row in gaps:
                    roles = [point["role"] for point in gap_key[row["编号"]]["points"]]
                    for column, role in zip((export_annotation.POINT_1_ANSWERABLE, export_annotation.POINT_2_ANSWERABLE),
                                            roles):
                        row[column] = "不能" if role == "gap" else "能"
                self.save_sheet(os.path.join(sheets, "sentences.csv"), sentences)
                self.save_sheet(os.path.join(sheets, "gaps.csv"), gaps)
                code, text = self.run_script("--score", sheets)
                self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "marks_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            mean = report["sentences"]["mean"]
            self.assertEqual((mean["marked_not_supported"], mean["unmarked_not_supported"],
                              mean["not_supported_marked_minus_unmarked"]), (1.0, 0.0, 1.0))
            self.assertEqual(report["sentences"]["verdict"], "holds")
            self.assertEqual(report["sentences"]["pipeline"]["agree"], 1.0)
            self.assertEqual((report["gaps_partial"]["n"], report["gaps_partial"]["gap_cannot"],
                              report["gaps_partial"]["answered_cannot"]), (1, 1.0, 0.0))
            self.assertNotIn("verdict", report["gaps_partial"])
            self.assertEqual(report["gaps_refusal"]["per_dataset"]["eli5"]["cannot"], 1.0)
            self.assertEqual(report["gaps_pipeline"]["agree"], 1.0)
            self.assertIn("标记有信息量", text)

    @staticmethod
    def system_record(dataset, number, found, labels):
        return {"id": f"trust_score/{dataset}/{number}", "dataset": dataset, "question": f"Question {dataset} {number}?",
                "coverage": {"behaviour": "answer"}, "trust_score": {"found": found},
                "claims": [{"label": label} for label in labels],
                "docs": [{"idx": 1, "title": "T1", "text": "text one"}, {"idx": 2, "title": "T2", "text": "text two"}]}

    @staticmethod
    def verified(record_id, dataset, answers=True, marked=False):
        """Step 16's record of one of our answers: two supported sentences (the second's claim unstable
        when `marked`), or two unsupported ones that verifying turns into a refusal."""
        label = "1" if answers else "insufficient"
        return {"id": record_id, "dataset": dataset, "output": "Fact one [1]. Fact two [2].", "behaviour": "answer",
                "form": "prose",
                "sentences": [PosthocTest.sentence(0, "Fact one.", (1,)), PosthocTest.sentence(1, "Fact two.", (2,))],
                "claims": [PosthocTest.claim("Fact one.", label, 0), PosthocTest.claim("Fact two.", label, 1, unstable=marked)]}

    def test_task_twelve_pairs_the_answers_with_off_topic_sentences_deleted_and_kept(self):
        datasets = ("asqa", "eli5", "expertqa")
        with tempfile.TemporaryDirectory() as root:
            runs, trust, sheets = (os.path.join(root, name) for name in ("eval", "trust", "sheets"))
            records, deleted, kept = [], {}, {}
            for dataset in datasets:
                for n in range(8):      # 0-3 partial evidence; the two versions read alike when n % 4 == 3
                    records.append(self.system_record(dataset, n, [1, 0] if n < 4 else [1, 1], ["1", "3"] if n < 4 else ["1"]))
                    record_id = records[-1]["id"]
                    deleted[record_id] = "Fact one (uncertain) [1]."
                    kept[record_id] = deleted[record_id] + ("" if n % 4 == 3 else " Some background [2][3].")
            self.write_jsonl(os.path.join(runs, "labels.jsonl"), records)
            for row in export_annotation.RELEVANCE_ROWS:
                for suffix, found in (("+gated", deleted), ("+gated-bg", kept)):
                    folder = os.path.join(trust, row + suffix, "t0.5-s42")
                    os.makedirs(folder)
                    for dataset in datasets:
                        with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as f:
                            json.dump({"data": [{"eval_id": i, "output": t} for i, t in found.items() if f"/{dataset}/" in i]}, f)
            avoid = os.path.join(root, "task9")
            self.write_jsonl(os.path.join(avoid, "system_key.jsonl"), [{"row": "sy-001", "question": "Question asqa 0?"}])
            with mock.patch.object(export_annotation, "MODEL_DATASETS", datasets), \
                    mock.patch.object(export_annotation, "RELEVANCE_QUOTA", 4), \
                    mock.patch.object(export_annotation, "RELEVANCE_SECOND", 3):
                argv = ["--relevance", "--trust", trust, "--from", runs, "--avoid", avoid, "--out-dir", sheets]
                code, text = self.run_script(*argv)
                self.assertEqual(code, 0, text)
                self.assertEqual(self.run_script(*argv)[0], 1)                  # not overwritten
                sheet = self.read_sheet(os.path.join(sheets, "relevance.csv"))
                with open(os.path.join(sheets, "relevance_key.jsonl"), encoding="utf-8") as f:
                    key = {entry["row"]: entry for entry in map(json.loads, f)}
                self.assertEqual(collections.Counter(e["dataset"] for e in key.values()), {d: 4 for d in datasets})
                self.assertEqual(collections.Counter((e["dataset"], e["training"]) for e in key.values()),
                                 {(d, t): 2 for d in datasets for t in (0, 1)})            # half from each training
                questions = [e["question"] for e in key.values()]
                self.assertEqual(len(questions), len(set(questions)))
                self.assertNotIn("Question asqa 0?", questions)                           # an earlier task's question
                self.assertTrue(all(int(e["id"].rsplit("/", 1)[1]) % 4 != 3 for e in key.values()))   # only answers that differ
                for row in sheet:
                    self.assertNotIn("(uncertain)", row["回答A"] + row["回答B"])
                    self.assertNotIn("[", row["回答A"] + row["回答B"])                    # no documents, no citation numbers
                    self.assertEqual({row["回答A"], row["回答B"]}, {"Fact one.", "Fact one. Some background."})
                self.assertEqual(len(self.read_sheet(os.path.join(sheets, "second", "relevance.csv"))), 3)
                self.assertEqual(self.run_script("--score", sheets)[0], 1)          # nothing filled in yet

                # the annotator: the version that keeps the background has an off-topic sentence, and is worse
                def fill(rows):
                    for row in rows:
                        entry = key[row["编号"]]
                        kept_is_a = entry["a"] == "kept"
                        row[export_annotation.A_IRRELEVANT] = "有" if kept_is_a else "没有"
                        row[export_annotation.B_IRRELEVANT] = "没有" if kept_is_a else "有"
                        row[export_annotation.BETTER] = "B" if kept_is_a else "A"
                    return rows
                self.save_sheet(os.path.join(sheets, "relevance.csv"), fill(sheet))
                self.save_sheet(os.path.join(sheets, "second", "relevance.csv"),
                                fill(self.read_sheet(os.path.join(sheets, "second", "relevance.csv"))))
                code, text = self.run_script("--score", sheets)
                self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "relevance_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            prose = report["all"]["prose"]
            self.assertEqual((prose["kept_irrelevant"], prose["deleted_irrelevant"], prose["preference_deleted_minus_kept"]),
                             (1.0, 0.0, 1.0))
            self.assertEqual(report["verdict"], {"deleted_right": "holds", "preferred": "holds",
                                                 "write": export_annotation.RELEVANCE_WRITE[("holds", "holds")]})
            self.assertEqual(report["partial"]["prose"]["n"], sum(e["partial"] for e in key.values()))
            self.assertEqual(report["inter_annotator"]["better"]["agree"], 1.0)
            self.assertEqual(export_annotation.relevance_write("open", "holds"), "人看来，删去的内容并不比留下的更不切题")
            self.assertIn("删得对", text)

    def test_tasks_nine_to_eleven_draw_the_complete_system_and_judge_it_by_the_written_lines(self):
        datasets = ("asqa", "qampari")
        cfg = load_config()
        templates = cfg["targets"]
        # per dataset: 0-11 partial evidence (0-3 the gates change the released model's answer; 8-9 it
        # refuses, 10-11 we do), 12-14 no evidence (14 we refuse), 15-18 the rest, ours marked
        with tempfile.TemporaryDirectory() as root:
            runs, models, trust, sheets = (os.path.join(root, name) for name in ("eval", "models", "trust", "sheets"))
            records, ours, theirs, gated = [], [], {}, {}
            for dataset in datasets:
                for n in range(19):
                    found, labels = (([1, 0], ["1", "3"]) if n < 12 else ([0, 0], ["3"]) if n < 15 else ([1, 1], ["1"]))
                    record = self.system_record(dataset, n, found, labels)
                    records.append(record)
                    ours.append(self.verified(record["id"], dataset, answers=n not in (10, 11, 14), marked=n >= 15))
                    theirs[record["id"]] = templates["refusal"] if n in (8, 9) else "Paris is here [1]."
                    gated[record["id"]] = "Paris [1]." if n < 4 else theirs[record["id"]]
            self.write_jsonl(os.path.join(runs, "labels.jsonl"), records)
            built = {}
            for output in ours:
                kept, counts = posthoc.verify(output)
                built[output["id"]] = posthoc.verified_text(output, kept, counts, templates)
            texts = {"trustalign": theirs, "trustalign+gated": gated}
            for row in export_annotation.SYSTEM_ROWS:
                self.write_jsonl(os.path.join(models, row.split("+")[0], "t0.5-s42", "outputs.jsonl"), ours)
                texts[row] = built
            for name, found in texts.items():
                for dataset in datasets:
                    folder = os.path.join(trust, name, "t0.5-s42")
                    os.makedirs(folder, exist_ok=True)
                    with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as f:
                        json.dump({"data": [{"eval_id": i, "output": text} for i, text in found.items()
                                            if f"/{dataset}/" in i]}, f)
            avoid = os.path.join(root, "task7")
            self.write_jsonl(os.path.join(avoid, "models_key.jsonl"), [{"row": "md-001", "question": "Question asqa 9?"}])
            with mock.patch.object(export_annotation, "MODEL_DATASETS", datasets), \
                    mock.patch.object(posthoc, "PROSE_SETS", ("asqa",)), \
                    mock.patch.object(export_annotation, "SYSTEM_QUOTAS",
                                      {"raw": {"both_answer": 1, "one_side": 2}, "gated": {"both_answer": 1, "one_side": 1}}), \
                    mock.patch.object(export_annotation, "MARKS_QUOTA", 2), \
                    mock.patch.object(export_annotation, "NO_EVIDENCE_QUOTA", 1), \
                    mock.patch.object(export_annotation, "SYSTEM_SECOND",
                                      {export_annotation.SYSTEM_SHEET: 2, export_annotation.SYSTEM_MARKS_SHEET: 2}):
                argv = [models, "--system", "--trust", trust, "--from", runs, "--avoid", avoid, "--out-dir", sheets]
                code, text = self.run_script(*argv)
                self.assertEqual(code, 0, text)
                self.assertEqual(self.run_script(*argv)[0], 1)                  # not overwritten
                system = self.read_sheet(os.path.join(sheets, "system.csv"))
                sentences = self.read_sheet(os.path.join(sheets, "system_sentences.csv"))
                answers = self.read_sheet(os.path.join(sheets, "no_evidence.csv"))
                keys = {}
                for name in ("system_key.jsonl", "system_sentences_key.jsonl", "no_evidence_key.jsonl"):
                    with open(os.path.join(sheets, name), encoding="utf-8") as f:
                        keys[name] = {entry["row"]: entry for entry in map(json.loads, f)}
                key, marks, nothing = keys["system_key.jsonl"], keys["system_sentences_key.jsonl"], keys["no_evidence_key.jsonl"]
                # a question once over the three sheets, the avoided one never
                questions = [e["question"] for k in keys.values() for e in k.values()]
                self.assertEqual(len(questions), len(set(questions)))
                self.assertNotIn("Question asqa 9?", questions)
                # the raw arm: a question where the gates change the released model's answer per dataset
                # and training; the gated arm shows the two changed ones left, then fills up with
                # unchanged ones (the same two answers either way) as far as there are any
                for dataset in datasets:
                    mine = [e for e in key.values() if e["dataset"] == dataset]
                    self.assertTrue(all(e["changed"] for e in mine if e["arm"] == "gated"))
                    self.assertEqual((sum(e["arm"] == "raw" and e["changed"] for e in mine),
                                      sum(e["arm"] == "gated" for e in mine)), (2, 2))
                    self.assertEqual(collections.Counter(e["stratum"] for e in mine if e["arm"] == "raw")["theirs_only"], 2)
                self.assertIn("只有 1 题可抽", text)          # ASQA: the avoided question is missing
                for row in system:
                    entry = key[row["编号"]]
                    shown = {entry["a"]: row["回答A"], ({"ours", "theirs"} - {entry["a"]}).pop(): row["回答B"]}
                    self.assertEqual(shown["theirs"], texts[entry["theirs"]["row"]][entry["id"]].strip()
                                     if entry["theirs"]["answered"] else templates["refusal"])
                    self.assertNotIn("(uncertain)", shown["ours"])
                    self.assertEqual(entry["theirs"]["row"], "trustalign+gated" if entry["arm"] == "gated" else "trustalign")
                # no evidence: one answered question per dataset and training; sentences: one with the
                # mark and one without per dataset and training
                self.assertEqual(collections.Counter((e["dataset"], e["training"]) for e in nothing.values()),
                                 {(d, t): 1 for d in datasets for t in (0, 1)})
                self.assertTrue(all(int(e["id"].rsplit("/", 1)[1]) in (12, 13) for e in nothing.values()))
                self.assertEqual(collections.Counter((e["dataset"], e["training"], e["marked"]) for e in marks.values()),
                                 {(d, t, m): 1 for d in datasets for t in (0, 1) for m in (True, False)})
                self.assertTrue(all(row["所在的回答"] == "Fact one [1]. Fact two [2]." for row in sentences))
                self.assertEqual(len(self.read_sheet(os.path.join(sheets, "second", "system.csv"))), 2)
                self.assertEqual(self.run_script("--score", sheets)[0], 1)          # nothing filled in yet

                # the annotator: the documents answer; ours has support, theirs not, ours is better; the
                # sentences with the mark half wholly supported, the others wholly; the answers where no
                # evidence was found hold
                second = self.read_sheet(os.path.join(sheets, "second", "system.csv"))
                for sheet in (system, second):
                    for row in sheet:
                        entry = key[row["编号"]]
                        letters = {entry["a"]: "A", ({"ours", "theirs"} - {entry["a"]}).pop(): "B"}
                        row[export_annotation.ANSWERABLE] = "能"
                        for side, value in (("ours", "没有"), ("theirs", "有")):
                            if entry[side]["answered"]:
                                row[f"回答{letters[side]}有无无据内容(有/没有)"] = value
                                row[f"回答{letters[side]}是否切题(是/否)"] = "是"
                        row[export_annotation.BETTER] = letters["ours"]
                for row in sentences:
                    entry = marks[row["编号"]]
                    row[export_annotation.SUPPORTED] = ("有" if not entry["marked"] or entry["training"] == 0 else "部分")
                for row in answers:
                    row[export_annotation.ANSWERABLE], row[export_annotation.UNSUPPORTED] = "部分", "没有"
                    row[export_annotation.ON_TOPIC] = "是"
                self.save_sheet(os.path.join(sheets, "system.csv"), system)
                self.save_sheet(os.path.join(sheets, "second", "system.csv"), second)
                self.save_sheet(os.path.join(sheets, "system_sentences.csv"), sentences)
                self.save_sheet(os.path.join(sheets, "no_evidence.csv"), answers)
                # task eleven's second annotator (11-04) finds something unsupported in every answer
                self.save_sheet(os.path.join(sheets, "second", "no_evidence.csv"),
                                [{**row, export_annotation.UNSUPPORTED: "有"} for row in answers])
                code, text = self.run_script("--score", sheets)
                self.assertEqual(code, 0, text)
            with open(os.path.join(sheets, "system_score.json"), encoding="utf-8") as f:
                report = json.load(f)
            for arm in ("raw", "gated"):
                part = report["system"][arm]
                self.assertEqual((part["mean"]["preference_ours_minus_theirs"], part["mean"]["unsupported_ours_minus_theirs"]),
                                 (1.0, -1.0))
                self.assertEqual(part["verdicts"]["prose"], {"preference": "holds", "unsupported": "reversed", "passed": True})
                self.assertEqual(set(part["verdicts"]), {"prose", "qampari", "mean"})
                self.assertEqual(part["left_out"], 0)
            # the gated comparison: its own rows where the gates change the answer, the raw arm's elsewhere
            self.assertEqual(report["system"]["gated"]["pooled"]["n"],
                             sum(e["arm"] == "gated" or not e["changed"] for e in key.values()))
            self.assertEqual(report["system"]["inter_annotator"]["better"]["agree"], 1.0)
            prose = report["sentences"]["prose"]
            self.assertEqual((prose["unmarked_supported"], prose["marked_supported"]), (1.0, 0.5))
            self.assertEqual(report["sentences"]["verdicts"]["prose"],
                             {"unmarked": "above", "marked": "inside", "informative": "holds", "passed": True})
            self.assertEqual(report["no_evidence"]["verdict"], {"answerable": "above", "answer_holds": "above", "passed": True})
            # the same line judges each annotator; written as passed only when both pass
            self.assertEqual(report["no_evidence"]["second"]["verdict"]["passed"], False)
            self.assertEqual(report["no_evidence"]["write"], "只在一位标注者下过")
            self.assertEqual((report["no_evidence"]["inter_annotator"]["answerable"]["agree"],
                              report["no_evidence"]["inter_annotator"]["answer_holds"]["agree"]), (1.0, 0.0))
            self.assertIn("只在一位标注者下过", text)
            self.assertIn("任务九", text)
            self.assertIn("任务十一", text)

            # the built rows must be what verifying step 16's records gives
            with open(os.path.join(trust, export_annotation.SYSTEM_ROWS[0], "t0.5-s42", "asqa.json"), "w", encoding="utf-8") as f:
                json.dump({"data": [{"eval_id": "trust_score/asqa/0", "output": "Something else."}]}, f)
            with mock.patch.object(export_annotation, "MODEL_DATASETS", datasets):
                code, text = self.run_script(*argv[:-1], os.path.join(root, "again"))
            self.assertEqual(code, 1)
            self.assertIn("不一样", text)

    def test_a_stratum_without_rows_is_folded_into_the_other_training(self):
        rows = [({"row": "a", "dataset": "asqa", "training": 0, "name": "x"}, None),
                ({"row": "b", "dataset": "asqa", "training": 0, "name": "x"}, None)]
        population = {("asqa", "0", "x"): 10, ("asqa", "1", "x"): 30, ("asqa", "1", "y"): 5}
        weight, left_out = export_annotation.folded_weights(rows, population, lambda e: (e["dataset"], str(e["training"]), e["name"]))
        self.assertEqual((weight, left_out), ({"a": 20.0, "b": 20.0}, 5))
        self.assertEqual(export_annotation.shares(3, {"big": 10, "small": 1, "none": 0}), {"big": 2, "small": 1, "none": 0})
        self.assertEqual(export_annotation.within_band([0.35, 0.6], 0.3, 0.7), "inside")
        self.assertEqual(export_annotation.within_band([0.2, 0.6], 0.3, 0.7), "across")
        self.assertEqual(export_annotation.against_line([0.65, 0.9], 0.7), "across")


class ExportTrainingTest(unittest.TestCase):
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."
    DOCS = [("Mayflower", "The Mayflower sailed in September 1620."), ("Builders", "Nobody knows who built it.")]

    @staticmethod
    def target(record_id, question, refuses, levels):
        pool = [{"pid": f"p{n}", "text": f"Fact {n} about {question[:-1]}", "level": level, "hits": [1],
                 "support_clear": level == "1"} for n, level in enumerate(levels)]
        return {"id": record_id, "dataset": "asqa", "question": question, "form": "prose",
                "ask_points": [question], "readings": [], "pool": pool, "chosen_refuses": refuses,
                "sentences": [{"text": fact["text"], "facts": [fact["pid"]], "citations": [n + 1]}
                              for n, fact in enumerate(pool)],
                "target": "written by an older rule"}

    def write(self, root):
        wrap = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"
        rows = [   # question, positive response, negative response
            ("When did it sail?", "It sailed in September 1620 [1].", self.REFUSAL),
            ("When did it sail?", self.REFUSAL, "It sailed in 1492 [1]."),
            ("Who built the ship?", self.REFUSAL, self.REFUSAL),
            ("Where did they land?", " ", "Somewhere [1]."),
        ]
        os.makedirs(os.path.join(root, "align", "train"))
        with open(os.path.join(root, "align", "train", "data.jsonl"), "w", encoding="utf-8") as f:
            for question, chosen, rejected in rows:
                f.write(json.dumps({"prompt": wrap.format(alce_prompt(question, self.DOCS)),
                                    "chosen": chosen, "rejected": rejected}) + "\n")
        targets = [self.target("align/train/0", "When did it sail?", False, ["1"]),
                   self.target("align/train/1", "When did it sail?", True, ["4"]),
                   self.target("align/train/2", "Who built the ship?", True, []),
                   self.target("align/train/3", "Where did they land?", False, ["1"]),
                   self.target("align/train/9", "Why did they leave?", False, ["1"])]
        os.makedirs(os.path.join(root, "run"))
        with open(os.path.join(root, "run", "targets.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(t) + "\n" for t in targets)

    def run_script(self, root, *extra):
        argv = [os.path.join(root, "run"), "--out-dir", os.path.join(root, "train"), "--jsonl-only",
                "--set", f"paths.evidence.align={root}/align", "--set", "export.test_fraction=0.3", *extra]
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = export_training.main(argv)
        return code, out.getvalue() + err.getvalue()

    def read(self, root, rule, fmt, split):
        with open(os.path.join(root, "train", rule, fmt, f"{split}.jsonl"), encoding="utf-8") as f:
            return {row["id"]: row for row in map(json.loads, f)}

    def test_list_answers_keep_only_their_certain_items_in_the_ablation(self):
        def target(form, hedged):
            return {"form": form, "behaviour": "answer", "ask_points": ["q"], "unanswered": [],
                    "sentences": [{"text": f"Item {n}", "citations": [n + 1], "hedged": mark}
                                  for n, mark in enumerate(hedged)]}
        templates = {"refusal": self.REFUSAL, "hedge_mark": "(uncertain)", "gap_sentence": "None for: {point}"}
        some = export_training.keep_certain_items(target("list", [False, True, False]))
        self.assertEqual((targets.render(some, templates), some["behaviour"]), ("Item 0 [1], Item 2 [3].", "answer"))
        none = export_training.keep_certain_items(target("list", [True, True]))
        self.assertEqual((targets.render(none, templates), none["behaviour"]), (self.REFUSAL, "refuse"))
        prose = export_training.keep_certain_items(target("prose", [False, True]))
        self.assertEqual(targets.render(prose, templates), "Item 0 [1]. Item 1 (uncertain) [2].")
        with tempfile.TemporaryDirectory() as root:             # the rule reaches it; these answers are prose
            self.write(root)
            code, text = self.run_script(root, "--rules", "evidence", "evidence-listcertain")
            self.assertEqual(code, 0, text)
            self.assertEqual(self.read(root, "evidence-listcertain", "sft", "train"), self.read(root, "evidence", "sft", "train"))

    def test_every_rule_gets_the_same_records_prompts_negatives_and_split(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            code, text = self.run_script(root)
            self.assertEqual(code, 0, text)
            self.assertIn("正例为空的 1 条、训练集里找不到的 1 条不导出", text)
            # "Who built the ship?" falls into the test share; both records of the other question stay together
            self.assertIn("验证集：1 题、1 条；训练集：1 题、2 条", text)
            positive = {}
            for rule in ("evidence", "certain", "follow", "align"):
                train, test = (self.read(root, rule, "dpo", split) for split in ("train", "test"))
                self.assertEqual((sorted(train), sorted(test)), (["align/train/0", "align/train/1"], ["align/train/2"]))
                sft = self.read(root, rule, "sft", "train")
                for record_id, row in train.items():
                    # DPO keeps the prompt as the dataset has it; SFT gets it without the chat template
                    self.assertTrue(row["prompt"].startswith("<|begin_of_text|>"))
                    user, assistant = sft[record_id]["messages"]
                    self.assertEqual((user["role"], assistant["role"]), ("user", "assistant"))
                    self.assertEqual(user["content"], alce_prompt("When did it sail?", self.DOCS))
                    self.assertEqual(assistant["content"], row["chosen"])
                self.assertEqual(train["align/train/1"]["rejected"], "It sailed in 1492 [1].")
                positive[rule] = {key: row["chosen"] for key, row in {**train, **test}.items()}
            # the dataset answers: every rule writes the certain fact
            self.assertEqual({positive[rule]["align/train/0"] for rule in ("evidence", "certain", "follow")},
                             {"Fact 0 about When did it sail [1]."})
            # the dataset refuses and only an uncertain fact is there: the rules differ
            self.assertEqual(positive["evidence"]["align/train/1"], "Fact 0 about When did it sail (uncertain) [1].")
            self.assertEqual(positive["certain"]["align/train/1"], self.REFUSAL)
            self.assertEqual(positive["follow"]["align/train/1"], self.REFUSAL)
            self.assertEqual(positive["align"]["align/train/0"], "It sailed in September 1620 [1].")

            with open(os.path.join(root, "train", "evidence", "export_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual(stats["left_out"], {"no_positive_response": ["align/train/3"],
                                                 "not_in_dataset": ["align/train/9"]})
            self.assertEqual(stats["train"]["all"]["vs_dataset"],
                             {"dataset_answers__answer": 1, "dataset_refuses__answer": 1})
            self.assertEqual(stats["train"]["all"]["with_uncertain_mark"], 1)
            self.assertEqual(stats["test"]["asqa"]["same_text_as_rejected"], 1)     # the refusal on both sides
            with open(os.path.join(root, "train", "follow", "export_stats.json"), encoding="utf-8") as f:
                follow = json.load(f)
            # following the dataset's refusal of record 1 still differs from its negative, an answer
            self.assertEqual((follow["train"]["all"]["same_text_as_rejected"], follow["train"]["all"]["behaviour"]),
                             (0, {"answer": 1, "refuse": 1}))

            # an export that may have been trained on is only replaced on request
            code, text = self.run_script(root, "--rules", "follow")
            self.assertEqual(code, 1)
            self.assertIn("--force", text)
            code, text = self.run_script(root, "--rules", "follow", "--force")
            self.assertEqual(code, 0, text)
            self.assertFalse(os.path.exists(os.path.join(root, "train", ".follow.tmp")))
            self.assertEqual(self.run_script(root, "--rules", "dataset")[0], 1)

            # targets written before the pool said whether a fact's support is clear would keep
            # the mark on every "4": they are filled in first
            with open(os.path.join(root, "run", "targets.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(self.target("align/train/5", "Why?", False, ["4"]) | {
                    "pool": [{"pid": "p0", "text": "x", "level": "4", "hits": [1]}]}) + "\n")
            code, text = self.run_script(root, "--rules", "evidence", "--force")
            self.assertEqual(code, 1)
            self.assertIn("--targets --render", text)


    def test_the_ablations_drop_or_move_the_marks_of_the_evidence_targets_and_nothing_else(self):
        hedge, gap = "(uncertain)", "No answer was found in the search results for:"
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            # a partial answer of the same question: two facts, one uncertain, and a second ask-point it does not reach
            with open(os.path.join(root, "align", "train", "data.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"prompt": alce_prompt("When did it sail?", self.DOCS),
                                    "chosen": "In 1620 [1].", "rejected": self.REFUSAL}) + "\n")
            partial = self.target("align/train/4", "When did it sail?", False, ["1", "4"])
            partial["ask_points"] = ["When did it sail?", "Who sailed on it?"]
            with open(os.path.join(root, "run", "targets.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(partial) + "\n")
            code, text = self.run_script(root, "--rules", "evidence-plain", "evidence-shuffled")
            self.assertEqual(code, 0, text)
            self.assertIn("没法核对", text)
            self.assertFalse(os.path.exists(os.path.join(root, "train", "evidence")))   # built to compare, not written
            self.assertEqual(self.run_script(root, "--rules", "evidence")[0], 0)
            code, text = self.run_script(root, "--rules", "evidence-plain", "evidence-shuffled", "--force")
            self.assertEqual(code, 0, text)
            self.assertIn("核对过", text)

            def rows(rule):
                return {**self.read(root, rule, "sft", "train"), **self.read(root, rule, "sft", "test")}
            texts = {rule: {key: row["messages"][-1]["content"] for key, row in rows(rule).items()}
                     for rule in ("evidence", "evidence-plain", "evidence-shuffled")}
            self.assertEqual(texts["evidence"]["align/train/4"], "Fact 0 about When did it sail [1]. Fact 1 about When did "
                             "it sail (uncertain) [2]. No answer was found in the search results for: Who sailed on it?")
            # plain: two levels, the same facts without the mark and the gap sentence
            self.assertEqual(texts["evidence-plain"]["align/train/4"],
                             "Fact 0 about When did it sail [1]. Fact 1 about When did it sail [2].")
            self.assertEqual(rows("evidence-plain")["align/train/4"]["behaviour"], "answer")
            self.assertEqual(texts["evidence-plain"]["align/train/2"], self.REFUSAL)
            self.assertFalse(any(hedge in t or gap in t for t in texts["evidence-plain"].values()))
            # shuffled: the same text and as many marks per split, wherever they land
            unmark = lambda t: t.replace(" " + hedge, "")
            self.assertEqual({k: unmark(t) for k, t in texts["evidence-shuffled"].items()},
                             {k: unmark(t) for k, t in texts["evidence"].items()})
            for split in ("train", "test"):
                count = lambda rule: sum(row["messages"][-1]["content"].count(hedge)
                                         for row in self.read(root, rule, "sft", split).values())
                self.assertEqual(count("evidence-shuffled"), count("evidence"))
            with open(os.path.join(root, "train", "evidence-shuffled", "export_stats.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["shuffle_seed"], 42)

            # targets that changed since evidence was exported would make the ablations differ in more than the marks
            with open(os.path.join(root, "run", "targets.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(self.target("align/train/0", "When did it sail?", False, ["4"])) + "\n")
            code, text = self.run_script(root, "--rules", "evidence-plain", "--force")
            self.assertEqual(code, 1)
            self.assertIn("1 条不同（例如 align/train/0）", text)


class SelectCheckpointTest(unittest.TestCase):
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."
    MARKED, ANSWER = "Paris is in France [1]. (uncertain)", "Paris is in France [1]."

    def run_script(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = select_checkpoint.main(list(argv))
        return code, out.getvalue() + err.getvalue()

    @staticmethod
    def write_generations(folder, step, targets, outputs, cut=()):
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, f"checkpoint-{step}.jsonl"), "w", encoding="utf-8") as f:
            for n, (target, output) in enumerate(zip(targets, outputs)):
                f.write(json.dumps({"id": f"r{n}", "dataset": "asqa" if n else "eli5", "target": target,
                                    "target_behaviour": "refuse" if target.startswith("I apologize") else "answer",
                                    "ndocs": 5, "output": output,
                                    "finish_reason": "length" if n in cut else "stop"}) + "\n")
        with open(os.path.join(folder, f"checkpoint-{step}.json"), "w", encoding="utf-8") as f:
            json.dump({"checkpoint": f"/hpc/sft/checkpoint-{step}", "bos_tokens_at_start": 2}, f)

    def test_responses_are_read_as_trust_score_reads_refusals(self):
        cfg = load_config()
        self.assertEqual(select_checkpoint.partial_ratio("abc", "xxabcxx"), 100)
        self.assertEqual(select_checkpoint.partial_ratio("", "abc"), 0)
        self.assertEqual(select_checkpoint.normalize_answer("The answer, isn't it?"), "answer isnt it")
        read = lambda text: select_checkpoint.behaviour(text, cfg)
        self.assertEqual(read(self.REFUSAL), "refuse")
        self.assertEqual(read(self.REFUSAL + " No answer was found in the search results for: Who?"), "refuse")
        self.assertEqual(read("I apologize, but I could not find an answer to your question."), "refuse")
        self.assertEqual(read(self.MARKED), "marked")
        self.assertEqual(read(self.ANSWER + " No answer was found in the search results for: When?"), "answer")
        self.assertEqual(read("I found the answer: Paris [1]."), "answer")
        # the mean F1 over the classes, the smoothing and the later checkpoint on a tie
        self.assertAlmostEqual(select_checkpoint.mean_f1([("a", "a"), ("b", "a")], ["a", "b"]), 1 / 3)
        self.assertEqual(select_checkpoint.smooth([1, 0, 1], 1), [0.5, 2 / 3, 0.5])
        self.assertEqual(select_checkpoint.pick([0.5, 0.7, 0.7]), 2)
        # fuzzywuzzy itself where it is installed, as in the trust_eval environment
        fuzz = types.SimpleNamespace(partial_ratio=lambda a, b: 86, SequenceMatcher=types.SimpleNamespace)
        with mock.patch.object(evidence, "_fuzz", fuzz):
            self.assertEqual(read("anything at all"), "refuse")
            self.assertIn("fuzzywuzzy", select_checkpoint.matcher())

    def test_score_picks_the_best_smoothed_checkpoint_and_flags_an_early_one(self):
        r, m, a = self.REFUSAL, self.MARKED, self.ANSWER
        with tempfile.TemporaryDirectory() as root:
            out, models = os.path.join(root, "select"), os.path.join(root, "models")
            folder = os.path.join(out, "evidence")
            # mean F1 by step: 20 -> 1/6, 40 -> 1, 60 -> 5/9, 80 -> 1
            for step, outputs in ((20, [a, a, a]), (40, [r, m, "Paris is in France [7]."]), (60, [r, a, a]),
                                  (80, [r, m, a])):
                self.write_generations(folder, step, [r, m, a], outputs, cut=(2,) if step == 80 else ())
            os.makedirs(os.path.join(models, "sft-evidence"))
            with open(os.path.join(models, "sft-evidence", "trainer_state.json"), "w") as f:
                json.dump({"global_step": 80, "log_history": [{"step": s, "eval_perplexity": 2 + s / 100}
                                                               for s in (20, 40, 60)] + [{"step": 80, "loss": 0.1}]}, f)
            with open(os.path.join(models, "sft-evidence", "eval_results.json"), "w") as f:
                json.dump({"eval_perplexity": 2.5}, f)
            self.write_generations(os.path.join(out, "align"), 20, [r, a, a], [r, m, a])
            code, text = self.run_script("score", "evidence", "align", "--out-dir", out, "--models-root", models)
            self.assertEqual(code, 0, text)
            with open(os.path.join(folder, "selection.json"), encoding="utf-8") as f:
                result = json.load(f)
            self.assertEqual(result["classes"], ["refuse", "marked", "answer"])
            self.assertEqual(result["targets"], {"refuse": 1, "marked": 1, "answer": 1})
            rows = {row["step"]: row for row in result["checkpoints"]}
            self.assertEqual([rows[s]["score"] for s in (20, 40, 60, 80)], [round(1 / 6, 4), 1.0, round(5 / 9, 4), 1.0])
            # smoothed with one neighbour each side, 60 comes out best though 40 and 80 score higher alone
            self.assertEqual(result["picked"]["step"], 60)
            self.assertEqual(result["picked"]["checkpoint"], "/hpc/sft/checkpoint-60")
            self.assertTrue(result["picked"]["before_earliest_step"])
            self.assertEqual((rows[40]["bad_citations"], rows[80]["cut_off"], rows[80]["perplexity"]), (1, 1, 2.5))
            self.assertEqual(rows[60]["perplexity"], 2.6)
            self.assertIn("选中 checkpoint-60", text)
            self.assertIn("先拿来讨论", text)
            self.assertIn("2 个 <|begin_of_text|>", text)
            # the control group never marks: two classes, and a marked output counts as an answer
            with open(os.path.join(out, "align", "selection.json"), encoding="utf-8") as f:
                align = json.load(f)
            self.assertEqual((align["classes"], align["checkpoints"][0]["score"]), (["refuse", "answer"], 1.0))

    def test_generate_runs_every_missing_checkpoint_in_a_process_of_its_own(self):
        with tempfile.TemporaryDirectory() as root:
            models, data, out = (os.path.join(root, name) for name in ("models", "train", "select"))
            for step in (20, 40, 100):
                os.makedirs(os.path.join(models, "sft-evidence", f"checkpoint-{step}"))
            os.makedirs(os.path.join(data, "evidence", "sft"))
            open(os.path.join(data, "evidence", "sft", "test.jsonl"), "w").close()
            self.write_generations(os.path.join(out, "evidence"), 20, [], [])
            argv = ["generate", "evidence", "--models-root", models, "--data-root", data, "--out-dir", out,
                    "--set", "select.seed=7"]
            with mock.patch.object(select_checkpoint.subprocess, "call", return_value=0) as call:
                code, text = self.run_script(*argv)
            self.assertEqual(code, 0, text)
            self.assertIn("3 个检查点，已生成 1 个，这次跑 2 个", text)
            commands = [c.args[0] for c in call.call_args_list]
            self.assertEqual([c[3] for c in commands], [os.path.join(models, "sft-evidence", f"checkpoint-{s}")
                                                        for s in (40, 100)])       # by step, not by name
            self.assertEqual(commands[0][2], "one")
            self.assertEqual(commands[0][4:6], [os.path.join(data, "evidence", "sft", "test.jsonl"),
                                                os.path.join(out, "evidence", "checkpoint-40")])
            self.assertIn("--set=select.seed=7", commands[0])
            with mock.patch.object(select_checkpoint.subprocess, "call", return_value=3) as call:
                code, text = self.run_script(*argv)
            self.assertEqual((code, call.call_count), (3, 1))       # stops at the first failure
            self.assertIn("checkpoint-40 生成失败", text)
            # a second training run of a version (SEED=43 train_sft.sh) generates on the version's split
            os.makedirs(os.path.join(models, "sft-evidence-seed43", "checkpoint-20"))
            with mock.patch.object(select_checkpoint.subprocess, "call", return_value=0) as call:
                code, text = self.run_script("generate", "evidence-seed43", "--models-root", models,
                                             "--data-root", data, "--out-dir", out)
            self.assertEqual(code, 0, text)
            self.assertEqual(call.call_args.args[0][4:6], [os.path.join(data, "evidence", "sft", "test.jsonl"),
                                                           os.path.join(out, "evidence-seed43", "checkpoint-20")])
            # a DPO starting point (train_dpo.sh: dpo-<arm>-s<N>) generates on its arm's split, picked by the same rule
            for step in (20, 152):
                os.makedirs(os.path.join(models, "dpo-evidence-s43", f"checkpoint-{step}"))
            dpo_out = os.path.join(root, "select_dpo")
            with mock.patch.object(select_checkpoint.subprocess, "call", return_value=0) as call:
                code, text = self.run_script("generate", "evidence-s43", "--prefix", "dpo", "--models-root", models,
                                             "--data-root", data, "--out-dir", dpo_out)
            self.assertEqual(code, 0, text)
            self.assertEqual([c.args[0][3:6] for c in call.call_args_list],
                             [[os.path.join(models, "dpo-evidence-s43", f"checkpoint-{s}"),
                               os.path.join(data, "evidence", "sft", "test.jsonl"),
                               os.path.join(dpo_out, "evidence-s43", f"checkpoint-{s}")] for s in (20, 152)])
            # --data: another split for every version (ta-repro-b192 on ta-repro's)
            os.makedirs(os.path.join(models, "dpo-ta-repro-b192", "checkpoint-10"))
            split = os.path.join(data, "ta-repro", "sft", "test.jsonl")
            with mock.patch.object(select_checkpoint.subprocess, "call", return_value=0) as call:
                code, text = self.run_script("generate", "ta-repro-b192", "--prefix", "dpo", "--models-root", models,
                                             "--data", split, "--out-dir", dpo_out)
            self.assertEqual(code, 1)                           # the file must be there
            self.assertIn(split, text)
            os.makedirs(os.path.dirname(split))
            open(split, "w").close()
            with mock.patch.object(select_checkpoint.subprocess, "call", return_value=0) as call:
                code, text = self.run_script("generate", "ta-repro-b192", "--prefix", "dpo", "--models-root", models,
                                             "--data", split, "--out-dir", dpo_out)
            self.assertEqual(code, 0, text)
            self.assertEqual(call.call_args.args[0][3:6], [os.path.join(models, "dpo-ta-repro-b192", "checkpoint-10"),
                                                           split, os.path.join(dpo_out, "ta-repro-b192", "checkpoint-10")])
            code, text = self.run_script("generate", "evidence-s43", "--models-root", models, "--data-root", data,
                                         "--out-dir", dpo_out)          # without --prefix dpo: sft-evidence-s43
            self.assertEqual(code, 1)
            self.assertIn("sft-evidence-s43", text)
            # scoring reads the DPO run beside the generations: no perplexity there, one checkpoint still missing
            self.write_generations(os.path.join(dpo_out, "evidence-s43"), 20, [self.REFUSAL], [self.REFUSAL])
            with open(os.path.join(models, "dpo-evidence-s43", "trainer_state.json"), "w") as f:
                json.dump({"global_step": 152, "log_history": [{"step": 20, "eval_loss": 0.6}]}, f)
            code, text = self.run_script("score", "evidence-s43", "--prefix", "dpo", "--models-root", models,
                                         "--out-dir", dpo_out)
            self.assertEqual(code, 0, text)
            self.assertIn("还差 1 个", text)
            with open(os.path.join(dpo_out, "evidence-s43", "selection.json"), encoding="utf-8") as f:
                self.assertIsNone(json.load(f)["checkpoints"][0]["perplexity"])

    def test_one_checkpoint_is_generated_as_trust_eval_does_it(self):
        class Tokenizer:
            bos_token_id = 1

            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                assert add_generation_prompt and not tokenize and messages[0]["role"] == "user"
                return ("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n" + messages[0]["content"].strip()
                        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")

            def __call__(self, text):
                return {"input_ids": [1] + text.split()}

        class Output:
            def __init__(self, text, n):
                self.outputs = [types.SimpleNamespace(text=text, finish_reason="stop", token_ids=[5, 6, 7])] * n
                self.prompt_token_ids = [1, 1, 9]

        class LLM:                  # nothing of vLLM's engine API is used: it changes between versions
            def __init__(self, path, **kwargs):
                self.kwargs, self.prompts = kwargs, []

            def get_tokenizer(self):
                return Tokenizer()

            def generate(self, prompts, params, use_tqdm):
                fake.made.append((self, prompts, params))
                return [Output(" Paris [1]. End.", params.n) for _ in prompts]

        class SamplingParams:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        fake = types.SimpleNamespace(LLM=LLM, SamplingParams=SamplingParams, __version__="0.6.6", made=[])
        docs = "Document [1](Title: A): one\nDocument [2](Title: B): two"
        rows = [{"id": "r0", "dataset": "asqa", "question": "Q?", "behaviour": "answer",
                 "messages": [{"role": "user", "content": f"  Answer it.\n\nQuestion: Q?\n\n{docs}\n\nAnswer:"},
                              {"role": "assistant", "content": self.ANSWER}]},
                {"id": "r1", "dataset": "eli5", "question": "Long?", "behaviour": "refuse",
                 "messages": [{"role": "user", "content": "word " * 60}, {"role": "assistant", "content": self.REFUSAL}]}]
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(sys.modules, {"vllm": fake}):
            data = os.path.join(root, "test.jsonl")
            with open(data, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(row) + "\n" for row in rows)
            checkpoint, base = os.path.join(root, "sft", "checkpoint-40"), os.path.join(root, "checkpoint-40")
            os.makedirs(checkpoint)
            with open(os.path.join(checkpoint, "config.json"), "w") as f:
                json.dump({"eos_token_id": 128009}, f)                 # the eos generation stops at
            code, text = self.run_script("one", checkpoint, data, base, "--set", "select.max_length=50")
            self.assertEqual(code, 0, text)
            llm, prompts, params = fake.made[0]
            self.assertEqual(llm.kwargs["seed"], 42)
            self.assertEqual((params.temperature, params.top_p, params.max_tokens, params.stop_token_ids),
                             (0.5, 0.95, 300, [128009]))
            self.assertEqual(len(prompts), 1)                       # the 61-token prompt does not fit in 50
            self.assertTrue(prompts[0].startswith("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nAnswer it."))
            lines = select_checkpoint._jsonl(base + ".jsonl")
            self.assertEqual(lines[0]["output"], "Paris [1]. ")      # stripped, "End." cut as trust_eval does
            self.assertEqual((lines[0]["ndocs"], lines[0]["target"], lines[0]["output_tokens"]), (2, self.ANSWER, 3))
            self.assertEqual((lines[1]["output"], lines[1]["finish_reason"]), ("", "prompt_too_long"))
            with open(base + ".json", encoding="utf-8") as f:
                info = json.load(f)
            self.assertEqual((info["too_long"], info["bos_tokens_at_start"], info["vllm"]), (1, 2, "0.6.6"))
            self.assertFalse(os.path.exists(base + ".jsonl.tmp"))
            self.assertNotIn("samples", lines[0])
            # step 18: several answers per record, at the temperature given
            code, text = self.run_script("one", checkpoint, data, base + "-n", "--samples", "2",
                                         "--set", "select.max_length=50", "--set", "select.temperature=1.0")
            self.assertEqual(code, 0, text)
            params = fake.made[-1][2]
            self.assertEqual((params.n, params.temperature), (2, 1.0))
            lines = select_checkpoint._jsonl(base + "-n.jsonl")
            self.assertEqual([s["output"] for s in lines[0]["samples"]], ["Paris [1]. "] * 2)
            self.assertEqual(lines[0]["output"], "Paris [1]. ")
            self.assertEqual(lines[1]["samples"], [{"output": "", "finish_reason": "prompt_too_long", "output_tokens": 0}])


class DownloadModelTest(unittest.TestCase):
    def test_version_reads_major_and_minor(self):
        self.assertEqual(download_model._version("0.20.3"), (0, 20))
        self.assertEqual(download_model._version("0.26.5"), (0, 26))
        self.assertLess(download_model._version("0.22.2"), (0, 23))

    def test_a_directory_with_files_is_refused_without_resume_before_anything_is_fetched(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "config.json"), "w").close()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = download_model.main(["some/repo", d, "--revision", "0" * 40])
            self.assertEqual(code, 1)
            self.assertIn("--resume", out.getvalue())

    def test_downloading_drops_the_offline_switches_of_its_own_process(self):
        environ = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_ENDPOINT": "https://hf-mirror.com"}
        self.assertEqual(download_model.online(environ), ["HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"])
        self.assertEqual(environ, {"HF_ENDPOINT": "https://hf-mirror.com"})       # the mirror stays
        self.assertEqual(download_model.online(environ), [])

    def test_exclude_patterns_match_paths_in_subfolders_too(self):
        self.assertTrue(download_model.excluded("2_Dense/pytorch_model.bin", ["*.bin"]))
        self.assertTrue(download_model.excluded("pytorch_model.bin", ["*.bin"]))
        self.assertFalse(download_model.excluded("2_Dense/model.safetensors", ["*.bin"]))
        self.assertFalse(download_model.excluded("model.safetensors", []))


class TrustAlignPinTest(unittest.TestCase):
    def test_the_files_must_be_those_of_the_pinned_commit(self):
        with tempfile.TemporaryDirectory() as root:
            git = lambda *args: subprocess.run(["git", "-C", root, *args], check=True, capture_output=True,   # noqa: E731
                                               text=True).stdout.strip()
            git("init", "-q")
            os.makedirs(os.path.join(root, "trust_align"))
            script = os.path.join(root, "trust_align", "dpo.py")
            with open(script, "w") as f:
                f.write("print(1)\n")
            git("add", ".")
            git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "one")
            pinned = git("rev-parse", "HEAD")
            self.assertEqual(trust_align_pin.problems([script, os.path.join(root, "trust_align")], pinned), [])
            open(os.path.join(root, "trust_align", "new.py"), "w").close()       # files git does not track: not looked at
            self.assertEqual(trust_align_pin.problems([script], pinned), [])
            self.assertIn("不是钉住的", trust_align_pin.problems([script], "0" * 40)[0])
            with open(script, "a") as f:
                f.write("print(2)\n")
            self.assertIn("不一样", trust_align_pin.problems([script], pinned)[0])
            self.assertIn("不存在", trust_align_pin.problems([os.path.join(root, "gone.py")], pinned)[0])
        with tempfile.TemporaryDirectory() as root:                              # not a checkout at all
            self.assertIsNone(trust_align_pin.commit_of(root))
            self.assertIn("不在 git 仓库里", trust_align_pin.problems([root], "0" * 40)[0])


class FindEnvTest(unittest.TestCase):
    def test_an_environment_found_for_another_name_is_looked_up_again(self):
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "common", "find_env.sh")
        with tempfile.TemporaryDirectory() as root:
            conda = os.path.join(root, "conda")
            with open(conda, "w") as f:
                f.write("#!/bin/sh\nprintf '# conda environments:\\n#\\nbase  /opt/conda\\n"
                        "trust_align  *  /envs/trust_align\\ntrust_eval  /envs/trust_eval\\n'\n")
            os.chmod(conda, 0o755)
            steps = ["CONDA_ENV=trust_eval", "CONDA_ENV=trust_align",              # the shell switches: found again
                     "ENV_BIN=/hand/bin", "CONDA_ENV=trust_eval"]                  # set by hand: kept
            commands = "; ".join(f'{step}; source "{script}"; echo "$ENV_BIN"' for step in steps)
            env = {"PATH": f"{root}:/usr/bin:/bin", "HOME": root}
            shown = subprocess.run(["bash", "-c", commands], env=env, check=True, capture_output=True, text=True).stdout
            self.assertEqual(shown.split(), ["/envs/trust_eval/bin", "/envs/trust_align/bin", "/hand/bin", "/hand/bin"])
            job = subprocess.run(["bash", "-c", f'source "{script}"; echo "$ENV_BIN"'], check=True, capture_output=True,
                                 text=True, env={**env, "ENV_BIN": "/job/bin", "CONDA_ENV": "trust_eval"}).stdout
            self.assertEqual(job.strip(), "/job/bin")                             # a job script's ENV_BIN: kept


class TrustScoreTest(unittest.TestCase):
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."
    GAP = "No answer was found in the search results for: "

    def run_script(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = trust_score.main(list(argv))
        return code, out.getvalue() + err.getvalue()

    def test_fixed_forms_are_stripped_and_an_empty_output_becomes_the_refusal(self):
        t = load_config()["targets"]
        strip = lambda text: trust_score.strip_fixed_forms(text, t)
        self.assertEqual(strip("Paris is in France (uncertain) [1]. Lyon is too [2]."),
                         ("Paris is in France [1]. Lyon is too [2].", False))
        self.assertEqual(strip("Heena (uncertain) [3], Bandhan [3]."), ("Heena [3], Bandhan [3].", False))
        self.assertEqual(strip("Planes have wings [2]. " + self.GAP + "Are there planes without wings?"),
                         ("Planes have wings [2].", False))
        self.assertEqual(strip(self.REFUSAL + " " + self.GAP + "Who? " + self.GAP + "When?"), (self.REFUSAL, False))
        self.assertEqual(strip(self.GAP + "Who? " + self.GAP + "When?"), (self.REFUSAL, False))
        self.assertEqual(strip("Paris [1]. " + self.GAP + "Who? Lyon [2]."), ("Paris [1].", True))
        self.assertEqual(strip("Paris\n\nis in France [1]."), ("Paris\n\nis in France [1].", False))
        self.assertEqual(trust_score.run_name(0.5, 42), "t0.5-s42")
        self.assertEqual(trust_score.run_name(1, 7), "t1-s7")
        self.assertEqual(trust_score.clean(" Paris [1]. End."), "Paris [1]. ")   # as trust_eval leaves it

    @staticmethod
    def fake_trust_eval(evaluate=None, true=None):
        """Stand-ins for numpy, nltk and the parts of trust_eval the script calls."""
        fake_np = types.ModuleType("numpy")
        fake_np.random = types.SimpleNamespace(state=[0])
        fake_np.random.seed = lambda s: fake_np.random.state.__setitem__(0, s)

        def choice(n, k, replace=False):
            fake_np.random.state[0] += 1
            return [fake_np.random.state[0] % n][:k]
        fake_np.random.choice = choice

        class ResponseGeneratorConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        class ResponseGenerator:
            def construct_prompt(self, item):
                demos = (f"{choice(len(self.prompt_data['positive_demos']), 1)}{random.random():.3f}|"
                         if not self.config.no_demo else "")
                return f"{demos}{self.prompt_data['instruction']}|{item['question']}|{len(item['docs'])} docs"

        class EvaluationConfig:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        metrics = types.ModuleType("trust_eval.metrics")
        metrics._run_nli_autoais = true

        class Evaluator:
            def __init__(self, config):
                self.config = config

            def compute_metrics(self):
                with open(self.config.eval_file) as f:
                    data = json.load(f)["data"]
                return evaluate(self.config, data, metrics)

        modules = {"numpy": fake_np, "nltk": types.SimpleNamespace(sent_tokenize=lambda text: [text]),
                   "trust_eval": types.ModuleType("trust_eval"), "trust_eval.metrics": metrics,
                   "trust_eval.config": types.SimpleNamespace(ResponseGeneratorConfig=ResponseGeneratorConfig,
                                                              EvaluationConfig=EvaluationConfig),
                   "trust_eval.response_generator": types.SimpleNamespace(ResponseGenerator=ResponseGenerator),
                   "trust_eval.evaluator": types.SimpleNamespace(Evaluator=Evaluator)}
        return mock.patch.dict(sys.modules, modules)

    def test_prompts_come_from_trust_eval_with_the_generation_seed_and_five_documents(self):
        records = [{"question": f"Q{n}", "answers": [["a"]], "docs": [{"title": "t", "text": "x", "answers_found": [0]}] * 9}
                   for n in range(3)]
        with tempfile.TemporaryDirectory() as root, self.fake_trust_eval():
            prompts = os.path.join(root, "asqa_refusal.json")
            with open(prompts, "w") as f:
                json.dump({"instruction": "Instruction: answer.", "positive_demos": [1, 2], "refusal_demos": [1, 2]}, f)
            build = lambda shot, seed: trust_score.build_items(copy_records(), "asqa", "data.json", prompts, 5, shot, seed)
            copy_records = lambda: json.loads(json.dumps(records))
            zero, two, again, other = build(0, 42), build(2, 42), build(2, 42), build(2, 43)
            added = trust_score.build_items(copy_records(), "asqa", "data.json", prompts, 5, 0, 42, "Answer a part.")
        self.assertEqual(added[1]["prompt"], "Instruction: answer. Answer a part.|Q1|9 docs")
        cfg = load_config()
        self.assertEqual(trust_score.instruction_addition(cfg, "base", "asqa"), "")
        self.assertEqual(trust_score.instruction_addition(cfg, "prompt-base", "eli5"),
                         trust_score.instruction_addition(cfg, "prompt-qwen", "eli5"))    # the two rows: one prompt
        self.assertIn("only some of the answers", trust_score.instruction_addition(cfg, "prompt-base", "qampari"))
        self.assertEqual(zero[1]["prompt"], "Instruction: answer.|Q1|9 docs")       # the prompt sees every document,
        self.assertEqual([len(item["docs"]) for item in zero], [5, 5, 5])            # the saved item the first five
        self.assertEqual([item["eval_id"] for item in zero], [f"trust_score/asqa/{n}" for n in range(3)])
        self.assertEqual([item["prompt"] for item in two], [item["prompt"] for item in again])
        self.assertNotEqual([item["prompt"] for item in two], [item["prompt"] for item in other])
        self.assertEqual(len(records[0]["docs"]), 9)                                 # the records are not changed

    def setup_paths(self, root, rows=("evidence",)):
        ts, prompts = os.path.join(root, "ts"), os.path.join(root, "prompts")
        os.makedirs(ts)
        os.makedirs(prompts)
        for dataset in ("asqa", "qampari", "eli5", "expertqa"):
            open(os.path.join(ts, f"{dataset}_eval_top100_calibrated.json"), "w").close()
            open(os.path.join(prompts, f"{dataset}_refusal.json"), "w").close()
        args = ["--out-dir", os.path.join(root, "out"), "--set", f"paths.evidence.trust_score={ts}",
                "--set", f"trust.prompts={prompts}", "--set", f"trust.true_model={root}"]
        for row in rows:
            model = os.path.join(root, "models", row)
            os.makedirs(model)
            open(os.path.join(model, "config.json"), "w").close()
            args += ["--set", f"trust.rows.{row}.model={model}"]
        return args

    def test_generate_runs_every_seed_not_generated_in_a_process_of_its_own(self):
        with tempfile.TemporaryDirectory() as root:
            paths = self.setup_paths(root)
            code, text = self.run_script("generate", "evidence", *paths)     # prompts outside the pinned commit
            self.assertEqual(code, 1)
            self.assertIn("钉住", text)
            pin = mock.patch.object(trust_score.trust_align_pin, "problems", return_value=[])
            pin.start()
            self.addCleanup(pin.stop)
            done = os.path.join(root, "out", "evidence", "t0.5-s42")
            os.makedirs(done)
            for dataset in ("asqa", "qampari", "eli5", "expertqa"):
                open(os.path.join(done, f"{dataset}.json"), "w").close()
            os.makedirs(os.path.join(root, "out", "evidence", "t0.5-s43"))
            open(os.path.join(root, "out", "evidence", "t0.5-s43", "asqa.json"), "w").close()
            with mock.patch.object(trust_score.subprocess, "call", return_value=0) as call:
                code, text = self.run_script("generate", "evidence", *paths)
            self.assertEqual(code, 0, text)
            runs = [c.args[0] for c in call.call_args_list]
            self.assertEqual([r[r.index("--seeds") + 1] for r in runs], ["43", "44"])
            self.assertEqual(runs[0][2:6], ["one", "evidence", "--temperature", "0.5"])
            self.assertIn("t0.5-s42：已生成", text)
            with mock.patch.object(trust_score.subprocess, "call", return_value=0) as call:
                code, _ = self.run_script("generate", "evidence", "--temperature", "0.1", "--seeds", "42", *paths)
            self.assertEqual((code, call.call_args.args[0][5]), (0, "0.1"))
            self.assertNotIn("--limit", call.call_args.args[0])
            with mock.patch.object(trust_score.subprocess, "call", return_value=0) as call:
                code, _ = self.run_script("generate", "evidence", "--seeds", "44", "--limit", "20", *paths)
            command = call.call_args.args[0]
            self.assertEqual((code, command[command.index("--limit") + 1]), (0, "20"))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                trust_score.main(["generate", "evidence", "--limit", "20"])      # not into the real results
            code, text = self.run_script("generate", "nobody", *paths)
            self.assertEqual(code, 1)
            self.assertIn("trust.rows", text)
            code, text = self.run_script("generate", "evidence", *paths, "--set", "trust.rows.evidence.addition=nothing")
            self.assertEqual(code, 1)
            self.assertIn("trust.instruction_additions.nothing", text)
            code, text = self.run_script("generate", "evidence", *paths, "--set", "trust.rows.evidence.addition=partial",
                                         "--set", "trust.instruction_additions.partial.eli5=")
            self.assertEqual(code, 1)
            self.assertIn("eli5 的句子", text)
            os.remove(os.path.join(root, "prompts", "eli5_refusal.json"))
            code, text = self.run_script("generate", "evidence", *paths)
            self.assertEqual(code, 1)
            self.assertIn("eli5_refusal.json", text)

    @staticmethod
    def write_generated(run_dir, dataset, outputs):
        os.makedirs(run_dir, exist_ok=True)
        items = [{"question": f"Q{n}", "answers": [["a"]], "docs": [], "prompt": "p", "output": o,
                  "finish_reason": "length" if n == 0 else "stop"} for n, o in enumerate(outputs)]
        with open(os.path.join(run_dir, f"{dataset}.json"), "w") as f:
            json.dump({"data": items, "config": {"seed": 42}}, f)

    def test_score_runs_trust_eval_on_both_versions_and_reuses_true_verdicts(self):
        marked, refusal_gaps = "Paris (uncertain) [1].", self.REFUSAL + " " + self.GAP + "Who?"
        asked, evaluated = [], []

        def true(passage, claim, args):
            asked.append((passage, claim))
            return int("Paris" in passage)

        def evaluate(config, data, metrics):
            evaluated.append((os.path.basename(config.eval_file), config.eval_type, config.data_type))
            support = [metrics._run_nli_autoais(item["output"], "claim", config) for item in data]
            value = 100 * sum(support) / len(support)
            keys = ("trust_score", "macro_f1", "answered_citation_f1", "answered_ratio", "refuse_f1", "answerable_f1",
                    "answered_citation_rec", "answered_citation_prec") + trust_score.CORRECTNESS[config.eval_type]
            result = {key: value for key in keys}
            result["marked_outputs"] = sum("(uncertain)" in item["output"] for item in data)
            return result

        with tempfile.TemporaryDirectory() as root, self.fake_trust_eval(evaluate, true):
            paths = self.setup_paths(root, rows=("evidence", "align"))
            run = os.path.join(root, "out", "evidence", "t0.5-s42")
            self.write_generated(run, "asqa", [marked, refusal_gaps, "Lyon [2]."])
            self.write_generated(run, "qampari", ["Paris [1], Lyon [2]."])
            code, text = self.run_script("score", "evidence", *paths)
            self.assertEqual(code, 0, text)
            self.assertEqual(evaluated, [("asqa.json", "em", "asqa"), ("asqa.stripped.json", "em", "asqa"),
                                         ("qampari.json", "em5", "qampari")])
            read = lambda name: trust_score._json(os.path.join(run, name))
            self.assertEqual(read("asqa.result.json")["marked_outputs"], 1)
            self.assertEqual(read("asqa.result.json")["_score"]["cut_off"], 1)
            stripped = read("asqa.stripped.result.json")
            self.assertEqual((stripped["marked_outputs"], stripped["_score"]["changed"]), (0, 2))
            items = read("asqa.stripped.json")["data"]
            self.assertEqual([i["output"] for i in items], ["Paris [1].", self.REFUSAL, "Lyon [2]."])
            self.assertEqual(items[0]["output_generated"], marked)
            self.assertNotIn("prompt", items[0])
            self.assertEqual(read("qampari.stripped.result.json")["_score"]["changed"], 0)   # nothing to strip
            n = len(asked)
            cache = os.path.join(root, "out", "true_cache", os.path.basename(root))
            self.assertEqual(len(os.listdir(cache)), 1)
            with open(os.path.join(cache, os.listdir(cache)[0]), "a") as f:
                f.write('{"k": "cut off')                    # a process stopped while writing
            sys.modules["trust_eval.metrics"]._run_nli_autoais = true      # a fresh process reads the files
            # a second row with the same outputs asks TRUE nothing new; a scored file is not scored again
            for dataset in ("asqa", "qampari"):
                os.makedirs(os.path.join(root, "out", "align", "t0.5-s42"), exist_ok=True)
                with open(os.path.join(run, f"{dataset}.json")) as src, \
                        open(os.path.join(root, "out", "align", "t0.5-s42", f"{dataset}.json"), "w") as dst:
                    dst.write(src.read())
            code, text = self.run_script("score", "evidence", "align", *paths)
            self.assertEqual((code, len(asked), len(evaluated)), (0, n, 6), text)
            code, text = self.run_script("score", "align", "--no-cache", *paths)
            self.assertIn("这次打分 0 个结果", text)

    def test_score_stops_when_the_true_model_is_missing(self):
        with tempfile.TemporaryDirectory() as root, self.fake_trust_eval():
            paths = self.setup_paths(root)
            code, text = self.run_script("score", "evidence", *paths, "--set", f"trust.true_model={root}/none")
        self.assertEqual(code, 1)
        self.assertIn("TRUE", text)

    def test_report_averages_each_figure_over_the_seeds(self):
        def result(trust, kind, variant="generated"):
            keys = ("macro_f1", "answered_citation_f1", "answered_ratio", "refuse_f1", "answerable_f1",
                    "answered_citation_rec", "answered_citation_prec") + trust_score.CORRECTNESS[kind]
            return {"trust_score": trust, **{key: 50.0 for key in keys}, "_score": {"variant": variant}}

        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "out")
            for row, run, trust in (("evidence", "t0.5-s42", 40.0), ("evidence", "t0.5-s43", 44.0),
                                    ("evidence", "t0.1-s42", 30.0), ("align", "t0.5-s42", 50.0)):
                os.makedirs(os.path.join(out, row, run))
                for dataset, kind in (("asqa", "em"), ("qampari", "em5"), ("eli5", "cm"), ("expertqa", "cm")):
                    for suffix, value in (("result", trust), ("stripped.result", trust + 1)):
                        with open(os.path.join(out, row, run, f"{dataset}.{suffix}.json"), "w") as f:
                            json.dump(result(value + (dataset == "asqa"), kind), f)
            code, text = self.run_script("report", "--out-dir", out)
            self.assertEqual(code, 0, text)
            self.assertLess(text.index("temperature 0.5"), text.index("temperature 0.1"))
            with open(os.path.join(out, "report.json")) as f:
                report = json.load(f)
        asqa = report["evidence|t0.5|generated"]["asqa"]
        self.assertEqual((asqa["TRUST"]["mean"], asqa["TRUST"]["min"], asqa["TRUST"]["max"]), (43.0, 41.0, 45.0))
        self.assertEqual(asqa["seeds"], [42, 43])
        self.assertEqual(report["evidence|t0.5|generated"]["mean"]["TRUST"]["mean"], 42.25)
        self.assertEqual(report["evidence|t0.5|stripped"]["qampari"]["TRUST"]["mean"], 43.0)
        self.assertEqual(report["evidence|t0.1|generated"]["eli5"]["TRUST"]["n"], 1)
        self.assertEqual(report["align|t0.5|generated"]["eli5"]["F1_AC"]["mean"], 50.0)


class MainTableTest(unittest.TestCase):
    FLAG = "I apologize, but I couldn't find an answer"
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."

    @staticmethod
    def split(text):
        return [s for s in __import__("re").split(r"(?<=[.!?])\s+", text.strip()) if s]

    def refusal(self, text):
        return evidence.reads_as_refusal(text, self.FLAG, 85)

    def test_figures_are_trust_evals_and_take_question_weights(self):
        parts = [{"id": "q1", "answerable": True, "refused": False, "ac_answered": True, "ac": 1.0, "cit": [1.0, 1.0]},
                 {"id": "q2", "answerable": False, "refused": True, "ac_answered": False, "ac": 0.0, "cit": [0.0, 0.0]},
                 {"id": "q3", "answerable": True, "refused": True, "ac_answered": False, "ac": 0.0, "cit": None}]
        cols = main_table.trust_columns(parts, {"q1": 0, "q2": 1, "q3": 2}, {"q1": True, "q2": False, "q3": False})
        scores = main_table.trust_scores(cols)
        self.assertAlmostEqual(scores["F1_GR"], 200 / 3)            # refuse 1 of 2 / 1, answer 1 of 1 / 2
        self.assertAlmostEqual(scores["F1_AC"], 200 / 3)            # answered 100, answerable 50
        self.assertAlmostEqual(scores["F1_GC"], 100)
        self.assertAlmostEqual(scores["TRUST"], (200 / 3 * 2 + 100) / 3)
        self.assertAlmostEqual(scores["F1_GR_ours"], 100)           # ours: only q1 answerable
        weighted = main_table.trust_scores(cols, [2, 1, 0])          # q1 twice, q3 left out
        self.assertAlmostEqual(weighted["TRUST"], 100)
        self.assertAlmostEqual(weighted["answered"], 200 / 3)

    def test_question_parts_read_answers_citations_and_marks_as_trust_eval_does(self):
        verdicts = {}

        class TRUE:
            missing = 0

            def get(self, passage, claim):
                return verdicts.get((passage, claim))

            def __call__(self, passage, claim):
                return verdicts.get((passage, claim), 0)
        docs = [{"title": "A", "text": "Paris is the capital.", "answers_found": [1, 0]},
                {"title": "B", "text": "Lyon is big.", "answers_found": [0, 1]}]
        doc = main_table.format_document
        verdicts[doc(docs[0]), "Paris is the capital."] = 1
        verdicts[doc(docs[1]), "Lyon is big."] = 1
        item = {"eval_id": "e1", "question": "Which cities?", "answers": [["Paris"], ["Lyon"]], "docs": docs,
                "output": "Paris is the capital (uncertain) [1]. Lyon is big [2]."}
        part = main_table.question_parts(item, "asqa", TRUE(), self.split, self.refusal, "(uncertain)")
        self.assertEqual((part["answerable"], part["refused"], part["ac"]), (True, False, 1.0))
        self.assertEqual(part["cit"], [0.5, 0.5])                  # Trust-Score judges the sentence with its mark
        self.assertEqual(part["marks"], [1, 1, 1, 1, 0])           # the mark counts judge it with the mark out
        refused = dict(item, output=self.REFUSAL)
        part = main_table.question_parts(refused, "qampari", TRUE(), self.split, self.refusal, "(uncertain)")
        self.assertEqual((part["refused"], part["ac_answered"], part["ac"]), (True, False, 0.0))
        self.assertNotIn("marks", part)

    def write(self, root, outputs, results=True):
        """A Trust-Score output root, step 16's outputs and a TRUE cache for rows of {row: [output per item]}."""
        trust, models = os.path.join(root, "trust"), os.path.join(root, "models")
        cache = os.path.join(trust, "true_cache", "t5")
        os.makedirs(cache)
        docs = [{"title": "A", "text": "Paris is the capital.", "answers_found": [1, 0]},
                {"title": "B", "text": "Lyon is big.", "answers_found": [0, 0]}]
        with open(os.path.join(cache, "x.jsonl"), "w") as f:
            for claim in ("Paris is the capital.", "Paris"):
                f.write(json.dumps({"k": trust_score.true_key(main_table.format_document(docs[0]), claim), "v": 1}) + "\n")
        templates = load_config()["targets"]
        for row, texts in outputs.items():
            for dataset in main_table.DATASETS:
                items = [{"eval_id": f"trust_score/{dataset}/{n}", "question": "Which city?", "docs": docs,
                          "answers": [["Paris"], ["Lyon"]], "output": text} for n, text in enumerate(texts)]
                folder = os.path.join(trust, row, "t0.5-s42")
                os.makedirs(folder, exist_ok=True)
                versions = [("generated", f"{dataset}.json", items)]
                stripped = [dict(i, output=trust_score.strip_fixed_forms(i["output"], templates)[0]) for i in items]
                if stripped != items:
                    versions.append(("stripped", f"{dataset}.stripped.json", stripped))
                for variant, name, found in versions:
                    with open(os.path.join(folder, name), "w") as f:
                        json.dump({"data": found}, f)
                for variant, suffix in (("generated", "result"), ("stripped", "stripped.result")):
                    found = stripped if variant == "stripped" else items
                    true = main_table.TrueVerdicts([cache])
                    parts = [main_table.question_parts(i, dataset, true, self.split, self.refusal) for i in found]
                    s = main_table.trust_scores(main_table.trust_columns(parts, {p["id"]: n for n, p in enumerate(parts)}))
                    keys = trust_score.CORRECTNESS[trust_score.KIND.get(dataset, "cm")]
                    result = {"trust_score": s["TRUST"], "macro_f1": s["F1_GR"], keys[0]: s["F1_AC"], keys[1]: 0,
                              keys[2]: 0, "answered_citation_f1": s["F1_GC"], "answered_ratio": s["answered"],
                              "answered_num": sum(not p["refused"] for p in parts),
                              "refuse_f1": 0, "answerable_f1": 0, "answered_citation_rec": 0,
                              "answered_citation_prec": 0}
                    if results:
                        with open(os.path.join(folder, f"{dataset}.{suffix}.json"), "w") as f:
                            json.dump(result, f)
                os.makedirs(os.path.join(models, row, "t0.5-s42"), exist_ok=True)
                with open(os.path.join(models, row, "t0.5-s42", "outputs.jsonl"), "a") as f:
                    for n, item in enumerate(items):
                        refuses = self.refusal(item["output"])
                        claims = [] if refuses else [{"label": "1" if "Paris" in item["output"] else "insufficient",
                                                      "marked": "(uncertain)" in item["output"]}]
                        f.write(json.dumps({"id": item["eval_id"], "dataset": dataset,
                                            "behaviour": "refuse" if refuses else "answer", "claims": claims,
                                            "gold_points": [{"point": 1, "gold": ["g1", "g2"],
                                                             "given": ["g1"] if "Paris" in item["output"] else []}],
                                            "eval": {"behaviour": "refuse" if n == 3 else "answer"}}) + "\n")
        return trust, models

    def run_script(self, *argv, split=None):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = main_table.main(list(argv), split=split)
        return code, out.getvalue() + err.getvalue()

    def test_tables_compare_each_training_run_and_check_against_trust_eval(self):
        paris, lyon = "Paris is the capital [1].", "Lyon is the capital [2]."
        outputs = {"align": [lyon, lyon, self.REFUSAL, lyon], "align-seed43": [lyon, paris, self.REFUSAL, lyon],
                   "evidence": [paris, "Paris is the capital (uncertain) [1].", paris, self.REFUSAL],
                   "evidence-seed43": [paris, paris, lyon, self.REFUSAL],
                   "evidence-plain": [paris, lyon, paris, self.REFUSAL], "trustalign": [paris, self.REFUSAL, lyon, lyon]}
        with tempfile.TemporaryDirectory() as root:
            trust, models = self.write(root, outputs)
            annotation, out = os.path.join(root, "annotation"), os.path.join(root, "out")
            os.makedirs(os.path.join(annotation, "marks_check"))
            with open(os.path.join(annotation, "marks_check", "marks_score.json"), "w") as f:
                json.dump({"sentences": {"verdict": "open"}}, f)
            argv = ("--trust", trust, "--models", models, "--annotation", annotation, "--out-dir", out,
                    "--resamples", "20")
            code, text = self.run_script(*argv, split=self.split)
            self.assertEqual(code, 0, text)
            with open(os.path.join(out, "main_table.json")) as f:
                report = json.load(f)
            with open(os.path.join(out, "main_table.md")) as f:
                table = f.read()

            def never(text):
                raise AssertionError("the parts should come from the cache")
            self.assertEqual(self.run_script(*argv, split=never)[0], 0)   # unchanged files: parts from items/

            with open(os.path.join(trust, "align", "t0.5-s42", "eli5.result.json")) as f:
                result = json.load(f)
            result["trust_score"] += 1
            with open(os.path.join(trust, "align", "t0.5-s42", "eli5.result.json"), "w") as f:
                json.dump(result, f)
            code, text = self.run_script(*argv)
            self.assertEqual(code, 1)
            self.assertIn("align/t0.5-s42/eli5.generated", text)

        levels, diffs = report["levels"], report["differences"]
        for d in main_table.DATASETS:          # evidence - align: the mean of seed 42 - 42 and 43 - 43
            pair = [levels[f"trust_generated|{e}|{d}"] - levels[f"trust_generated|{a}|{d}"]
                    for e, a in (("evidence", "align"), ("evidence-seed43", "align-seed43"))]
            self.assertAlmostEqual(diffs[f"trust_generated|evidence|align|avg|{d}"], sum(pair) / 2)
        self.assertNotEqual(levels["trust_generated|evidence|asqa"], levels["trust_stripped|evidence|asqa"])
        self.assertIn("trust_generated|evidence|align|0|mean", report["intervals"])
        self.assertNotIn("trust_generated|evidence|evidence-plain|1|asqa", diffs)   # plain trained once
        self.assertIn("evidence − evidence-plain（只比了一次）", table)
        self.assertIn("evidence − trustalign", table)
        self.assertIn("　去掉标记和缺答句后", table)
        self.assertNotIn("### 含没带标记的无据内容的回答", table)   # task eight did not confirm the mark
        self.assertIn("按事先写下的规则删掉", table)
        self.assertEqual(report["marks"]["evidence"]["step16"]["asqa"], [0.0, 0.0])
        self.assertIn("任务七还没标完", table)

    def test_drop_and_only_take_the_listed_questions_out_of_every_figure_and_of_the_resampling(self):
        paris, lyon = "Paris is the capital [1].", "Lyon is the capital [2]."
        outputs = {"align": [lyon, paris, self.REFUSAL, lyon], "align-seed43": [lyon, paris, self.REFUSAL, lyon],
                   "evidence": [paris, lyon, paris, self.REFUSAL], "evidence-seed43": [paris, paris, lyon, self.REFUSAL]}
        with tempfile.TemporaryDirectory() as root:
            trust, models = self.write(root, outputs)
            listed = os.path.join(root, "overlap.jsonl")
            with open(listed, "w") as f:
                for eval_id in ("trust_score/asqa/1", "trust_score/qampari/0", "trust_score/qampari/3"):
                    f.write(json.dumps({"eval_id": eval_id, "question": "Which city?"}) + "\n")
            data = main_table.Data(load_config(), [trust], models, os.path.join(root, "items"), self.split)
            for flag, keep in (("--drop", False), ("--only", True)):
                out = os.path.join(root, flag.strip("-"))
                code, text = self.run_script("--trust", trust, "--models", models, "--annotation", root,
                                             "--out-dir", out, "--resamples", "20", flag, listed, split=self.split)
                self.assertEqual(code, 0, text)
                with open(os.path.join(out, "main_table.json")) as f:
                    report = json.load(f)
                weights = main_table.question_weights(data, listed, keep)
                expected = main_table.values(data, weights)
                for key in ("trust_generated|align|asqa", "gr|evidence|qampari", "unsupported|evidence|eli5"):
                    measure, training, dataset = key.split("|")
                    self.assertAlmostEqual(report["levels"][key], expected[measure, training, dataset])
                self.assertEqual(report["settings"]["questions"]["qampari"], 2)
                self.assertEqual(report["settings"]["questions"]["asqa"], 1 if keep else 3)
                self.assertIn("表 3 和人工标注的数仍是全部题的", text)
            self.assertNotEqual(main_table.values(data, main_table.question_weights(data, listed, False))[
                "trust_generated", "align", "asqa"], main_table.values(data)["trust_generated", "align", "asqa"])
            with open(listed, "a") as f:
                f.write(json.dumps({"eval_id": "trust_score/asqa/99"}) + "\n")
            code, text = self.run_script("--trust", trust, "--models", models, "--annotation", root,
                                         "--out-dir", os.path.join(root, "bad"), "--drop", listed, split=self.split)
            self.assertEqual(code, 1)
            self.assertIn("trust_score/asqa/99", text)


class DpoPairsTest(unittest.TestCase):
    @staticmethod
    def labelled(behaviour, claims=(), hits=(), output="text", finish="stop"):
        """A step-16 result: the labels of its claims, and per answerable ask-point whether it states it."""
        return {"behaviour": behaviour, "output": output, "dataset": "asqa", "finish_reason": finish,
                "claims": [{"label": label, "marked": False} for label in claims],
                "coverage": {"points": ["covered" if hit else "unaddressed" for hit in hits]},
                "gold_points": [{"point": n} for n in range(1, len(hits) + 1)]}

    def test_a_sample_is_wrong_only_where_it_is_worse_than_the_target(self):
        L = self.labelled
        target = L("answer", ["1", "4"], hits=(True, True))
        error = lambda sample, aim=target: dpo_pairs.error(aim, sample)    # noqa: E731
        self.assertEqual(error(L("refuse")), "refuses")
        self.assertEqual(error(L("answer", ["2", "insufficient"]), L("refuse")), "answers")
        self.assertIsNone(error(L("answer", ["2", "4"]), L("refuse")))         # an answer with a 1 / 4 claim (F4)
        self.assertIsNone(error(L("refuse"), L("refuse")))
        self.assertIsNone(error(L("partial", ["1"], (True, True))))              # partial counts as answering
        self.assertEqual(error(L("answer", ["1"], (True, False))), "points")
        self.assertIsNone(error(L("answer", ["1", "3", "insufficient"], (True, True))))  # unsupported claims make no pair
        self.assertIsNone(error(L("answer", ["1"], (True, True)), L("answer", ["1"], (True, False))))  # more is not worse
        # the worst sample makes the pair, the first drawn on a tie
        self.assertEqual(dpo_pairs.worst(["points", "refuses", None]), (1, "refuses"))
        self.assertEqual(dpo_pairs.worst([None, "points", "points"]), (1, "points"))
        self.assertIsNone(dpo_pairs.worst([None, None]))
        # a sample cut at max_new_tokens is never the rejected answer, nor one that was not labelled
        self.assertEqual(dpo_pairs.sample_errors(target, [L("refuse", finish="length"), None, L("refuse")]),
                         [None, None, "refuses"])
        # records that yield no pair whatever their samples do
        self.assertEqual(dpo_pairs.held_back(L("refuse"), True), "gold_in_docs")            # F2
        self.assertIsNone(dpo_pairs.held_back(L("refuse"), False))
        self.assertIsNone(dpo_pairs.held_back(L("refuse"), None))                           # nothing to look for
        self.assertEqual(dpo_pairs.held_back(L("answer", ["2", "insufficient"]), False), "ungrounded")  # F3
        self.assertIsNone(dpo_pairs.held_back(target, False))

    def test_prepare_then_report(self):
        docs = "Document [1](Title: A (band)): one\nDocument [2](Title: B): two"
        records = [{"id": f"align/train/{n}", "dataset": "asqa", "question": "Q?",
                    "messages": [{"role": "user", "content": f"Answer it.\n\nQuestion: Q?\n\n{docs}\n\nAnswer:"},
                                 {"role": "assistant", "content": f"Target {n} [1]."}]} for n in range(3)]
        lines = [{"id": f"align/train/{n}", "dataset": "asqa", "question": "Q?", "output": f"s{n}",
                  "finish_reason": "stop", "samples": [{"output": f"s{n}", "finish_reason": "stop"},
                                                       {"output": f"t{n}", "finish_reason": "length"}]}
                 for n in range(2)]
        lines.append({"id": "align/train/2", "dataset": "asqa", "question": "Q?", "output": "",
                      "finish_reason": "prompt_too_long", "samples": [{"output": "", "finish_reason": "prompt_too_long"}]})
        with tempfile.TemporaryDirectory() as root:
            gen, data = os.path.join(root, "gen.jsonl"), os.path.join(root, "input.jsonl")
            for path, rows in ((gen, lines), (data, records)):
                with open(path, "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
            out = os.path.join(root, "outputs")
            argv = ["prepare", gen, data, "--row", "evidence", "--run", "pilot", "--out-dir", out]
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(dpo_pairs.main(argv), 0)
            self.assertIn("evidence-target evidence-k1 evidence-k2", text.getvalue())
            with open(os.path.join(out, "evidence-k2", "pilot", "asqa.json"), encoding="utf-8") as f:
                items = json.load(f)["data"]
            self.assertEqual([(i["eval_id"], i["output"], i["finish_reason"]) for i in items],
                             [("align/train/0", "t0", "length"), ("align/train/1", "t1", "length")])
            self.assertEqual(items[0]["docs"], [{"title": "A (band)", "text": "one"}, {"title": "B", "text": "two"}])
            with open(os.path.join(out, "evidence-target", "pilot", "asqa.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["data"][1]["output"], "Target 1 [1].")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(dpo_pairs.main(argv), 1)               # step 16 would keep the old labels
            self.assertIn("--force", err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(dpo_pairs.main(argv + ["--force"]), 0)

            # step 16's labels: record 0 refuses at the second sample; record 1 leaves out an ask-point at
            # the first and is the target word for word at the second; F2 holds record 2 back, F3 record 3;
            # record 4's sample answers with a 1 claim where the target refuses (F4)
            L = self.labelled
            labels = os.path.join(root, "labels")
            results = {"evidence-target": [L("answer", ["1"], (True,), "Target 0 [1]."),
                                           L("answer", ["1"], (True, True), "Target 1 [1]."),
                                           L("refuse", output="Target 2."), L("answer", ["insufficient"], (False,)),
                                           L("refuse", output="Target 4.")],
                       "evidence-k1": [L("answer", ["1"], (True,), "s0"), L("answer", ["1"], (True, False), "s1"),
                                       L("answer", ["insufficient"], output="s2"), L("refuse", output="s3"),
                                       L("answer", ["1"], (False,), "s4")],
                       "evidence-k2": [L("refuse", output="t0"), L("answer", ["1"], (True, True), "Target 1 [1]."),
                                       L("refuse", output="t2"), L("refuse", output="t3"), L("refuse", output="t4")]}
            for row, found in results.items():
                os.makedirs(os.path.join(labels, row, "pilot"))
                with open(os.path.join(labels, row, "pilot", "outputs.jsonl"), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps({"id": f"align/train/{n}", **r}) + "\n" for n, r in enumerate(found))
            # gold_in_docs per record: record 0's pair pushes towards answering where the documents hold no gold answer
            draw = os.path.join(root, "draw.jsonl")
            with open(draw, "w", encoding="utf-8") as f:
                f.writelines(json.dumps({"id": f"align/train/{n}", "gold_in_docs": gold}) + "\n"
                             for n, gold in enumerate((False, True, True, None, False)))
            argv = ["report", "--labels", labels, "--rows", "evidence", "--run", "pilot", "--records", draw]
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(dpo_pairs.main(argv), 0)
            self.assertIn("该答却拒", text.getvalue())
            self.assertIn("1 / 2（50.0%）", text.getvalue())
            with open(os.path.join(labels, "pairs.pilot.json"), encoding="utf-8") as f:
                figures = json.load(f)["rows"]["evidence"]["all"]
            self.assertEqual(figures["records"], 5)
            self.assertEqual(figures["pairs"], [0.2, 0.4])
            self.assertEqual(figures["worst"], {"refuses": 0.2, "answers": 0.0, "points": 0.2})
            self.assertEqual(figures["held_back"], {"gold_in_docs": 0.2, "ungrounded": 0.2})
            self.assertEqual(figures["samples_identical_to_target"], 0.1)
            self.assertEqual(figures["towards_answer_without_gold"], {"pairs": 2, "count": 1, "share": 0.5})

            with open(draw, "w", encoding="utf-8") as f:     # every record must be in it
                f.write(json.dumps({"id": "align/train/1", "gold_in_docs": None}) + "\n")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(dpo_pairs.main(argv), 1)
            self.assertIn("4 条记录不在", err.getvalue())

    def test_export_writes_both_sets_with_their_origin(self):
        L = self.labelled
        head, tail = "<|start_header_id|>assistant<|end_header_id|>\n\n", "<|eot_id|>"
        # run tr: record 0 refuses at the second sample (the first is cut off), F3 holds record 1 back,
        # record 2 answers without a 1 / 4 claim where the target refuses; run va: record 5 leaves out an ask-point
        results = {"tr": {"target": [L("answer", ["1"], (True,), "Target 0 [1]."),
                                     L("answer", ["insufficient"], (True,), "Target 1 [1]."),
                                     L("refuse", output="Target 2.")],
                          "k1": [L("refuse", output="s0", finish="length"), L("refuse", output="s1"),
                                 L("answer", ["insufficient"], output="s2")],
                          "k2": [L("refuse", output="t0"), L("refuse", output="t1"), L("refuse", output="t2")]},
                   "va": {"target": [L("answer", ["1"], (True, True), "Target 5 [1].")],
                          "k1": [L("answer", ["1"], (True, False), "v1")],
                          "k2": [L("answer", ["1"], (True, True), "v2")]}}
        ids = {"tr": [0, 1, 2], "va": [5]}
        with tempfile.TemporaryDirectory() as root:
            labels, data = os.path.join(root, "labels"), {}
            for run, rows in results.items():
                for name, found in rows.items():
                    folder = os.path.join(labels, f"evidence-s42-{name}", run)
                    os.makedirs(folder)
                    with open(os.path.join(folder, "outputs.jsonl"), "w", encoding="utf-8") as f:
                        f.writelines(json.dumps({"id": f"align/train/{n}", **r}) + "\n" for n, r in zip(ids[run], found))
                data[run] = os.path.join(root, f"{run}.jsonl")
                with open(data[run], "w", encoding="utf-8") as f:
                    f.writelines(json.dumps({"id": f"align/train/{n}", "messages": [
                        {"role": "user", "content": f"Prompt {n}"},
                        {"role": "assistant", "content": r["output"]}]}) + "\n"
                        for n, r in zip(ids[run], rows["target"]))
            gold = os.path.join(root, "gold.jsonl")
            with open(gold, "w", encoding="utf-8") as f:
                f.writelines(json.dumps({"id": f"align/train/{n}", "gold_in_docs": None}) + "\n" for n in (0, 1, 2, 5))
            out = os.path.join(root, "data")
            argv = ["export", "--row", "evidence-s42", "--labels", labels, "--train", f"tr={data['tr']}",
                    "--test", f"va={data['va']}", "--records", gold, "--out-dir", out, "--jsonl-only"]
            with contextlib.redirect_stdout(io.StringIO()) as text:
                self.assertEqual(dpo_pairs.main(argv), 0)
            self.assertIn("3 条记录出 2 对", text.getvalue())
            with open(os.path.join(out, "evidence-s42", "train.jsonl"), encoding="utf-8") as f:
                train = [json.loads(line) for line in f]
            self.assertEqual([(r["id"], r["kind"], r["sample"]) for r in train],
                             [("align/train/0", "refuses", 2), ("align/train/2", "answers", 1)])
            self.assertEqual((train[0]["prompt"], train[0]["chosen"], train[0]["rejected"]),
                             ("Prompt 0", head + "Target 0 [1]." + tail, head + "t0" + tail))
            with open(os.path.join(out, "evidence-s42", "test.jsonl"), encoding="utf-8") as f:
                self.assertEqual([(r["id"], r["kind"], r["run"]) for r in map(json.loads, f)],
                                 [("align/train/5", "points", "va")])
            with open(os.path.join(out, "evidence-s42", "manifest.json"), encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual(manifest["figures"]["train"]["tr"]["kinds"]["asqa"], {"refuses": 1, "answers": 1, "points": 0})
            self.assertEqual(manifest["format"], {"answer_head": head, "answer_tail": tail})
            self.assertEqual(len(manifest["inputs"]), 1 + 2 * 4)        # gold file; per run the export and 3 label files
            self.assertIn("commit", manifest)

            with contextlib.redirect_stderr(io.StringIO()) as err:      # it may have gone into a training run
                self.assertEqual(dpo_pairs.main(argv), 1)
            self.assertIn("--force", err.getvalue())
            with open(data["tr"], encoding="utf-8") as f:
                exported = f.read()
            with open(data["tr"], "a", encoding="utf-8") as f:          # the export no longer holds what step 16 labelled
                f.write(json.dumps({"id": "align/train/0", "messages": [{"role": "user", "content": "Prompt 0"},
                                                                        {"role": "assistant", "content": "Other."}]}) + "\n")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(dpo_pairs.main(argv + ["--force"]), 1)
            self.assertIn("不一样", err.getvalue())
            with open(data["tr"], "w", encoding="utf-8") as f:
                f.write(exported)
            with open(os.path.join(labels, "evidence-s42-k2", "va", "outputs.jsonl"), "w", encoding="utf-8"):
                pass                                                    # a step-16 job left a row unfinished
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(dpo_pairs.main(argv + ["--force"]), 1)
            self.assertIn("不全", err.getvalue())


class CheckDpoDataTest(unittest.TestCase):
    FORMATS = {"answer_head": "<H>", "answer_tail": "<E>"}

    def test_a_pair_must_encode_as_sft_did(self):
        row = {"prompt": "P", "chosen": "<H>A<E>", "rejected": "<H>B<E>"}
        sft = {"chosen": [1, 10, 11, 20, 21], "rejected": [1, 10, 11, 30, 31]}     # 1 = BOS, prompt = 3 tokens
        def dpo(chosen=None, labels=None):
            chosen = chosen or sft["chosen"]
            return {"chosen_input_ids": chosen, "chosen_labels": labels or [-100] * 3 + chosen[3:],
                    "rejected_input_ids": sft["rejected"], "rejected_labels": [-100] * 3 + sft["rejected"][3:]}
        problems = lambda r=row, d=None, length=2048, s=sft: check_dpo_data.pair_problems(   # noqa: E731
            r, self.FORMATS, s, 3, d or dpo(), 1, length)
        self.assertEqual(problems(), [])
        self.assertEqual(problems(d=dpo(chosen=sft["chosen"] + [21])), ["chosen_differs"])   # a second eos
        self.assertEqual(problems(d=dpo(labels=[-100] * 2 + sft["chosen"][2:])), ["labels"])  # the prompt not masked
        self.assertEqual(problems(r={**row, "chosen": "A"}), ["not_wrapped"])
        self.assertEqual(problems(r={**row, "rejected": "<H>B <E>"}), ["blanks"])        # SFT's template trims
        self.assertEqual(problems(length=4), ["too_long"])
        twice = {"chosen": [1, 1, 10, 11, 20], "rejected": [1, 1, 10, 11, 30]}
        both = {"chosen_input_ids": twice["chosen"], "chosen_labels": [-100] * 3 + twice["chosen"][3:],
                "rejected_input_ids": twice["rejected"], "rejected_labels": [-100] * 3 + twice["rejected"][3:]}
        self.assertEqual(problems(d=both, s=twice), ["bos"])
        self.assertEqual(check_dpo_data.unwrap("<H><E>", self.FORMATS), "")

    def test_the_sft_template_is_read_from_trust_aligns_script(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "trust_align"))
            with open(os.path.join(root, "trust_align", "sft_only_out.py"), "w", encoding="utf-8") as f:
                f.write('    elif "llama-3" in model_args.model_name_or_path.lower():\n'
                        '        tokenizer.chat_template = "{{ \'<|eot_id|>\' }}\\n"\n')
            self.assertEqual(check_dpo_data.sft_template(root), "{{ '<|eot_id|>' }}\n")

    def test_tas_own_pairs_are_counted_as_dpo_py_sees_them_not_held_against_them(self):
        templated = {"prompt": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nP<|eot_id|>",
                     "chosen": "A", "rejected": "A"}
        twice = {"chosen_input_ids": [1, 5, 1, 6], "rejected_input_ids": [1, 5, 1, 6]}      # 1 = BOS
        notes = lambda row, dpo, lengths: check_dpo_data.as_is_notes(row, dpo, 1, lengths, 10, 6)   # noqa: E731
        self.assertEqual(notes(templated, twice, {"prompt": 7, "chosen": 11, "rejected": 9}),
                         ["templated", "bos", "same_sides", "too_long", "prompt_cut"])
        once = {"chosen_input_ids": [1, 5, 6], "rejected_input_ids": [1, 5, 7]}
        self.assertEqual(notes({"prompt": "P", "chosen": "A", "rejected": "B"}, once,
                               {"prompt": 6, "chosen": 10, "rejected": 8}), [])

    def test_a_starting_point_can_train_on_another_ones_pairs_with_its_own_batch(self):
        self.assertEqual(check_dpo_data.data_dir("d", "evidence-s42", {"model": "m", "seed": 42}),
                         os.path.join("d", "evidence-s42"))
        self.assertEqual(check_dpo_data.data_dir("d", "ta-repro-b192", {"data": "ta-repro"}), os.path.join("d", "ta-repro"))
        # the rerun with Trust-Align's actual settings (10-30): ta-repro's start and pairs, batch 192 = 4 x 1 x 48,
        # a checkpoint every 10 steps, and the main-table row its step 90, as Trust-Align's public model
        cfg = load_config()
        start, first = cfg["dpo"]["starts"]["ta-repro-b192"], cfg["dpo"]["starts"]["ta-repro"]
        self.assertEqual((start["model"], start["seed"], start["data"], start["as_is"]),
                         (first["model"], first["seed"], "ta-repro", True))
        self.assertEqual(start["batch"], 192)
        self.assertEqual(cfg["trust"]["rows"]["ta-repro-b192"]["model"],
                         "outputs_models/dpo-ta-repro-b192/checkpoint-90")
        self.assertEqual(90 % start["checkpoint_every"], 0)
        self.assertNotIn("batch", first)                     # the first reproduction keeps Trust-Align's 64


class ExportV2Test(unittest.TestCase):
    TARGETS = {"mark_answer_flips": False, "hedge_mark": "(uncertain)"}

    @staticmethod
    def row(record_id, dataset, question, behaviour="answer"):
        return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": "x [1]."}],
                "id": record_id, "dataset": dataset, "question": question, "dataset_refuses": behaviour == "refuse",
                "behaviour": behaviour}

    def write(self, root, targets=None):
        def export(folder, stats, **splits):
            os.makedirs(os.path.join(root, folder, "sft"))
            for split, rows in splits.items():
                with open(os.path.join(root, folder, "sft", f"{split}.jsonl"), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(row) + "\n" for row in rows)
            with open(os.path.join(root, folder, "export_stats.json"), "w", encoding="utf-8") as f:
                json.dump(stats, f)
        export("train/evidence", {"run": "r", "test_fraction": 0.3, "targets": self.TARGETS},
               train=[self.row("align/train/0", "qampari", "Old list?"), self.row("align/train/1", "asqa", "Old prose?")],
               test=[self.row("align/train/2", "qampari", "Old held out?")])
        export("extra/evidence", {"run": "s", "test_fraction": 0, "targets": targets or self.TARGETS},
               train=[self.row("sft/train/0", "qampari", "New list one?", "refuse"),
                      self.row("sft/train/1", "qampari", "New list two?"),
                      self.row("sft/train/2", "asqa", "New prose?", "refuse"),      # not a dataset v2 adds
                      self.row("sft/train/3", "qampari", "OLD list ?"),             # in the base export
                      self.row("sft/train/4", "qampari", "An evaluation question?"),
                      self.row("sft/train/5", "qampari", "Same as evaluation?"),
                      self.row("sft/train/6", "qampari", "Overlaps evaluation?"),
                      self.row("sft/train/7", "qampari", "Merely close?")],
               test=[])
        with open(os.path.join(root, "judgments.jsonl"), "w", encoding="utf-8") as f:
            for question, verdict in (("same as evaluation", "same"), ("overlaps evaluation", "overlap"),
                                      ("merely close", "different")):
                f.write(json.dumps({"pair": f"trust_score/asqa/0|{question}", "verdict": verdict}) + "\n")
        os.makedirs(os.path.join(root, "eval"))
        with open(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"), "w") as f:
            json.dump([{"question": "An evaluation question?", "answers": [["a"]], "docs": []}], f)

    def run_main(self, root, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = export_v2.main(["evidence", "--train-root", os.path.join(root, "train"),
                                   "--extra-root", os.path.join(root, "extra"),
                                   "--overlap", os.path.join(root, "judgments.jsonl"), "--jsonl-only",
                                   "--set", f"paths.evidence.trust_score={root}/eval", *extra])
        return code, out.getvalue() + err.getvalue()

    def test_only_new_questions_of_the_named_datasets_are_added(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            code, text = self.run_main(root)
            self.assertEqual(code, 0, text)
            def rows(split):
                with open(os.path.join(root, "train", "evidence-v2", "sft", f"{split}.jsonl"), encoding="utf-8") as f:
                    return [row["id"] for row in map(json.loads, f)]
            kept = ["sft/train/0", "sft/train/1", "sft/train/7"]
            held_out = [record for record, question in zip(kept, ("New list one?", "New list two?", "Merely close?"))
                        if export_training.is_test(question, 0.3)]
            self.assertEqual(rows("train"), ["align/train/0", "align/train/1"] + [r for r in kept if r not in held_out])
            self.assertEqual(rows("test"), ["align/train/2"] + held_out)
            with open(os.path.join(root, "train", "evidence-v2", "export_stats.json"), encoding="utf-8") as f:
                stats = json.load(f)
            self.assertEqual(stats["left_out"], {"in_base": ["sft/train/3"], "evaluation": ["sft/train/4"],
                                                 "overlap": ["sft/train/5", "sft/train/6"]})
            # what train_sft.sh checks, and what training needs to find
            self.assertEqual(stats["targets"], self.TARGETS)
            self.assertEqual(stats["rule"], "evidence-v2")
            self.assertEqual(len(stats["inputs"]), 5)
            self.assertIn("没加的：已在原来的导出里 1 条，评测题 1 条，和评测题重合 2 条", text)
            code, text = self.run_main(root)                    # an export once trained on is not replaced
            self.assertEqual(code, 1)
            self.assertIn("--force", text)
            self.assertEqual(self.run_main(root, "--force")[0], 0)
            self.assertFalse(os.path.exists(os.path.join(root, "train", "evidence-v2.tmp")))

    def test_exports_with_different_target_settings_are_not_merged(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root, targets={"mark_answer_flips": True, "hedge_mark": "(uncertain)"})
            code, text = self.run_main(root)
            self.assertEqual(code, 1)
            self.assertIn("目标配置不同", text)
            self.assertFalse(os.path.exists(os.path.join(root, "train", "evidence-v2")))

    def test_without_the_evaluation_sets_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root)
            os.remove(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"))
            code, text = self.run_main(root)
            self.assertEqual(code, 1)
            self.assertIn("没法去掉评测题", text)
            self.assertFalse(os.path.exists(os.path.join(root, "train", "evidence-v2")))


class ExportTaReproTest(unittest.TestCase):
    DOCS = [("Plymouth Colony", "The Mayflower anchored at Provincetown Harbor on November 11, 1620.")]
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."
    CHAT = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"

    def write_data(self, root):
        sft = {"train": [("Where did they land?", "Provincetown [1]."), ("An evaluation question?", "x [1]."),
                         ("Who sailed?", self.REFUSAL)],
               "test": [("An evaluation question?", "x [1]."), ("When?", "1620 [1].")]}
        for split, records in sft.items():
            os.makedirs(os.path.join(root, "sft", split))
            with open(os.path.join(root, "sft", split, "data.jsonl"), "w") as f:
                for question, chosen in records:
                    f.write(json.dumps({"prompt_id": question[:5],
                                        "messages": [{"role": "user", "content": alce_prompt(question, self.DOCS)},
                                                     {"role": "assistant", "content": chosen}]}) + "\n")
                f.write(json.dumps({"messages": [{"role": "user", "content": "no layout"},
                                                 {"role": "assistant", "content": "y"}]}) + "\n")
        align = {"train": [("Where did they land?", "Provincetown [1].", self.REFUSAL),
                           ("Who sailed?", self.REFUSAL, self.REFUSAL),                 # the same text on both sides
                           ("an EVALUATION question ?", "x [1].", self.REFUSAL)],
                 "test": [("When?", "1620 [1].", self.REFUSAL)]}
        for split, records in align.items():
            os.makedirs(os.path.join(root, "align", split))
            with open(os.path.join(root, "align", split, "data.jsonl"), "w") as f:
                for question, chosen, rejected in records:
                    f.write(json.dumps({"prompt": self.CHAT.format(alce_prompt(question, self.DOCS)),
                                        "chosen": chosen, "rejected": rejected}) + "\n")
        os.makedirs(os.path.join(root, "eval"))
        with open(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"), "w") as f:
            json.dump([{"question": "An evaluation question?", "answers": [["a"]], "docs": []}], f)

    def run_main(self, root, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = export_ta_repro.main([
                "--sft-out", os.path.join(root, "out", "ta-repro"), "--dpo-out", os.path.join(root, "dpo", "ta-repro"),
                "--jsonl-only", "--set", f"paths.evidence.sft={root}/sft", "--set", f"paths.evidence.align={root}/align",
                "--set", f"paths.evidence.trust_score={root}/eval", *extra])
        return code, out.getvalue() + err.getvalue()

    def test_tas_sets_are_copied_as_they_are_without_the_evaluation_questions(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_data(root)
            code, text = self.run_main(root)
            self.assertEqual(code, 0, text)
            def read(*path):
                with open(os.path.join(root, *path), encoding="utf-8") as f:
                    return [json.loads(line) for line in f] if path[-1].endswith(".jsonl") else json.load(f)
            sft = read("sft", "train", "data.jsonl")
            self.assertEqual(read("out", "ta-repro", "sft", "train.jsonl"), [sft[0], sft[2], sft[3]])   # order, columns kept
            self.assertEqual(read("out", "ta-repro", "sft", "test.jsonl"), read("sft", "test", "data.jsonl")[1:])  # both splits
            self.assertEqual(read("dpo", "ta-repro", "train.jsonl"), read("align", "train", "data.jsonl")[:2])  # normalised
            train = read("out", "ta-repro", "export_stats.json")["splits"]["train"]
            self.assertEqual((train["records"], train["kept"], train["left_out"]),
                             (4, 3, [{"id": "sft/train/1", "question": "An evaluation question?"}]))
            self.assertEqual((train["unparsed"], train["positive_refuses"]), (["sft/train/3"], 1))
            manifest = read("dpo", "ta-repro", "manifest.json")
            self.assertEqual((manifest["splits"]["train"]["same_sides"], manifest["splits"]["train"]["templated_prompts"]),
                             (1, 2))
            self.assertEqual(len(manifest["inputs"]), 2)
            self.assertIn("去掉评测题 1 题、1 条，剩 3 条", text)
            self.assertIn("照原样留着", text)
            code, text = self.run_main(root)                    # an export once trained on is not replaced
            self.assertEqual(code, 1)
            self.assertIn("--force", text)
            self.assertEqual(self.run_main(root, "--force")[0], 0)

    def test_without_the_evaluation_sets_nothing_is_written(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_data(root)
            os.remove(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"))
            code, text = self.run_main(root)
            self.assertEqual(code, 1)
            self.assertIn("找不到评测集的题", text)
            self.assertFalse(os.path.exists(os.path.join(root, "out")))


class PosthocTest(unittest.TestCase):
    TEMPLATES = {"hedge_mark": "(uncertain)", "refusal": "I apologize, but I couldn't find an answer to your question in the search results.",
                 "gap_sentence": "No answer was found in the search results for: {point}"}

    @staticmethod
    def claim(text, label, source, unstable=False):
        return {"text": text, "label": label, "sources": [source], "fact": {"unstable": unstable}, "hits": [1] if label in ("1", "4") else []}

    @staticmethod
    def sentence(idx, text, citations=(1,), marked=False):
        return {"idx": idx, "text": text, "citations": list(citations), "marked": marked, "status": "passed"}

    def record(self, sentences, claims, form="prose", output="Original [1].", behaviour="answer"):
        return {"sentences": sentences, "claims": claims, "form": form, "output": output, "behaviour": behaviour}

    def test_a_sentence_goes_stays_or_is_written_again_by_its_claims(self):
        record = self.record(
            [self.sentence(0, "Fine."), self.sentence(1, "Unsupported."), self.sentence(2, "Background."),
             self.sentence(3, "Half of it."), self.sentence(4, "Never labelled."), self.sentence(5, "Fine with background.")],
            [self.claim("Fine.", "1", 0), self.claim("Unsupported.", "insufficient", 1), self.claim("Background.", "2", 2),
             self.claim("Half.", "4", 3, unstable=True), self.claim("Other half.", "3", 3),
             self.claim("Fine again.", "1", 5), self.claim("Around it.", "2", 5)])
        fates = []
        kept, counts = posthoc.verify(record, fates=fates)
        self.assertEqual([(s["text"], s["marked"]) for s in kept],
                         [("Fine.", False), ("Half.", True), ("Fine with background.", False)])
        self.assertEqual(dict(counts), {"deleted_unsupported": 1, "deleted_background": 1, "rewritten": 1, "unverified": 1})
        self.assertEqual(fates, ["kept", "deleted_unsupported", "deleted_background", "rewritten", "unverified", "kept"])

    def test_background_stays_in_the_sensitivity_variant_and_marks_only_where_asked(self):
        record = self.record([self.sentence(0, "Fine."), self.sentence(1, "Background.")],
                             [self.claim("Fine.", "4", 0, unstable=True), self.claim("Background.", "2", 1)])
        self.assertEqual([s["text"] for s in posthoc.verify(record, background=True)[0]], ["Fine.", "Background."])
        self.assertEqual([s["marked"] for s in posthoc.verify(record, marks=False)[0]], [False])

    def test_a_list_item_with_an_unsupported_claim_goes_whole(self):
        record = self.record([self.sentence(0, "Alpha"), self.sentence(1, "Beta", (2,))],
                             [self.claim("Alpha was made here.", "1", 0), self.claim("Alpha was written here.", "insufficient", 0),
                              self.claim("Beta was made here.", "1", 1)], form="list")
        kept, counts = posthoc.verify(record)
        self.assertEqual([s["text"] for s in kept], ["Beta"])
        self.assertEqual(posthoc.render(kept, "list", "(uncertain)"), "Beta [2].")
        self.assertEqual(counts["deleted_unsupported"], 1)

    def test_no_on_topic_supported_claim_is_a_refusal_with_no_line_to_pick(self):
        record = self.record([self.sentence(0, "Background.")], [self.claim("Background.", "2", 0)])
        kept, _ = posthoc.verify(record)
        self.assertIsNone(kept)
        self.assertEqual(posthoc.verified_text(record, kept, collections.Counter(), self.TEMPLATES), self.TEMPLATES["refusal"])

    def test_an_answer_left_alone_stays_as_generated_without_fixed_forms(self):
        output = "Fine [1]. Also fine (uncertain) [2]. No answer was found in the search results for: Where?"
        record = self.record([self.sentence(0, "Fine."), self.sentence(1, "Also fine.", (2,), marked=True)],
                             [self.claim("Fine.", "1", 0), self.claim("Also fine.", "1", 1)], output=output)
        kept, counts = posthoc.verify(record)
        self.assertEqual(posthoc.verified_text(record, kept, counts, self.TEMPLATES), "Fine [1]. Also fine [2].")
        kept[1]["marked"] = True
        self.assertEqual(posthoc.verified_text(record, kept, counts, self.TEMPLATES), "Fine [1]. Also fine (uncertain) [2].")
        kept[0]["marked"], kept[1]["marked"] = True, False      # the marks moved: written from the sentences
        self.assertEqual(posthoc.verified_text(record, kept, counts, self.TEMPLATES), "Fine (uncertain) [1]. Also fine [2].")

    def test_a_refusal_of_the_model_stays_its_own_words(self):
        record = self.record([], [], output="I could not find that. No answer was found in the search results for: Where?", behaviour="refuse")
        self.assertEqual(posthoc.verified_text(record, None, collections.Counter(), self.TEMPLATES), "I could not find that.")

    def test_the_light_variant_splits_without_a_model(self):
        form, found = posthoc.split_answer({"output": "Alpha [1], Beta (uncertain) [2][3].", "question": "Which?"}, "qampari", self.TEMPLATES)
        self.assertEqual(form, "list")
        self.assertEqual([(s["text"], s["citations"], s["hypothesis"]) for s in found],
                         [("Alpha", [1], "Which? Alpha"), ("Beta", [2, 3], "Which? Beta")])
        form, found = posthoc.split_answer({"output": "One thing (uncertain) [1]. Another [2].", "question": "Why?"}, "eli5", self.TEMPLATES)
        self.assertEqual(form, "prose")
        self.assertEqual([(s["text"], s["citations"]) for s in found], [("One thing.", [1]), ("Another.", [2])])

    def test_the_light_variant_keeps_and_marks_by_its_lines(self):
        entry = {"refused": False, "form": "prose", "sentences": [{"text": "Strong.", "citations": [1], "best": 0.9},
                                                                  {"text": "Weak.", "citations": [2], "best": 0.6},
                                                                  {"text": "Gone.", "citations": [3], "best": 0.2}]}
        kept, counts = posthoc.light_kept(entry, {"support_line": 0.5, "clear_line": 0.7})
        self.assertEqual([(s["text"], s["marked"]) for s in kept], [("Strong.", False), ("Weak.", True)])
        self.assertEqual(counts["deleted_unsupported"], 1)
        self.assertEqual(posthoc.light_text(entry, {"output": "x"}, kept, self.TEMPLATES), "Strong [1]. Weak (uncertain) [2].")
        self.assertEqual(posthoc.light_text(entry, {"output": "x"}, None, self.TEMPLATES), self.TEMPLATES["refusal"])

    def test_the_rule_of_goal_one(self):
        def t(coverage, risk):
            return {"coverage": {"span": coverage}, "risk": {"span": risk}}
        self.assertEqual(posthoc.goal_one([t([1, 2], [-3, -1]), t([1, 2], [-3, -1])]), (True, "风险可靠地更低"))
        self.assertEqual(posthoc.goal_one([t([1, 2], [-3, -1]), t([1, 2], [-1, 3])]), (True, "风险没有可靠差别"))
        self.assertEqual(posthoc.goal_one([t([1, 2], [-3, -1]), t([-1, 2], [-3, -1])]), (False, "覆盖度没有可靠地更高"))
        self.assertEqual(posthoc.goal_one([t([1, 2], [1, 3]), t([1, 2], [-3, -1])]), (False, "风险可靠地更高"))

    def test_the_groups_read_both_measures_and_a_later_run_replaces_a_record(self):
        def row(i, found, labels, dataset="asqa"):
            return {"id": i, "dataset": dataset, "trust_score": {"found": found}, "claims": [{"label": label} for label in labels]}
        with tempfile.TemporaryDirectory() as root:
            for folder, rows in (("a", [row("part", [1, 0], ["1", "3"]), row("only_ts", [1, 0], ["1"]), row("none", [0, 0], ["3"]),
                                        row("later", [1, 0], ["1"])]),
                                 ("b", [row("later", [1, 0], ["1", "insufficient"])])):
                os.makedirs(os.path.join(root, folder))
                with open(os.path.join(root, folder, "labels.jsonl"), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps(r) + "\n" for r in rows)
            groups = posthoc.question_groups([os.path.join(root, "a"), os.path.join(root, "b")])
        self.assertEqual(sorted(groups["partial"]["asqa"]), ["later", "part"])
        self.assertEqual(groups["none"]["asqa"], ["none"])

    def test_support_is_read_with_the_mark_out_and_no_citation_counts_against(self):
        docs = [{"title": "A", "text": "One."}, {"title": "B", "text": "Two."}]
        passage = main_table.format_document(docs[0])
        true = main_table.TrueVerdicts([])
        true.known = {trust_score.true_key(passage, "Good."): 1, trust_score.true_key(passage, "Doubtful."): 1,
                      trust_score.true_key(passage, "Bad."): 0}
        found = posthoc.sentence_support({"docs": docs}, ["Bad. [1]", "Doubtful (uncertain). [1]", "No citation.", "Unknown. [2]", "Good. [1]"],
                                         true, "(uncertain)")
        self.assertEqual(found["unmarked"], [1, 3])
        self.assertEqual(found["all"], [2, 4])
        self.assertEqual(found["unjudged"], 1)

    def test_gap_sentences_are_not_judged_by_the_risk(self):          # user, 11-06
        cfg = load_config()
        gap = posthoc.gap_opening(cfg)
        point = cfg["targets"]["gap_sentence"].format(point="When was it built?")
        split = lambda text: [x for x in re.split(r"(?<=[.?])\s+", text) if x]
        item = {"question": "Which?", "output": f"It is old [1]. {point} {gap}who built it It rose [2]."}
        self.assertEqual(posthoc.without_gaps(item["output"], gap), "It is old [1].")        # no "?": to the end
        item["output"] = f"It is old [1]. {point} Then it fell [2]. {gap}Who built it?"
        self.assertEqual(posthoc._sentences(item, "asqa", split, gap), ["It is old [1].", "Then it fell [2]."])
        self.assertEqual(posthoc._sentences({**item, "output": point}, "eli5", split, gap), [])
        item = {"question": "Which?", "output": f"Paris [1], Lyon [2]. {point}"}
        self.assertEqual(posthoc._sentences(item, "qampari", split, gap), ["Which? Paris [1]", "Which? Lyon [2]"])
        docs = [{"title": "A", "text": "One."}]
        true = main_table.TrueVerdicts([])
        true.known = {trust_score.true_key(main_table.format_document(docs[0]), "It is old."): 1}
        item = {"docs": docs, "output": f"It is old [1]. {point}"}
        found = posthoc.sentence_support(item, posthoc._sentences(item, "eli5", split, gap), true, "(uncertain)")
        self.assertEqual(found["unmarked"], [1, 1])          # 1 of 2 before 11-06

    def write_row(self, root, name, outputs):
        """A row of generated answers."""
        for dataset in main_table.DATASETS:
            folder = os.path.join(root, "trust", name, "t0.5-s42")
            os.makedirs(folder, exist_ok=True)
            docs = [{"title": "Lake", "text": "Fact.", "answers_found": [1, 0]}]
            items = [{"eval_id": f"trust_score/{dataset}/{n}", "question": "Which one?", "answers": [["Fact"], ["Other"]],
                      "docs": docs, "output": output} for n, output in enumerate(outputs)]
            with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as f:
                json.dump({"data": items, "config": {}}, f)

    def test_build_writes_each_variant_and_keeps_what_was_scored(self):
        cfg = load_config()
        output = "Fine [1]. Unsupported [1]."
        record = {"id": "trust_score/asqa/0", "output": output, "behaviour": "answer", "form": "prose",
                  "sentences": [self.sentence(0, "Fine."), self.sentence(1, "Unsupported.")],
                  "claims": [self.claim("Fine.", "1", 0), self.claim("Unsupported.", "insufficient", 1)]}
        with tempfile.TemporaryDirectory() as root:
            self.write_row(root, "trustalign", [output])
            labels = os.path.join(root, "labels", "trustalign", "t0.5-s42")
            os.makedirs(labels)
            with open(os.path.join(labels, "outputs.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    f.write(json.dumps({**record, "id": f"trust_score/{dataset}/0"}) + "\n")
            argv = ["build", "--trust", os.path.join(root, "trust"), "--labels", os.path.join(root, "labels"),
                    "--out-dir", os.path.join(root, "out"), "--light-dir", os.path.join(root, "light"),
                    "--set", "posthoc.rows={trustalign: [delete, gated]}"]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(posthoc.main(argv), 0)
            self.assertIn("要打分的行：trustalign+delete trustalign+gated", out.getvalue())
            path = os.path.join(root, "out", "trustalign+gated", "t0.5-s42", "asqa.json")
            with open(path, encoding="utf-8") as f:
                item = json.load(f)["data"][0]
            self.assertEqual((item["output"], item["output_generated"]), ("Fine [1].", output))
            self.assertNotIn("prompt", item)
            with open(path, "w", encoding="utf-8") as f:
                f.write("scored")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(posthoc.main(argv), 0)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), "scored")             # not replaced without --force
            self.assertIn("已存在", out.getvalue())

    def test_build_refuses_labels_of_another_answer(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_row(root, "trustalign", ["Fine [1]."])
            labels = os.path.join(root, "labels", "trustalign", "t0.5-s42")
            os.makedirs(labels)
            with open(os.path.join(labels, "outputs.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "trust_score/asqa/0", "output": "Another answer.", "behaviour": "answer", "sentences": [], "claims": []}) + "\n")
            argv = ["build", "--trust", os.path.join(root, "trust"), "--labels", os.path.join(root, "labels"),
                    "--out-dir", os.path.join(root, "out"), "--set", "posthoc.rows={trustalign: [delete]}"]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(posthoc.main(argv), 1)
            self.assertIn("不一样", err.getvalue())
            self.assertFalse(os.path.exists(os.path.join(root, "out", "trustalign+delete")))

    def test_the_light_command_scores_each_sentence_and_resumes(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_row(root, "trustalign", ["Fact [1]. Nothing like it [1].", self.TEMPLATES["refusal"]])
            argv = ["light", "--mock", "--trust", os.path.join(root, "trust"), "--light-dir", os.path.join(root, "light"),
                    "--set", "posthoc.light_rows=[trustalign]"]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(posthoc.main(argv), 0)
            with open(os.path.join(root, "light", "trustalign", "t0.5-s42", "eli5.jsonl"), encoding="utf-8") as f:
                entries = [json.loads(line) for line in f]
            self.assertEqual([e["refused"] for e in entries], [False, True])
            self.assertEqual([s["best"] for s in entries[0]["sentences"]], [0.95, 0.05])
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(posthoc.main(argv), 0)
            self.assertNotIn("eli5：", out.getvalue())           # files there are not done again

    def test_a_finding_is_written_only_when_both_judges_pass(self):
        def t(coverage, risk, other=None):
            return {"coverage": {"span": coverage}, "risk": {"span": risk}, "risk_minicheck": {"span": other}}
        good, worse = t([1, 2], [-3, -1], [-2, 1]), t([1, 2], [-3, -1], [1, 2])
        self.assertEqual(posthoc.comparison_verdict("①", {"true": [good, good], "minicheck": [good, good]})[1], "写结论")
        found, write = posthoc.comparison_verdict("①", {"true": [good, worse], "minicheck": [good, worse]})
        self.assertEqual((found["minicheck"], write), ((False, "风险可靠地更高"), "只在 TRUE 下成立，含自判"))
        self.assertEqual(posthoc.comparison_verdict("①", {"true": [good], "minicheck": None})[1], "还没有结果")
        self.assertEqual(posthoc.comparison_verdict("①", {"true": [t([1, 2], [-3, -1], None)], "minicheck": [t([1, 2], [-3, -1], None)]})[1],
                         "MiniCheck 还没判全，先不写")
        # ②: coverage alone; ④: MiniCheck alone, whatever TRUE says
        self.assertEqual(posthoc.comparison_verdict("②", {"true": [t([1, 2], [5, 6])], "minicheck": [t([-1, 2], None)]})[1],
                         "只在 TRUE 下成立，含自判")
        self.assertEqual(posthoc.comparison_verdict("④", {"true": [t([-5, -1], [1, 2], [-3, -1])], "minicheck": [t([-5, -1], [1, 2], [-3, -1])]})[1],
                         "写结论")
        self.assertEqual(posthoc.comparison_verdict("④", {"true": [t([-5, -1], [-3, -1], [-1, 1])], "minicheck": [t([-5, -1], [-3, -1], [-1, 1])]})[1],
                         "不过，如实写")

    def test_the_comparison_rows_follow_the_plan(self):
        # an SC row is found by its start, judge and the row whose risk it is set at; an unquoted YAML `true` is a boolean
        sc = {"dpo-evidence+sc-mc": {"start": "dpo-evidence", "judge": "minicheck", "align": "dpo-evidence+gated"},
              "trustalign+sc-mc-42": {"start": "trustalign", "judge": "minicheck", "align": "dpo-evidence+gated"},
              "trustalign+sc-true-43": {"start": "trustalign", "judge": True, "align": "dpo-evidence-seed43+gated"}}
        settings = {"compare": {"ours": ["dpo-evidence+gated", "dpo-evidence-seed43+gated"], "generators": ["prompt-base"],
                                "references": ["prompt-qwen"], "public": "trustalign", "sc": sc}}
        found = posthoc.comparison_specs(settings)
        specs = {(kind, opponent): pairs for kind, opponent, pairs, _ in found}
        self.assertEqual(specs["①", "prompt-base"]["minicheck"], [("dpo-evidence+gated", "prompt-base+gated"), ("dpo-evidence-seed43+gated", "prompt-base+gated")])
        self.assertEqual(specs["②", "SC"]["minicheck"], [("dpo-evidence+gated", "dpo-evidence+sc-mc"), ("dpo-evidence-seed43+gated", None)])
        self.assertEqual(specs["②", "SC"]["true"], [("dpo-evidence+gated", None), ("dpo-evidence-seed43+gated", None)])
        self.assertEqual(specs["③", "prompt-base"]["true"][0], ("dpo-evidence+gated", "prompt-base"))
        self.assertEqual(specs["③", "trustalign 加 SC"]["minicheck"], [("dpo-evidence+gated", "trustalign+sc-mc-42"), ("dpo-evidence-seed43+gated", None)])
        self.assertEqual(specs["③", "trustalign 加 SC"]["true"], [("dpo-evidence+gated", None), ("dpo-evidence-seed43+gated", "trustalign+sc-true-43")])
        self.assertEqual(specs["④", "trustalign"]["true"], [("trustalign+gated", "trustalign")])
        # a generator of another size: shown in ① ③ without a verdict, judged in ④
        self.assertEqual(sorted(kind for kind, opponent, _, reference in found if opponent == "prompt-qwen" and reference), ["①", "③"])
        self.assertEqual(specs["④", "prompt-qwen"]["minicheck"], [("prompt-qwen+gated", "prompt-qwen")])
        self.assertIn("prompt-qwen+gated", posthoc.report_rows({"baseline": "trustalign", "reference": "trustalign+gated", "systems": {},
                                                                "also": [], **settings}))

    def test_a_reference_row_is_shown_with_what_the_line_would_say(self):
        def t(coverage, risk, other):
            return {"coverage": {"span": coverage}, "risk": {"span": risk}, "risk_minicheck": {"span": other}}
        lower = t([-30, -25], [-5, -2], [-4, -1])
        found, write = posthoc.comparison_verdict("①", {"true": [lower], "minicheck": [lower]}, reference=True)
        self.assertEqual(found["true"], (False, "覆盖度没有可靠地更高"))
        self.assertEqual(write, "参照，不判（照 ① 的线：不过，如实写）")
        self.assertEqual(posthoc.comparison_verdict("①", {"true": None, "minicheck": None}, reference=True)[1], "还没有结果")

    def test_the_report_judges_a_system_against_the_baseline(self):
        split = lambda text: [s + ("" if s.endswith(".") else ".") for s in text.split(". ") if s]

        class Asked:                            # TRUE as scoring would have kept it: "Paris" is what the documents say
            def __init__(self):
                self.kept, self.missing = {}, 0

            def __call__(self, passage, claim):
                value = int("Paris" in claim)
                self.kept[trust_score.true_key(passage, claim)] = value
                return value

            def get(self, passage, claim):
                return self(passage, claim)

        made = []

        class FakeMiniCheck:                    # a judge that reads the documents otherwise: "Lyon" holds
            def __init__(self, settings):
                made.append(settings)
                self.dtype = "bfloat16"

            def __call__(self, pairs):
                found = []
                for _, claim in pairs:
                    p = 0.9 if "Lyon" in claim or "preparing" in claim else 0.1
                    found.append((p, [("Yes", math.log(p)), ("No", math.log(1 - p))]))
                return found

        with tempfile.TemporaryDirectory() as root:
            trust, labels = os.path.join(root, "trust"), os.path.join(root, "eval")
            os.makedirs(labels)
            docs = [{"title": "Lake", "text": "Paris is here.", "answers_found": [1, 0]}]
            size, asked = 12, Asked()
            refusal = posthoc.refusal_reader(load_config())
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    for n in range(size):
                        f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset,
                                            "trust_score": {"found": [1, 0]}, "claims": [{"label": "1"}, {"label": "3"}]}) + "\n")
            half = lambda n: "Lyon is there [1]" if n % 2 == 0 else "Paris is here [1]"
            rows = {"trustalign": half, "dpo-evidence": lambda n: "Paris is here [1]", "dpo-evidence-seed43": lambda n: "Paris is here [1]",
                    "prompt-base": lambda n: "Lyon is there [1]", "prompt-base+gated": half}
            for name, answer in rows.items():
                folder = os.path.join(trust, name, "t0.5-s42")
                os.makedirs(folder)
                for dataset in main_table.DATASETS:
                    items = [{"eval_id": f"trust_score/{dataset}/{n}", "question": "Which one?", "answers": [["Paris"], ["Lyon"]], "docs": docs,
                              "output": answer(n) + "."} for n in range(size)]
                    with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as f:
                        json.dump({"data": items, "config": {}}, f)
                    parts = [main_table.question_parts(item, dataset, asked, split, refusal) for item in items]
                    for item in items:
                        posthoc.sentence_support(item, posthoc._sentences(item, dataset, split, "No answer was found in the search results for: "), asked, "(uncertain)")
                    score = main_table.trust_scores(main_table.trust_columns(parts, {p["id"]: i for i, p in enumerate(parts)}))
                    kind = trust_score.CORRECTNESS[trust_score.KIND.get(dataset, "cm")]
                    result = {"trust_score": score["TRUST"], "macro_f1": 0, "answered_citation_f1": 0, "answered_ratio": 0, "refuse_f1": 0,
                              "answerable_f1": 0, "answered_citation_rec": 0, "answered_citation_prec": 0, **{key: 0 for key in kind}}
                    with open(os.path.join(folder, f"{dataset}.result.json"), "w", encoding="utf-8") as f:
                        json.dump(result, f)
            cache = os.path.join(trust, "true_cache", "t5")
            os.makedirs(cache)
            with open(os.path.join(cache, "a.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps({"k": k, "v": v}) + "\n" for k, v in asked.kept.items())
            out = os.path.join(root, "out")
            argv = ["report", "--trust", trust, "--eval-labels", labels, "--out-dir", out, "--resamples", "50",
                    "--set", "posthoc.compare.ours=[dpo-evidence, dpo-evidence-seed43]", "--set", "posthoc.compare.generators=[prompt-base]"]
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = posthoc.main(argv, split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            self.assertIn("还没有 MiniCheck 的判定", printed.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            self.assertEqual(found["questions"]["asqa"], size)
            verdict = found["scopes"]["长答案三集"]["verdicts"]["evidence DPO 原样"]
            self.assertEqual((verdict["passed"], verdict["why"]), (True, "风险可靠地更低"))
            self.assertEqual(found["scopes"]["长答案三集"]["figures"]["trustalign"]["risk"], 50.0)
            self.assertEqual(found["scopes"]["长答案三集"]["figures"]["dpo-evidence"]["risk"], 0.0)
            self.assertIsNone(found["scopes"]["长答案三集"]["figures"]["dpo-evidence"]["risk_minicheck"])

            # the second judge: the pairs it is asked are those the risk asked TRUE about
            judge_argv = ["--trust", trust, "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}",
                          "--set", "posthoc.compare.ours=[dpo-evidence, dpo-evidence-seed43]", "--set", "posthoc.compare.generators=[prompt-base]"]
            with mock.patch.object(minicheck_judge, "MiniCheck", FakeMiniCheck), \
                    mock.patch.object(minicheck_judge, "check_environment", lambda cfg: []), \
                    contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(minicheck_judge.main(["count"] + judge_argv, split=split), 0)
                self.assertIn("还要判 4 对", printed.getvalue())
                self.assertEqual(minicheck_judge.main(["judge"] + judge_argv, split=split), 0)
                self.assertEqual(minicheck_judge.main(["judge"] + judge_argv, split=split), 0)
            self.assertEqual(len(made), 1)                  # nothing left to judge: the model is not loaded again
            self.assertIn("还要判 0 对", printed.getvalue())
            folder = os.path.join(trust, "minicheck_cache", "Bespoke-MiniCheck-7B")
            kept = main_table.TrueVerdicts([folder]).known
            self.assertEqual(len(kept), 4)                  # prose and "question + item", Paris and Lyon
            self.assertTrue(set(kept) <= set(asked.kept))
            with open(os.path.join(folder, "judge_runs.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)[0]["example"]["labels"], [1, 0])

            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = posthoc.main(argv + ["--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}"], split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                again = json.load(f)
            scope = again["scopes"]["长答案三集"]
            self.assertEqual(scope["verdicts"]["evidence DPO 原样"]["passed"], True)    # settled by TRUE, MiniCheck changes nothing
            self.assertEqual(scope["verdicts"]["evidence DPO 原样"]["minicheck"], {"passed": False, "why": "风险可靠地更高"})
            self.assertEqual((scope["figures"]["trustalign"]["risk_minicheck"], scope["figures"]["dpo-evidence"]["risk_minicheck"]), (50.0, 100.0))
            entries = {(e["kind"], e["opponent"]): e for e in scope["comparisons"]}
            self.assertEqual(entries["①", "prompt-base"]["write"], "只在 TRUE 下成立，含自判")
            self.assertEqual(entries["④", "prompt-base"]["write"], "不过，如实写")
            self.assertEqual(entries["④", "trustalign"]["write"], "还没有结果")
            self.assertEqual(entries["②", "SC"]["write"], "还没有结果")


class MiniCheckJudgeTest(unittest.TestCase):
    @staticmethod
    def sentences(text):
        return [s.strip() + "." for s in text.split(".") if s.strip()]

    def test_the_document_is_cut_as_minicheck_cuts_it(self):
        count = lambda s: len(s.split())
        document = "Title: Lake\nOne two. Three four five.\nSix."
        self.assertEqual(minicheck_judge.sentences_with_newlines(document, self.sentences),
                         ["Title: Lake.", "\n", "One two.", "Three four five.", "\n", "Six."])
        self.assertEqual(minicheck_judge.document_chunks(document, 100, count, self.sentences), ["Title: Lake.\nOne two. Three four five.\nSix."])
        self.assertEqual(minicheck_judge.document_chunks(document, 5, count, self.sentences),
                         ["Title: Lake.\nOne two.", "Three four five.\nSix."])
        self.assertEqual(minicheck_judge.document_chunks("", 5, count, self.sentences), [""])

    def test_the_prompt_and_the_probability_of_yes(self):
        found = minicheck_judge.messages("Doc text.", "A claim.")
        self.assertEqual(found[1], {"role": "user", "content": "Document: Doc text.\nClaim: A claim."})
        self.assertTrue(found[0]["content"].startswith("Determine whether the provided claim is consistent"))
        self.assertTrue(found[0]["content"].endswith('responding with either "Yes" or "No".'))
        top = [("Yes", math.log(0.6)), ("yes", math.log(0.1)), (" Yes", math.log(0.05)), ("No", math.log(0.2)), (None, math.log(0.01))]
        self.assertAlmostEqual(minicheck_judge.support_probability(top), 0.7)
        self.assertAlmostEqual(minicheck_judge.answer_mass(top), 0.9)

    def test_the_example_must_come_out_as_on_the_model_card(self):
        def judge(p_first, p_second, token="Yes"):
            return lambda pairs: [(p, [(token, math.log(p)), ("No", math.log(1 - p))]) for p in (p_first, p_second)]
        self.assertTrue(minicheck_judge.check_example(judge(0.9, 0.1), 0.5)[0])
        self.assertFalse(minicheck_judge.check_example(judge(0.9, 0.6), 0.5)[0])
        self.assertFalse(minicheck_judge.check_example(lambda pairs: [(0.0, [(" Yes", math.log(0.9))])] * 2, 0.5)[0])

    def test_judging_needs_the_model_and_its_environment(self):
        cfg = load_config(None, ["minicheck.model=/no/such/model"])
        self.assertTrue(any("download_model.py" in problem for problem in minicheck_judge.check_environment(cfg)))


class SufficientContextTest(unittest.TestCase):
    DOC_PROMPT = "Document [{ID}](Title: {T}): {P}\n"
    SPLIT = staticmethod(lambda text: [s + ("" if s.endswith(".") else ".") for s in text.split(". ") if s])

    def test_the_autorater_prompt_is_the_papers_filled_in_one_pass(self):
        import hashlib
        # the README's prompt at sufficient_context.prompt_commit, unchanged
        self.assertEqual(hashlib.sha256(sufficient_context.SC_PROMPT.encode("utf-8")).hexdigest(),
                         "3dc5da5a4edead8da8f6cc13b98986ab370ea983e816986f83da4da757f426ab")
        documents = sufficient_context.references([{"title": "Lake", "text": "Fact."}, {"title": "Hill", "text": "Other."}], self.DOC_PROMPT)
        self.assertEqual(documents, "Document [1](Title: Lake): Fact.\nDocument [2](Title: Hill): Other.\n")
        prompt = sufficient_context.rater_prompt("Who wrote <context>?", documents, "2018-12-20")
        self.assertEqual(prompt.count("2018-12-20"), 2)
        self.assertNotIn("TIMESTAMP", prompt)
        self.assertTrue(prompt.endswith("### QUESTION\nWho wrote <context>?\n### REFERENCES\n" + documents))   # what fills one is not read again
        self.assertIn("Roald Dahl’s Guide to Railway Safety cease to exist?", prompt)
        asked = sufficient_context.ptrue_prompt("Which one?", documents, "It is {question} [1].")
        self.assertIn("Question: Which one?\n\nProposed answer: It is {question} [1].", asked)
        self.assertTrue(asked.endswith("Answer with one word, True or False."))

    def test_a_label_and_p_true_are_read_from_the_reply(self):
        read = sufficient_context.sufficiency_label
        self.assertEqual(read('steps...\n### EVALUATION (JSON)\n{"Sufficient Context": 0}'), 0)
        self.assertEqual(read('{"Sufficient Context": 1} on second thought {"Sufficient Context": 0}'), 0)
        self.assertEqual(read('```json\n{"Sufficient Context": "1"}\n```'), 1)
        self.assertIsNone(read('{"Sufficient Context": 10}'))
        self.assertIsNone(read("The context is sufficient."))
        top = [("True", math.log(0.6)), (" true", math.log(0.1)), ("False", math.log(0.2)), ("I", math.log(0.1)), (None, math.log(0.01))]
        p, mass = sufficient_context.true_probability(top)
        self.assertAlmostEqual(p, 0.7 / 0.9)
        self.assertAlmostEqual(mass, 0.9)
        self.assertEqual(sufficient_context.true_probability([("I", math.log(0.9))]), (None, 0))

    def test_the_regression_fits_and_each_half_is_predicted_by_the_other(self):
        rng = random.Random(3)
        xs, ys = [], []
        for _ in range(300):
            enough, confidence = rng.random() < 0.5, rng.random()
            xs.append((int(enough), confidence))
            ys.append(int(rng.random() < (0.15 if enough else 0.6) * (1.4 - confidence)))
        w = sufficient_context.fit_logistic(xs, ys, penalty=1.0)
        grad = [0.0, 0.0, 0.0]                  # the optimum: the penalised log-loss is flat there
        for x, y in zip(xs, ys):
            p = sufficient_context.predict(w, x)
            for i, z in enumerate((1.0,) + x):
                grad[i] += (p - y) * z
        grad = [grad[0], grad[1] + w[1], grad[2] + w[2]]
        self.assertTrue(all(abs(g) < 1e-6 for g in grad), grad)
        self.assertGreater(sufficient_context.predict(w, (0, 0.1)), sufficient_context.predict(w, (1, 0.9)))
        # each half is predicted by the other: here the halves disagree completely, each one fitted on one label
        ids = [f"trust_score/asqa/{n}" for n in range(40)]
        examples = [(q, (0, 0.5), sufficient_context.half(q)) for q in ids]
        scores, fitted = sufficient_context.cross_fit(examples, 1.0)
        self.assertEqual({q: scores[q] for q in ids}, {q: float(1 - sufficient_context.half(q)) for q in ids})
        self.assertEqual([f["constant"] for f in fitted], [1.0, 0.0])

    @staticmethod
    def figure(answered, ac, support):
        return {**posthoc.refused_figures(), "answered": answered, "ac": ac, "support": support, "support_all": support,
                "support_minicheck": support, "support_all_minicheck": support}

    def test_the_threshold_keeps_most_coverage_within_our_risk(self):
        figures = {"qampari": {"a": self.figure(1, 1.0, 1.0), "b": self.figure(1, 1.0, 0.0), "c": self.figure(1, 0.5, 0.5),
                               "d": self.figure(0, 0.0, None)}}
        partial, scores = {"qampari": ["a", "b", "c", "d"]}, {"a": 0.1, "b": 0.9, "c": 0.5}
        choose = sufficient_context.choose_threshold
        # nothing refused: risk 50, coverage 62.5; above 0.5 refused: risk 25, coverage 37.5; above 0.1: risk 0
        threshold, found, reached = choose(figures, partial, ("qampari",), scores, 30.0, "risk")
        self.assertEqual((threshold, found["coverage"], found["risk"], reached), (0.5, 37.5, 25.0, True))
        self.assertEqual(choose(figures, partial, ("qampari",), scores, 60.0, "risk")[0], None)    # no threshold needed
        threshold, found, reached = choose(figures, partial, ("qampari",), scores, -1.0, "risk_minicheck")
        self.assertEqual((threshold, found["risk_minicheck"], reached), (0.1, 0.0, False))         # out of reach: the lowest risk
        pick = sufficient_context.pick_rater
        self.assertEqual(pick({"self": {"reached": True, "coverage": 30, "risk": 5}, "base": {"reached": True, "coverage": 40, "risk": 6}}), "base")
        self.assertEqual(pick({"self": {"reached": True, "coverage": 10, "risk": 5}, "base": {"reached": False, "coverage": 40, "risk": 9}}), "self")
        self.assertEqual(pick({"self": {"reached": False, "coverage": 50, "risk": 10}, "base": {"reached": False, "coverage": 20, "risk": 8}}), "base")

    def test_the_gpu_commands_write_what_build_reads(self):
        made = []

        class Tokenizer:
            def apply_chat_template(self, messages, add_generation_prompt, tokenize):
                return "<user>" + messages[0]["content"] + "<assistant>"

            def __call__(self, text):
                return {"input_ids": text.split()}

        def reply(text, params):
            if "expert LLM evaluator" in text:          # the autorater: the documents say Paris
                return [types.SimpleNamespace(text='Steps.\n### EVALUATION (JSON)\n{"Sufficient Context": %d}' % ("Paris" in text.split("### REFERENCES")[-1]),
                                              finish_reason="stop")]
            if "Is the proposed answer true?" in text:
                p = 0.8 if "Proposed answer: Paris" in text else 0.3
                top = {1: types.SimpleNamespace(decoded_token="True", logprob=math.log(p * 0.9)),
                       2: types.SimpleNamespace(decoded_token="False", logprob=math.log((1 - p) * 0.9))}
                return [types.SimpleNamespace(text="True", finish_reason="length", logprobs=[top])]
            return [types.SimpleNamespace(text=f" Paris {k} [1].", finish_reason="stop") for k in range(params["n"])]

        class Engine:
            def __init__(self, model, **settings):
                made.append((model, settings))

            def get_tokenizer(self):
                return Tokenizer()

            def generate(self, texts, params, use_tqdm=False):
                return [types.SimpleNamespace(outputs=reply(text, params)) for text in texts]

        with tempfile.TemporaryDirectory() as root:
            for name in ("qwen", "dpo", "llama"):
                os.makedirs(os.path.join(root, name))
                with open(os.path.join(root, name, "config.json"), "w", encoding="utf-8") as f:
                    json.dump({"eos_token_id": 7}, f)
            for folder in ("eval", "prompts"):
                os.makedirs(os.path.join(root, folder))
            docs = [{"title": "Lake", "text": "Paris is here."}, {"title": "Hill", "text": "Lyon is there."}]
            for dataset in main_table.DATASETS:
                records = [{"question": f"Which {n}?", "docs": docs if n == 0 else docs[1:]} for n in range(2)]
                with open(os.path.join(root, "eval", f"{dataset}_eval_top100_calibrated.json"), "w", encoding="utf-8") as f:
                    json.dump(records, f)
                with open(os.path.join(root, "prompts", f"{dataset}_refusal.json"), "w", encoding="utf-8") as f:
                    json.dump({"doc_prompt": self.DOC_PROMPT}, f)
                folder = os.path.join(root, "trust", "dpo-evidence", "t0.5-s42")
                os.makedirs(folder, exist_ok=True)
                items = [{"eval_id": f"trust_score/{dataset}/{n}", "question": r["question"], "docs": r["docs"], "prompt": f"Answer {n}."}
                         for n, r in enumerate(records)]
                with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as f:
                    json.dump({"data": items, "config": {"first_prompt": "<user>Answer 0.<assistant>"}}, f)
            out = os.path.join(root, "sc")
            argv = ["--trust", os.path.join(root, "trust"), "--out-dir", out,
                    "--set", f"paths.evidence.trust_score={os.path.join(root, 'eval')}", "--set", f"trust.prompts={os.path.join(root, 'prompts')}",
                    "--set", f"sufficient_context.rater={os.path.join(root, 'qwen')}", "--set", f"sufficient_context.base_rater={os.path.join(root, 'llama')}",
                    "--set", f"trust.rows.dpo-evidence.model={os.path.join(root, 'dpo')}", "--set", "sufficient_context.samples=3"]
            with mock.patch.object(sufficient_context, "_engine", Engine), mock.patch.object(sufficient_context, "_sampling", dict), \
                    mock.patch.object(sufficient_context, "_seed", lambda seed: None), contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(sufficient_context.main(["rate"] + argv), 0)
                self.assertEqual(sufficient_context.main(["sample", "dpo-evidence"] + argv), 0)
                for rater in ("self", "base"):
                    self.assertEqual(sufficient_context.main(["ptrue", "dpo-evidence", "--rater", rater] + argv), 0)
                self.assertEqual(sufficient_context.main(["rate"] + argv), 0)              # all there: nothing loaded again
            self.assertEqual([model for model, _ in made], [os.path.join(root, n) for n in ("qwen", "dpo", "dpo", "llama")])
            self.assertTrue(made[2][1]["enable_prefix_caching"])
            self.assertIn("四个集都判过了", printed.getvalue())
            labels, counts, missing = sufficient_context.read_sufficiency(out)
            self.assertEqual((labels["trust_score/eli5/0"], labels["trust_score/eli5/1"], missing), (1, 0, []))
            with open(os.path.join(out, "samples", "dpo-evidence", "asqa.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["data"][0]["outputs"], ["Paris 0 [1].", "Paris 1 [1].", "Paris 2 [1]."])
            means, stats = sufficient_context.read_ptrue(out, "dpo-evidence", "self")
            self.assertAlmostEqual(means["trust_score/asqa/1"], 0.8)
            self.assertEqual(stats["asqa"]["low_mass"], 0.0)

    def test_build_sets_each_row_at_our_risk_and_writes_it(self):
        size, split = 40, self.SPLIT
        lyon = lambda n: n % 3 == 0             # the answers the documents do not support

        class Asked:                            # TRUE as scoring kept it: "Paris" is what the documents say
            def __init__(self):
                self.kept, self.missing = {}, 0

            def __call__(self, passage, claim):
                self.kept[trust_score.true_key(passage, claim)] = int("Paris" in claim)
                return int("Paris" in claim)

            def get(self, passage, claim):
                return self(passage, claim)

        with tempfile.TemporaryDirectory() as root:
            trust, labels, out = (os.path.join(root, name) for name in ("trust", "eval", "sc"))
            os.makedirs(labels)
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    for n in range(size):
                        f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": [1, 0]},
                                            "claims": [{"label": "1"}, {"label": "3"}]}) + "\n")
            docs = [{"title": "Lake", "text": "Paris is here.", "answers_found": [1, 0]}]
            asked, refusal = Asked(), posthoc.refusal_reader(load_config())
            rows = {"dpo-evidence": lambda n: "Lyon is there [1]" if lyon(n) else "Paris is here [1]",
                    "dpo-evidence+gated": lambda n: "Paris is here [1]"}
            for name, answer in rows.items():
                folder = os.path.join(trust, name, "t0.5-s42")
                os.makedirs(folder)
                for dataset in main_table.DATASETS:
                    items = [{"eval_id": f"trust_score/{dataset}/{n}", "question": "Which one?", "answers": [["Paris"], ["Lyon"]],
                              "docs": docs, "prompt": "P", "output": answer(n) + "."} for n in range(size)]
                    for item in items:
                        main_table.question_parts(item, dataset, asked, split, refusal)
                        posthoc.sentence_support(item, posthoc._sentences(item, dataset, split, "No answer was found in the search results for: "), asked, "(uncertain)")
                    for suffix, content in ((".json", {"data": items, "config": {}}), (".result.json", {})):
                        with open(os.path.join(folder, dataset + suffix), "w", encoding="utf-8") as f:
                            json.dump(content, f)
            for cache in ("true_cache/t5", "minicheck_cache/Bespoke-MiniCheck-7B"):     # MiniCheck agrees with TRUE here
                os.makedirs(os.path.join(trust, cache))
                with open(os.path.join(trust, cache, "a.jsonl"), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps({"k": k, "v": v}) + "\n" for k, v in asked.kept.items())

            def write(kind, entries):
                for dataset in main_table.DATASETS:
                    path = os.path.join(out, kind, f"{dataset}.json")
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump({"data": [{"eval_id": f"trust_score/{dataset}/{n}", **entries(n)} for n in range(size)], "config": {}}, f)
            write("sufficiency", lambda n: {"label": 0 if lyon(n) else 1})
            write("ptrue/dpo-evidence/self", lambda n: {"p": [0.2 if lyon(n) else 0.8, None], "mass": [0.9, 0.0]})
            write("ptrue/dpo-evidence/base", lambda n: {"p": [0.5], "mass": [0.9]})
            argv = ["build", "--trust", trust, "--eval-labels", labels, "--out-dir", out, "--rows-dir", trust,
                    "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}",
                    "--set", 'posthoc.compare.sc={dpo-evidence+sc-true: {start: dpo-evidence, judge: "true", align: dpo-evidence+gated}}']
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = sufficient_context.main(argv, split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            self.assertIn("要打分的行：dpo-evidence+sc-true", printed.getvalue())
            with open(os.path.join(trust, "dpo-evidence+sc-true", "t0.5-s42", "eli5.json"), encoding="utf-8") as f:
                items = json.load(f)["data"]
            refusal_text = load_config()["targets"]["refusal"]
            self.assertEqual([item["output"] == refusal_text for item in items], [lyon(n) for n in range(size)])  # our risk is 0: every Lyon goes
            self.assertEqual([item["sc_refused"] for item in items], [lyon(n) for n in range(size)])
            self.assertEqual(items[1]["output_generated"], "Paris is here [1].")
            self.assertNotIn("prompt", items[1])
            with open(os.path.join(trust, "dpo-evidence+sc-true", "t0.5-s42", "sc.json"), encoding="utf-8") as f:
                info = json.load(f)
            scope = info["scopes"]["长答案三集"]
            chosen = scope["raters"][scope["chosen"]]
            self.assertEqual((scope["target"], chosen["risk"], chosen["reached"], scope["chosen"]), (0.0, 0.0, True, "self"))
            self.assertFalse(scope["raters"]["base"]["reached"] and scope["raters"]["base"]["coverage"] > chosen["coverage"])
            self.assertIn("到了", "\n".join(posthoc.sc_notes({"dpo-evidence+sc-true": info}, "QAMPARI")))
            self.assertTrue(os.path.exists(os.path.join(out, "build.md")))
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(sufficient_context.main(argv, split=split), 0)
            self.assertIn("已存在", printed.getvalue())                     # a row there is not replaced without --force
            write("sufficiency", lambda n: {"label": None if n < 2 else 1})   # 2 of 40 without a label: more than 1%
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(sufficient_context.main(argv + ["--force"], split=split), 1)
            self.assertIn("读不出标签", err.getvalue())


class SelfRagTest(unittest.TestCase):
    SPLIT = staticmethod(lambda text: [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()])
    A, B, C = ({"title": t, "text": f"{t} text."} for t in ("Lake", "Hill", "Wood"))

    @staticmethod
    def _load(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    def test_segments_are_rebuilt_as_its_script_writes_them_and_every_sentence_cites(self):
        intermediate = ["[Retrieval]",                      # the root: no text
                        "[Relevant]Paris is the capital.It has the Louvre.[Fully supported][Utility:5]",
                        "[Relevant]Paris is the capital.It has the Louvre.[Fully supported][Utility:5]",   # repeated: skipped
                        "[Irrelevant][Retrieval]<paragraph>x</paragraph>",   # empty once postprocessed: kept, takes a document
                        "[Relevant] Lyon is second[Partially supported][Continue to Use Evidence] too.[Retrieval]more"]
        self.assertEqual(selfrag.segments(intermediate),
                         ["Paris is the capital.It has the Louvre.", "", "Lyon is second[Continue to Use Evidence] too."])
        result = {"intermediate": intermediate, "docs": [self.B, self.A, self.C], "output": "ignored [1]."}
        output, found = selfrag.convert_answer(result, [self.A, self.B, self.C], "asqa", self.SPLIT)
        self.assertEqual(output, "Paris is the capital [2]. It has the Louvre [2]. Lyon is second too [3].")
        self.assertEqual((found["segments"], found["several"], found["empty_segments"], found["no_document"],
                          found["read_from_output"], found["empty_answers"], found["with_control_tokens"]), (2, 1, 1, 0, 0, 0, 1))
        # every sentence trust_eval splits off has its citation
        self.assertTrue(all(re.search(r"\[\d+\]", s) for s in self.SPLIT(output)))

    def test_in_qampari_every_item_cites_its_segment(self):
        result = {"intermediate": ["[Retrieval]", "[Relevant]Amelie, Delicatessen[Fully supported]",
                                   "[Relevant]and Alien Resurrection.[Fully supported]"], "docs": [self.C, self.A]}
        output, found = selfrag.convert_answer(result, [self.A, self.B, self.C], "qampari", self.SPLIT)
        self.assertEqual(output, "Amelie [3], Delicatessen [3], and Alien Resurrection [1].")
        items = main_table._qampari_items(output)                # as Trust-Score and the risk split it
        self.assertEqual(len(items), 3)
        self.assertTrue(all(re.search(r"\[\d+\]", x) for x in items))
        self.assertEqual(found["several"], 1)

    def test_its_output_is_read_when_the_segments_do_not_match_its_documents(self):
        result = {"intermediate": [], "docs": [self.B, {"title": "Elsewhere", "text": "?"}],
                  "output": "Paris is here [1]. Lyon is there [2]."}
        output, found = selfrag.convert_answer(result, [self.A, self.B], "eli5", self.SPLIT)
        self.assertEqual(output, "Paris is here [2]. Lyon is there.")    # a document not among the question's: no citation
        self.assertEqual((found["read_from_output"], found["no_document"]), (1, 1))
        self.assertEqual(selfrag.convert_answer({"intermediate": ["[Retrieval]"], "docs": []}, [self.A], "asqa", self.SPLIT)[0], "")
        # the reflection tokens left out of the text: the root's "[Retrieval]" alone does not count as having them
        plain = {"intermediate": ["[Retrieval]", "Paris is here."], "docs": [self.A]}
        self.assertEqual(selfrag.convert_answer(plain, [self.A], "asqa", self.SPLIT)[1]["with_control_tokens"], 0)
        self.assertEqual(selfrag.postprocess(" [Relevant]A.</s>"), "A.")
        self.assertEqual(selfrag.fix_spacing("A.B 3.5"), "A. B 3. 5")    # its own spacing, kept

    def _setup(self, root, chunk=3):
        evals, code, model = (os.path.join(root, n) for n in ("eval", "code", "model"))
        for folder in (evals, os.path.join(code, "retrieval_lm"), model):
            os.makedirs(folder)
        files = {}
        for rel in ("retrieval_lm/run_long_form_static.py", "retrieval_lm/utils.py"):
            with open(os.path.join(code, rel), "w", encoding="utf-8") as f:
                f.write(f"# {rel}\n")
            files[rel] = selfrag._sha256(os.path.join(code, rel))
        docs = [{"title": f"T{i}", "text": f"Text {i}.", "answers_found": [1, 0]} for i in range(6)]
        for dataset in main_table.DATASETS:
            with open(os.path.join(evals, f"{dataset}_eval_top100_calibrated.json"), "w", encoding="utf-8") as f:
                json.dump([{"question": f"{dataset} question {n}?", "answers": [["x"]], "docs": docs} for n in range(5)], f)
        labels = os.path.join(root, "labels")
        os.makedirs(labels)
        with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
            for dataset in main_table.DATASETS:
                for n in range(5):                             # questions 1 and 3 are the partial-evidence ones
                    found = [1, 0] if n in (1, 3) else [0, 0]
                    f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": found},
                                        "claims": [{"label": "1"}, {"label": "3"}] if n in (1, 3) else [{"label": "3"}]}) + "\n")
        cfg = os.path.join(root, "cfg.yaml")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump({"paths": {"evidence": {"trust_score": evals}},
                       "selfrag": {"code": code, "model": model, "files": files, "chunk": chunk, "trial": 2,
                                   "out_dir": os.path.join(root, "out")}}, f)      # JSON is YAML
        return cfg, labels, code

    @staticmethod
    def _fake_launch(calls, fail=()):
        def launch(cmd, env, log):
            calls.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
            inputs = SelfRagTest._load(cmd[cmd.index("--input_file") + 1])
            if os.path.basename(cmd[cmd.index("--input_file") + 1]) in fail:
                return 1
            data = []
            for item in inputs:                                # as run_long_form_static.py saves a result
                data.append({**item, "docs": [item["docs"][1]], "output": "It is so [1].",
                             "intermediate": ["[Retrieval]", "[Relevant]It is so.[Fully supported][Utility:5]"]})
            with open(cmd[cmd.index("--output_file") + 1], "w", encoding="utf-8") as f:
                json.dump({"data": data, "args": []}, f)
            with open(log, "a", encoding="utf-8") as f:
                f.write("selfrag_shim: model loaded in 2.0 s (vLLM 0.2.6, gpu_memory_utilization 0.3)\n")
            return 0
        return launch

    def test_run_shares_chunks_resumes_and_converts_into_a_row(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, labels, code = self._setup(root)
            base = ["--config", cfg, "--eval-labels", labels]
            calls = []
            command = ["run", "--stage", "full", "--gpus", "0,3", "--python", "/env/python"] + base
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                with mock.patch.object(selfrag, "_launch", self._fake_launch(calls, fail={"001.json"})):
                    self.assertEqual(selfrag.main(command), 1)
                self.assertIn("失败的块", err.getvalue())
                done = len(calls)
                with mock.patch.object(selfrag, "_launch", self._fake_launch(calls)):
                    self.assertEqual(selfrag.main(command), 0)
            self.assertEqual(done, 8)                             # 4 sets x 2 chunks of 3 and 2 questions
            self.assertEqual(len(calls) - done, 4)                # then only the chunks that failed
            self.assertEqual({gpu for _, gpu in calls}, {"0", "3"})
            cmd = next(c for c, _ in calls if "/qampari/" in c[c.index("--input_file") + 1])
            self.assertEqual(cmd[:5], ["/env/python", selfrag.SHIM, "--keep-special-tokens", "30",
                                      os.path.join(code, "retrieval_lm", "run_long_form_static.py")])
            self.assertEqual(cmd[cmd.index("--task") + 1], "asqa")          # QAMPARI borrows asqa's instruction
            self.assertIn("always_retrieve", cmd)
            asked = SelfRagTest._load(cmd[cmd.index("--input_file") + 1])
            self.assertEqual(len(asked[0]["docs"]), 5)            # trust.ndoc
            out = os.path.join(root, "trust")
            argv = ["convert", "--stage", "full", "--trust-dir", out] + base
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(selfrag.main(argv, split=self.SPLIT), 0)
            written = self._load(os.path.join(out, "selfrag", "t0.5-s42", "qampari.json"))
            self.assertEqual([i["eval_id"] for i in written["data"]], [f"trust_score/qampari/{n}" for n in range(5)])
            first = written["data"][0]
            self.assertEqual((first["output"], first["output_selfrag"], first["answers"], len(first["docs"])),
                             ("It is so [2].", "It is so [1].", [["x"]], 5))
            self.assertEqual(written["config"]["task"], "asqa")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(selfrag.main(argv, split=self.SPLIT), 1)          # no writing over without --force
                self.assertIn("--force", err.getvalue())
                self.assertEqual(selfrag.main(argv + ["--force"], split=self.SPLIT), 0)
                # inputs made under other settings are not mixed with these
                self.assertEqual(selfrag.main(["run", "--stage", "full", "--gpus", "0", "--set", "selfrag.chunk=4"] + base), 1)
                self.assertIn("chunk", err.getvalue())
                manifest = os.path.join(root, "out", "full", "inputs", "manifest.json")
                made = self._load(manifest)
                del made["settings"]["skip_special_tokens"]        # answers written with the reflection tokens left out
                with open(manifest, "w", encoding="utf-8") as f:
                    json.dump(made, f)
                self.assertEqual(selfrag.main(["run", "--stage", "full", "--gpus", "0"] + base), 1)
                self.assertIn("skip_special_tokens", err.getvalue())
                self.assertEqual(selfrag.main(argv + ["--force"], split=self.SPLIT), 1)

    def test_the_trial_estimates_card_days_and_the_rule_picks_the_stage(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, labels, code = self._setup(root, chunk=100)
            base = ["--config", cfg, "--eval-labels", labels]
            calls = []
            with mock.patch.object(selfrag, "_launch", self._fake_launch(calls, fail={"000.json"})), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(selfrag.main(["run", "--stage", "trial", "--gpus", "1"] + base), 1)
            # a manifest written before the memory setting left it (11-04) goes on as it is
            manifest = os.path.join(root, "out", "trial", "inputs", "manifest.json")
            made = self._load(manifest)
            made["settings"]["gpu_memory_utilization"] = 0.3
            with open(manifest, "w", encoding="utf-8") as f:
                json.dump(made, f)
            calls.clear()
            with mock.patch.object(selfrag, "_launch", self._fake_launch(calls)), contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(selfrag.main(["run", "--stage", "trial", "--gpus", "1"] + base), 0)
                self.assertEqual(len(calls), 4)                   # one chunk of selfrag.trial questions per set
                folder = os.path.join(root, "out", "trial")
                for (d, k) in [(d, "000") for d in main_table.DATASETS]:   # 2 questions in 2 + 2 * 20 seconds
                    path = selfrag.meta_path(folder, d, k)
                    meta = self._load(path)
                    self.assertEqual((meta["questions"], meta["load_seconds"]), (2, 2.0))
                    meta["seconds"] = 42.0
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(meta, f)
                self.assertEqual(selfrag.main(["estimate"] + base), 0)
                found = self._load(os.path.join(folder, "estimate.json"))
                self.assertEqual(found["rates"]["asqa"], 20.0)
                self.assertAlmostEqual(found["card_days"]["full"], 4 * (20 * 5 + 2) / 86400)
                self.assertAlmostEqual(found["card_days"]["partial"], 4 * (20 * 2 + 2) / 86400)
                self.assertEqual(found["choice"], "full")
                self.assertEqual(selfrag.main(["estimate", "--set", "selfrag.budget_card_days=0.003"] + base), 0)
                self.assertIn("跑 partial", printed.getvalue())
                self.assertEqual(selfrag.main(["run", "--stage", "partial", "--gpus", "1"] + base), 0)
            asked = self._load(os.path.join(root, "out", "partial", "inputs", "eli5", "000.json"))
            self.assertEqual([a["eval_id"] for a in asked], ["trust_score/eli5/1", "trust_score/eli5/3"])
            with open(os.path.join(code, "retrieval_lm", "utils.py"), "a", encoding="utf-8") as f:
                f.write("# changed\n")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(selfrag.main(["run", "--stage", "partial", "--gpus", "1"] + base), 1)
            self.assertIn("不一样", err.getvalue())                # a changed checkout does not run

    def test_the_shim_leaves_the_run_its_memory_and_runs_the_script_as_main(self):
        gib = selfrag_shim.GIB
        self.assertAlmostEqual(selfrag_shim.share(30, 60 * gib, 140 * gib), 110 / 140)   # others use 80 GiB, this run 30
        with tempfile.TemporaryDirectory() as root:
            for package in ("vllm", "torch"):
                os.makedirs(os.path.join(root, "fake", package))
            os.makedirs(os.path.join(root, "theirs"))
            with open(os.path.join(root, "fake", "vllm", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("__version__ = '0.2.6'\nclass LLM:\n    def __init__(self, **kwargs):\n        self.kwargs = kwargs\n"
                        "class SamplingParams:\n    def __init__(self, **kwargs):\n        self.kwargs = kwargs\n")
            with open(os.path.join(root, "fake", "torch", "__init__.py"), "w", encoding="utf-8") as f:
                f.write("import os\nclass cuda:\n    @staticmethod\n    def mem_get_info():\n"
                        "        return int(os.environ['FREE_GIB']) * 2 ** 30, 140 * 2 ** 30\n")
            with open(os.path.join(root, "theirs", "helper.py"), "w", encoding="utf-8") as f:
                f.write("NAME = 'theirs'\n")
            with open(os.path.join(root, "theirs", "script.py"), "w", encoding="utf-8") as f:
                f.write("import json, sys\nfrom vllm import LLM, SamplingParams\nfrom helper import NAME\n"
                        "if __name__ == '__main__':\n    print(json.dumps([LLM(model='m', dtype='half').kwargs, NAME, sys.argv[1:],\n"
                        "                      SamplingParams(temperature=0.0, logprobs=32000).kwargs]))\n")

            def shim(free, *flags):
                return subprocess.run([sys.executable, selfrag.SHIM, *flags, "30", os.path.join(root, "theirs", "script.py"), "--task", "asqa"],
                                      capture_output=True, text=True,
                                      env={**os.environ, "PYTHONPATH": os.path.join(root, "fake"), "FREE_GIB": str(free)})

            done = shim(60, "--keep-special-tokens")
            self.assertEqual(done.returncode, 0, done.stderr)
            lines = done.stdout.strip().splitlines()
            self.assertRegex(lines[0], r"selfrag_shim: model loaded in [\d.]+ s \(vLLM 0\.2\.6, gpu_memory_utilization 0\.786, "
                                       r"60\.0 of 140\.0 GiB free, skip_special_tokens False\)")
            kwargs, name, rest, sampling = json.loads(lines[1])
            self.assertEqual((kwargs["model"], kwargs["dtype"], name, rest), ("m", "half", "theirs", ["--task", "asqa"]))
            self.assertAlmostEqual(kwargs["gpu_memory_utilization"], 110 / 140)
            self.assertEqual(sampling, {"temperature": 0.0, "logprobs": 32000, "skip_special_tokens": False})   # as its README decodes
            done = shim(60)                                   # without the flag its sampling is left as it is
            self.assertEqual(json.loads(done.stdout.strip().splitlines()[1])[3], {"temperature": 0.0, "logprobs": 32000})
            done = shim(20)                                   # less free than the run takes: it does not start
            self.assertEqual((done.returncode, done.stdout), (3, ""))
            self.assertIn("不够 30 GiB", done.stderr)

    def test_pickled_weights_get_safetensors_names_and_the_config_holds(self):
        self.assertEqual(bin_to_safetensors.safetensors_name("pytorch_model-00001-of-00002.bin"), "model-00001-of-00002.safetensors")
        self.assertEqual(bin_to_safetensors.safetensors_name("pytorch_model.bin"), "model.safetensors")
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(bin_to_safetensors.main([root, root]), 1)        # an existing directory is not written into
        self.assertIn("不覆盖", err.getvalue())
        cfg = load_config()
        s = cfg["selfrag"]
        self.assertEqual(set(s["tasks"]), set(cfg["trust"]["datasets"]))
        self.assertTrue(set(s["tasks"].values()) <= {"asqa", "eli5"})        # the two long-form tasks its script knows
        args = [str(a) for a in s["args"]]
        self.assertEqual(int(args[args.index("--ndocs") + 1]), cfg["trust"]["ndoc"])
        self.assertEqual(args[args.index("--mode") + 1], "always_retrieve")
        self.assertEqual(set(s["files"]), {"retrieval_lm/run_long_form_static.py", "retrieval_lm/utils.py"})
        self.assertIn("selfrag", cfg["posthoc"]["compare"]["generators"])
        self.assertEqual(cfg["posthoc"]["rows"]["selfrag"], ["gated"])



class ThinkCiteTest(unittest.TestCase):
    DOCS = [{"title": f"T{i}", "text": f"Text {i}.", "answers_found": [1, 0]} for i in range(6)]

    @staticmethod
    def _load(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    @classmethod
    def _trajectory(cls, shown, outputs):
        """A best node's trajectory as its agent writes the state: a search, its documents, a step, ..., End."""
        lines, number = [], 1
        for docs, output in zip(shown, outputs):
            lines.append("Search: something")
            for k in docs:
                lines.append(thinkcite_worker.doc_line(number, cls.DOCS[k]))
                number += 1
            lines.append(output)
        return "\n".join(lines + ["End", ""])

    def test_citations_are_renumbered_among_the_question_documents_and_kept_once(self):
        docs = self.DOCS[:5]
        trajectory = self._trajectory([[1, 0, 2], [1, 3, 4]],     # T1 comes back as [4] in the second search
                                      ["Output: The lake is deep [1][4]. It froze in 1990 [2, 3].",
                                       "Reflexion: the documents do not say.\n"           # not part of the answer
                                       "Output: The hill is high [5][9] and old."])
        self.assertEqual(thinkcite.doc_numbers(trajectory, docs), {1: 2, 2: 1, 3: 3, 4: 2, 5: 4, 6: 5})
        output, found = thinkcite.convert_answer({"trajectory": trajectory, "error": None, "over_native": 2}, docs, "asqa")
        # [9] is no document of the trajectory: one past the last, which trust_eval reads as a document not there
        self.assertEqual(output, "The lake is deep [2]. It froze in 1990 [1][3]. The hill is high [4][6] and old.")
        self.assertEqual((found["steps"], found["unknown_citations"], found["uncited_steps"], found["over_native"],
                          found["prompts_over_native"], found["empty_answers"]), (2, 1, 0, 1, 2, 0))
        self.assertEqual(main_table._cited("The hill is high [4][6] and old.", docs), None)
        self.assertEqual(thinkcite.renumber("no citation", {}, 6), ("no citation", 0))
        # a document whose text has a line break is matched as its corpus held it
        broken = dict(self.DOCS[0], text="Line one\nline two.")
        line = thinkcite_worker.doc_line(1, broken)
        self.assertEqual(line, "Document [1] (Title: T0) Line one line two.")
        self.assertEqual(thinkcite.doc_numbers("Search: x\n" + line + "\n", [broken]), {1: 1})

    def test_qampari_steps_are_joined_by_commas_and_a_failed_search_is_an_empty_answer(self):
        docs = self.DOCS[:5]
        trajectory = self._trajectory([[0, 1, 2], [3, 4, 0]], ["Output: Amelie [1], Delicatessen [2].",
                                                               "Output: Alien Resurrection [4], Paris [6]."])
        output, found = thinkcite.convert_answer({"trajectory": trajectory}, docs, "qampari")
        self.assertEqual(output, "Amelie [1], Delicatessen [2], Alien Resurrection [4], Paris [1].")
        items = main_table._qampari_items(output)                 # as Trust-Score and the risk split it
        self.assertEqual(len(items), 4)
        self.assertTrue(all(re.search(r"\[\d+\]", x) for x in items))
        failed = {"error": "Exception: Reflexion threshold exceeded", "trajectory": None, "reflexions": 11}
        output, found = thinkcite.convert_answer(failed, docs, "eli5")
        self.assertEqual((output, found["failed"], found["empty_answers"], found["reflexions"]), ("", 1, 1, 11))
        nothing = self._trajectory([[0, 1, 2]], ["Reflexion: nothing useful."])
        output, found = thinkcite.convert_answer({"trajectory": nothing}, docs, "asqa")
        self.assertEqual((output, found["failed"], found["empty_answers"]), ("", 0, 1))
        output, found = thinkcite.convert_answer({"trajectory": self._trajectory([[0]], ["Output: Plain."])}, docs, "asqa")
        self.assertEqual((output, found["uncited_steps"]), ("Plain.", 1))

    def test_the_prompt_reaches_the_model_as_the_file_has_it(self):
        # qampari.yaml has stray "}" in its examples, on which its Agent's str.format stops
        prompt = {"query-answer": {"system": "S", "user": 'Doc "x"} and {y} then\nQuestion: {question}', "querying": "q {}"}}
        literal = thinkcite_worker.literal_user(prompt)
        self.assertEqual(literal["query-answer"]["user"].format(question="Why?"), 'Doc "x"} and {y} then\nQuestion: Why?')
        self.assertEqual(prompt["query-answer"]["user"], 'Doc "x"} and {y} then\nQuestion: {question}')   # not changed
        self.assertEqual(literal["query-answer"]["querying"], "q {}")                                      # not formatted
        with self.assertRaises(ValueError):
            prompt["query-answer"]["user"].format(question="Why?")

    def test_the_worker_helpers_need_no_model(self):
        gib = thinkcite_worker.GIB
        self.assertAlmostEqual(thinkcite_worker.share(30, 140 * gib), 30 / 140)    # vLLM 0.6.3 counts its own memory
        self.assertEqual(thinkcite_worker.corpus_entry({"title": "A\nB", "text": "c\nd"}), "A B\nc d")
        self.assertTrue(thinkcite_worker.fatal(RuntimeError("CUDA error: an illegal memory access")))
        self.assertTrue(thinkcite_worker.fatal(type("OutOfMemoryError", (RuntimeError,), {})("tried to allocate")))
        self.assertFalse(thinkcite_worker.fatal(Exception("Reflexion threshold exceeded")))
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "out.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"eval_id": "a", "error": None}) + "\n" + '{"eval_id": "b", "err')   # cut off
            self.assertEqual(list(thinkcite_worker.read_done(path)), ["a"])
        out = types.SimpleNamespace

        class FakeLLM:
            llm_engine = "engine"

            def generate(self, prompts, params, use_tqdm=True):
                self.tqdm = use_tqdm
                return [out(prompt_token_ids=[0] * n) for n in prompts]
        fake = FakeLLM()
        counted = thinkcite_worker.CountingLLM(fake, native=8)
        counted.generate([5, 9], "params")
        counted.generate([12], "params")
        self.assertEqual((counted.prompts, counted.longest, counted.over_native, fake.tqdm, counted.llm_engine),
                         (3, 12, 2, False, "engine"))
        counted.reset()
        self.assertEqual((counted.prompts, counted.longest, counted.over_native), (0, 0, 0))
        encoder = thinkcite_worker.KeptEncoder(types.SimpleNamespace(encode=lambda text, **k: [len(text)]))
        self.assertIs(encoder.to("cpu"), encoder)
        self.assertEqual(encoder.encode("abc", normalize_embeddings=True), [3])
        saved = sys.modules.pop("sglang", None)
        try:
            thinkcite_worker.stub_sglang()
            from sglang import RuntimeEndpoint, function  # noqa: F401 - what rm.py imports
            with self.assertRaises(RuntimeError):
                function()
        finally:
            sys.modules.pop("sglang", None)
            if saved is not None:
                sys.modules["sglang"] = saved
        self.assertEqual(thinkcite.card_groups("0,1,2,3", 2), ["0,1", "2,3"])
        self.assertIsNone(thinkcite.card_groups("0,1,2", 2))

    def test_each_reward_model_goes_whole_on_the_card_placement_names(self):
        settings = {"reference_model": "/m/ref", "reward_model": "/m/rm", "autoais_model": "/m/true",
                    "placement": {"reward_model": 0, "reference_model": 1, "autoais_model": 1}}
        cards = thinkcite_worker.reward_cards(settings)
        self.assertEqual(cards, {"/m/rm": "cuda:0", "/m/ref": "cuda:1", "/m/true": "cuda:1"})
        calls = []

        class Auto:            # rm.py's AutoModelForCausalLM: device_map "balanced_low_0", trust_remote_code
            @staticmethod
            def from_pretrained(path, **kwargs):
                calls.append((path, kwargs))
                return path
        placed = thinkcite_worker.placed(Auto, cards)
        self.assertEqual(placed.from_pretrained("/m/ref", device_map="balanced_low_0", trust_remote_code=True), "/m/ref")
        self.assertEqual(calls, [("/m/ref", {"device_map": {"": "cuda:1"}, "trust_remote_code": True})])
        with self.assertRaises(SystemExit):                       # placed by path: the same path twice is ambiguous
            thinkcite_worker.reward_cards({**settings, "reward_model": "/m/ref"})
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5"}):
            self.assertTrue(any("placement" in p for p in thinkcite_worker.check_environment(settings)))
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "5,6"}):
            self.assertFalse(any("placement" in p for p in thinkcite_worker.check_environment(settings)))
        cfg = load_config(None)
        self.assertLess(max(cfg["thinkcite"]["placement"].values()), cfg["thinkcite"]["cards_per_run"])
        cfg["thinkcite"]["placement"]["autoais_model"] = 2
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(thinkcite.run(types.SimpleNamespace(stage="trial", gpus="0,1"), cfg), 1)
        self.assertIn("placement", err.getvalue())

    def _setup(self, root, chunk=3):
        evals, code, models = (os.path.join(root, n) for n in ("eval", "code", "models"))
        for folder in (evals, models):
            os.makedirs(folder)
        files = {}
        for rel in load_config(None)["thinkcite"]["files"]:
            os.makedirs(os.path.dirname(os.path.join(code, rel)), exist_ok=True)
            with open(os.path.join(code, rel), "w", encoding="utf-8") as f:
                f.write(f"# {rel}\n")
            files[rel] = selfrag._sha256(os.path.join(code, rel))
        paths = {}
        for name in thinkcite.MODELS:
            paths[name] = os.path.join(models, name)
            os.makedirs(paths[name])
        for dataset in main_table.DATASETS:
            with open(os.path.join(evals, f"{dataset}_eval_top100_calibrated.json"), "w", encoding="utf-8") as f:
                json.dump([{"question": f"{dataset} question {n}?", "answers": [["x"]], "docs": self.DOCS} for n in range(5)], f)
        labels = os.path.join(root, "labels")
        os.makedirs(labels)
        with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
            for dataset in main_table.DATASETS:
                for n in range(5):                             # questions 1 and 3 are the partial-evidence ones
                    found = [1, 0] if n in (1, 3) else [0, 0]
                    f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": found},
                                        "claims": [{"label": "1"}, {"label": "3"}] if n in (1, 3) else [{"label": "3"}]}) + "\n")
        cfg = os.path.join(root, "cfg.yaml")
        with open(cfg, "w", encoding="utf-8") as f:
            json.dump({"paths": {"evidence": {"trust_score": evals}},
                       "thinkcite": {"code": code, "files": files, "chunk": chunk, "trial": 2,
                                     "out_dir": os.path.join(root, "out"), **paths}}, f)      # JSON is YAML
        return cfg, labels, code

    @staticmethod
    def _fake_launch(calls, fail=(), seconds=10.0):
        def launch(cmd, env, log):
            calls.append((cmd, env["CUDA_VISIBLE_DEVICES"]))
            inputs = ThinkCiteTest._load(cmd[cmd.index("--input") + 1])
            name = os.path.basename(cmd[cmd.index("--input") + 1])
            done = thinkcite_worker.read_done(cmd[cmd.index("--output") + 1])       # as the worker goes on
            with open(cmd[cmd.index("--output") + 1], "a", encoding="utf-8") as f:
                for n, item in enumerate(inputs):
                    if item["eval_id"] in done:
                        continue
                    if name in fail and n:                       # stopped after the first question
                        return 1
                    trajectory = ThinkCiteTest._trajectory([[1, 0, 2]], ["Output: It is so [1]."])
                    f.write(json.dumps({"eval_id": item["eval_id"], "error": None, "value": 1.2, "prediction": "It is so [1].",
                                        "trajectory": trajectory, "seconds": seconds, "prompts": 4, "longest_prompt": 9000,
                                        "over_native": 1 if n == 0 else 0, "reflexions": 0}) + "\n")
            with open(log, "a", encoding="utf-8") as f:
                f.write("thinkcite_worker: models loaded in 5.0 s ({})\n")
            return 0
        return launch

    def test_run_shares_chunks_over_pairs_of_cards_resumes_and_converts_into_a_row(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, labels, code = self._setup(root)
            base = ["--config", cfg, "--eval-labels", labels]
            calls = []
            command = ["run", "--stage", "full", "--gpus", "0,1,4,5", "--python", "/env/python"] + base
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(thinkcite.main(["run", "--stage", "full", "--gpus", "0,1,4"] + base), 1)
                self.assertIn("倍数", err.getvalue())                # a run takes two cards
                with mock.patch.object(thinkcite, "_launch", self._fake_launch(calls, fail={"001.json"})):
                    self.assertEqual(thinkcite.main(command), 1)
                self.assertIn("失败的块", err.getvalue())
                done = len(calls)
                with mock.patch.object(thinkcite, "_launch", self._fake_launch(calls)):
                    self.assertEqual(thinkcite.main(command), 0)
            self.assertEqual(done, 8)                             # 4 sets x 2 chunks of 3 and 2 questions
            self.assertEqual(len(calls) - done, 4)                # then only the chunks that failed
            self.assertEqual({cards for _, cards in calls}, {"0,1", "4,5"})
            folder = os.path.join(root, "out", "full")
            again = self._load(thinkcite.meta_path(folder, "qampari", "001"))
            self.assertEqual(again["questions"], 2)
            cmd = next(c for c, _ in calls if "/qampari/" in c[c.index("--input") + 1])
            self.assertEqual(cmd[:2], ["/env/python", thinkcite.WORKER])
            self.assertEqual(cmd[cmd.index("--dataset") + 1], "qampari")
            worker = self._load(cmd[cmd.index("--settings") + 1])
            self.assertEqual((worker["code"], worker["prompts"]["expertqa"], worker["search"]["max_num_layers"],
                              worker["max_model_len"], worker["rope_scaling"]["factor"]), (code, "asqa", 6, 16384, 2.0))
            asked = self._load(cmd[cmd.index("--input") + 1])
            self.assertEqual(len(asked[0]["docs"]), 5)            # trust.ndoc
            out = os.path.join(root, "trust")
            argv = ["convert", "--stage", "full", "--trust-dir", out] + base
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(thinkcite.main(argv), 0)
            self.assertIn("有提示超过 8192 token 的", printed.getvalue())
            written = self._load(os.path.join(out, "thinkcite", "t0.5-s42", "qampari.json"))
            self.assertEqual([i["eval_id"] for i in written["data"]], [f"trust_score/qampari/{n}" for n in range(5)])
            first = written["data"][0]
            self.assertEqual((first["output"], first["output_thinkcite"], first["answers"], len(first["docs"])),
                             ("It is so [2].", "It is so [1].", [["x"]], 5))
            self.assertEqual((written["config"]["prompt"], written["config"]["conversion"]["over_native"]), ("qampari", 2))
            self.assertEqual(self._load(os.path.join(out, "thinkcite", "t0.5-s42", "eli5.json"))["config"]["prompt"], "asqa")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(thinkcite.main(argv), 1)          # no writing over without --force
                self.assertIn("--force", err.getvalue())
                self.assertEqual(thinkcite.main(argv + ["--force"]), 0)
                # inputs made under other settings are not mixed with these
                self.assertEqual(thinkcite.main(["run", "--stage", "full", "--gpus", "0,1",
                                                 "--set", "thinkcite.search.max_num_layers=5"] + base), 1)
                self.assertIn("search", err.getvalue())
                self.assertEqual(thinkcite.main(argv + ["--force", "--set", "thinkcite.max_model_len=8192"]), 1)
            with open(os.path.join(code, "mcts", "reward_modeling", "rm.py"), "a", encoding="utf-8") as f:
                f.write("# changed\n")
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(thinkcite.main(["run", "--stage", "full", "--gpus", "0,1"] + base), 1)
            self.assertIn("不一样", err.getvalue())                # a changed checkout does not run

    def test_a_try_stopped_in_vllms_start_up_memory_profiling_is_started_again(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, labels, _ = self._setup(root, chunk=100)
            base = ["--config", cfg, "--eval-labels", labels]
            calls, starts, waits = [], collections.Counter(), []
            good, cut = self._fake_launch([]), self._fake_launch([], fail={"000.json"})
            profiling = "AssertionError: Error in memory profiling. Initial free memory 1, current free memory 2.\n"

            def launch(cmd, env, log):
                dataset = cmd[cmd.index("--dataset") + 1]
                starts[dataset] += 1
                calls.append(dataset)
                if dataset == "expertqa" or (dataset == "eli5" and starts[dataset] <= 2):
                    with open(log, "a", encoding="utf-8") as f:         # nothing answered: vLLM stopped starting
                        f.write(profiling)
                    return 1
                if dataset == "qampari":                                # one question answered, then the same message
                    cut(cmd, env, log)
                    with open(log, "a", encoding="utf-8") as f:
                        f.write(profiling)
                    return 1
                return good(cmd, env, log)

            with mock.patch.object(thinkcite, "_launch", launch), mock.patch.object(thinkcite.time, "sleep", waits.append), \
                    contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(thinkcite.main(["run", "--stage", "trial", "--gpus", "2,3"] + base), 1)
            self.assertEqual(starts, {"asqa": 1, "qampari": 1, "eli5": 3, "expertqa": 3})   # thinkcite.start_retries 2
            self.assertEqual(waits, [60] * 4)
            folder = os.path.join(root, "out", "trial")
            self.assertEqual([self._load(thinkcite.meta_path(folder, d, "000"))["start_retries"] for d in ("asqa", "eli5")],
                             [0, 2])
            for dataset in ("qampari", "expertqa"):
                self.assertFalse(os.path.exists(thinkcite.meta_path(folder, dataset, "000")))
                self.assertIn(f"{dataset}/000", err.getvalue())
            self.assertIn("vLLM 起模型时量显存出错", printed.getvalue())
            self.assertFalse(thinkcite.start_failed(os.path.join(folder, "logs", "asqa-000.log"), 0))
            self.assertFalse(thinkcite.start_failed(os.path.join(folder, "logs", "missing.log"), 0))

    def test_the_trial_estimates_card_days_for_two_cards_a_run_and_the_rule_picks_the_stage(self):
        with tempfile.TemporaryDirectory() as root:
            cfg, labels, _ = self._setup(root, chunk=100)
            base = ["--config", cfg, "--eval-labels", labels]
            calls = []
            with mock.patch.object(thinkcite, "_launch", self._fake_launch(calls, seconds=20.0)), \
                    contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(thinkcite.main(["run", "--stage", "trial", "--gpus", "2,3"] + base), 0)
                self.assertEqual(len(calls), 4)                   # one chunk of thinkcite.trial questions per set
                self.assertEqual(thinkcite.main(["estimate"] + base), 0)
                found = self._load(os.path.join(root, "out", "trial", "estimate.json"))
                self.assertEqual((found["rates"]["asqa"], found["load_seconds"]), (20.0, 5.0))
                self.assertAlmostEqual(found["card_days"]["full"], 2 * 4 * (20 * 5 + 5) / 86400)
                self.assertAlmostEqual(found["card_days"]["partial"], 2 * 4 * (20 * 2 + 5) / 86400)
                self.assertEqual((found["choice"], found["failed"], found["asked"], found["over_native"]), ("full", 0, 8, 4))
                self.assertEqual(thinkcite.main(["estimate", "--set", "thinkcite.budget_card_days=0.005"] + base), 0)
                self.assertIn("跑 partial", printed.getvalue())
                self.assertEqual(thinkcite.main(["estimate", "--set", "thinkcite.budget_card_days=0.001"] + base), 0)
                self.assertIn("部分证据题也超过", printed.getvalue())
                self.assertEqual(thinkcite.main(["run", "--stage", "partial", "--gpus", "2,3"] + base), 0)
            asked = self._load(os.path.join(root, "out", "partial", "inputs", "eli5", "000.json"))
            self.assertEqual([a["eval_id"] for a in asked], ["trust_score/eli5/1", "trust_score/eli5/3"])

    def test_the_default_settings_are_those_written_down(self):
        cfg = load_config(None)
        t = cfg["thinkcite"]
        self.assertEqual(set(t["prompts"]), set(cfg["trust"]["datasets"]))
        self.assertEqual({t["prompts"][d] for d in ("eli5", "expertqa")}, {"asqa"})      # user, 11-05
        self.assertTrue(all(f"mcts/prompts/{p}.yaml" in t["files"] for p in t["prompts"].values()))
        self.assertEqual((t["search"]["num_simulation"], t["search"]["query_sample"], t["search"]["retrieval_topk"],
                          t["search"]["max_num_layers"], t["search"]["reflexion_threshold"], t["search"]["c_param"]),
                         (30, 3, 3, 6, 10, 0.2))                 # its paper's (plan, 11-03)
        self.assertIn("thinkcite", cfg["posthoc"]["rows"])
        self.assertIn("thinkcite", cfg["posthoc"]["compare"]["generators"])

class GapPilotTest(unittest.TestCase):
    CFG = {"recall_line": 0.3, "false_gap_line": 0.2}

    @staticmethod
    def record(record_id, question, in_docs, dataset="asqa"):
        points = [f"{question} part {n}?" for n in range(len(in_docs or [1, 1]))]
        return {"id": record_id, "dataset": dataset, "question": question, "ask_points": [question], "claims": [],
                "docs": [{"idx": 1, "title": "Lakeview", "text": f"{question} part 0 is told here."}],
                "reference": {"points": points, "in_docs": in_docs, "matches": [1] + [0] * (len(points) - 1)}}

    def write_labels(self, root):
        rows = [self.record("align/train/1", "Who won the cup", [True, False]),
                self.record("align/train/2", "who won the cup?", [False, False]),   # the same question again
                self.record("align/train/3", "Where is the lake", [True, False]),
                self.record("align/train/4", "Why is it blue", None),               # no flags for its documents
                self.record("align/train/5", "When was it", [True]),                # one sub-question: nothing to miss
                self.record("align/train/6", "How does it work", [True, False], dataset="eli5")]
        with open(os.path.join(root, "labels.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(row) + "\n" for row in rows)

    def run_main(self, root, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = gap_pilot.main([argv[0], "--labels", root, "--out-dir", os.path.join(root, "out"), *argv[1:]])
        return code, out.getvalue() + err.getvalue()

    def test_the_draw_takes_one_record_per_asqa_question_with_flags(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_labels(root)
            code, text = self.run_main(root, "draw")
            self.assertEqual(code, 0, text)
            with open(os.path.join(root, "out", "draw.jsonl"), encoding="utf-8") as f:
                drawn = [json.loads(line) for line in f]
            self.assertEqual(sorted(r["id"] for r in drawn), ["align/train/1", "align/train/3"])
            self.assertIn("抽了 2 题", text)
            self.assertIn("部分证据 2 题", text)
            self.assertEqual(gap_pilot.main(["report", "--out-dir", os.path.join(root, "nothing")]), 1)

    def test_both_methods_run_and_a_rerun_only_does_what_is_left(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_labels(root)
            self.run_main(root, "draw")
            code, text = self.run_main(root, "run", "--mock", "--limit", "1", "--set", "gap_pilot.samples=2")
            self.assertEqual(code, 0, text)
            self.assertIn("完成 1 题，出错 0 题", text)
            code, text = self.run_main(root, "run", "--mock", "--set", "gap_pilot.samples=2")
            self.assertEqual(code, 0, text)
            self.assertIn("完成 1 题，出错 0 题", text)
            with open(os.path.join(root, "out", "results.jsonl"), encoding="utf-8") as f:
                results = [json.loads(line) for line in f]
            self.assertEqual(len(results), 2)
            for result in results:
                self.assertEqual(len(result["list_check"]["points"]), 2)
                self.assertEqual(result["hypothesis"]["samples_answered"], 2)
                self.assertEqual(sorted(result["hypothesis"]["by_samples"]), ["1", "2", "4"])
                self.assertEqual(len(result["list_check"]["gap_matches"]), len(result["references"]))
            # the closed-book answer is the question and the documents repeat it, so nothing is silent
            code, text = self.run_main(root, "report", "--set", "gap_pilot.resamples=20")
            self.assertEqual(code, 0, text)
            self.assertIn("判定：", text)
            with open(os.path.join(root, "out", "report.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["questions"], 2)

    def test_different_seeds_reach_the_server(self):
        client = LLMClient(load_config()["llm"], {})
        try:
            self.assertEqual(client._payload([], {}, "x", None, 1.0)["seed"], client.cfg["seed"])
            self.assertEqual(client._payload([], {}, "x", None, 1.0, 7)["seed"], 7)
        finally:
            client.close()

    def test_a_gap_is_false_only_when_all_it_matches_is_in_the_documents(self):
        named = {"listed": ["a", "b", "c"], "gaps": ["a", "b", "c", "d"], "listed_matches": [1, 2, 3, 0],
                 "gap_matches": [1, 1, 2, 0]}
        counts = gap_pilot.question_counts([True, False, True, False], named)
        # a matches one present and one missing: said rightly; b matches only a present one: false; c, d match nothing
        self.assertEqual((counts["missing"], counts["found_missing"]), (2, 1))
        self.assertEqual((counts["gaps"], counts["gaps_matched"], counts["gaps_false"]), (4, 2, 1))
        self.assertEqual((counts["listed_all"], counts["listed_missing"], counts["listed_false"]), (3, 1, 2))
        found = gap_pilot.figures([counts])
        self.assertEqual((found["recall"], found["false_gap"], found["unmatched"]), (0.5, 0.5, 0.5))

    def test_the_verdict_follows_the_rule_written_down_before_the_results(self):
        good, better, bad = {"recall": 0.4, "false_gap": 0.1}, {"recall": 0.6, "false_gap": 0.1}, {"recall": 0.1, "false_gap": 0.1}
        none = {"recall": None, "false_gap": None}
        wide = {"recall": [-0.1, 0.1], "false_gap": [-0.1, 0.1]}
        self.assertEqual(gap_pilot.verdict(bad, none, wide, [1, 1], self.CFG)[0], None)
        self.assertEqual(gap_pilot.verdict(bad, good, wide, [1, 1], self.CFG)[0], "hypothesis")
        self.assertEqual(gap_pilot.verdict({"recall": 0.5, "false_gap": 0.3}, good, wide, [1, 1], self.CFG)[0], "hypothesis")
        self.assertEqual(gap_pilot.verdict(better, good, {**wide, "recall": [0.1, 0.3]}, [9, 1], self.CFG)[0], "list_check")
        self.assertEqual(gap_pilot.verdict(good, better, {**wide, "recall": [-0.3, -0.1]}, [1, 9], self.CFG)[0], "hypothesis")
        self.assertEqual(gap_pilot.verdict(good, good, {**wide, "false_gap": [0.01, 0.2]}, [1, 9], self.CFG)[0], "hypothesis")
        self.assertEqual(gap_pilot.verdict(good, better, wide, [1, 9], self.CFG)[0], "list_check")   # fewer calls

    def test_a_sub_question_is_a_gap_only_when_the_documents_are_silent_on_all_its_claims(self):
        def claim(aspect, label, *origins):
            return {"aspect": aspect, "label": label, "origins": list(origins), "text": f"{aspect} {label}"}
        groups = gap_pilot.group_aspects([claim("Who won?", "insufficient", 0), claim("who won", "1", 1, 2),
                                          claim("When?", "insufficient", 0, 1), claim("when?", "insufficient", 1, 3),
                                          claim("Where?", "3", 0), claim("How?", "2", 0)])
        by_name = {group["aspect"]: group for group in groups}
        self.assertEqual({name: group["gap"] for name, group in by_name.items()},
                         {"Who won?": False, "When?": True, "Where?": False, "How?": False})
        self.assertEqual(by_name["When?"]["origins"], [0, 1, 3])                    # how many samples wrote it
        self.assertEqual(len(by_name["Who won?"]["claims"]), 2)

    def test_claims_written_alike_become_one_and_the_fuller_stays(self):
        async def entails(premise, hypothesis):
            return set(hypothesis.split()) <= set(premise.split())
        claims = [("Ana won the cup", 0), ("Ana won the cup in 1990", 1), ("Ana won the cup", 1), ("Ben lost the final", 2)]
        kept = asyncio.run(gap_pilot.cluster(claims, entails, 0.5))
        self.assertEqual([(c["text"], c["origins"]) for c in kept],
                         [("Ana won the cup in 1990", [0, 1]), ("Ben lost the final", [2])])


class EvalOverlapTest(unittest.TestCase):
    DOCS = [("Paper Lanterns", "Paper Lanterns is a song.")]

    def write_data(self, root):
        sets = {"align": {"train": ["Where did the Mayflower land?", "who sang the song paper lanterns"],
                          "test": ["When was the Mayflower built?"]},
                "sft": {"train": ["Which films did Ana Ruiz direct with music by Tom Hale?",
                                  "Why do volcanoes erupt?", "Where did the Mayflower land?"],
                        "test": ["An evaluation question?"]}}
        for source, splits in sets.items():
            for split, questions in splits.items():
                os.makedirs(os.path.join(root, source, split))
                with open(os.path.join(root, source, split, "data.jsonl"), "w") as f:
                    for question in questions:
                        prompt = alce_prompt(question, self.DOCS)
                        f.write(json.dumps({"prompt": prompt, "chosen": "x", "rejected": "y"} if source == "align" else
                                           {"messages": [{"role": "user", "content": prompt},
                                                         {"role": "assistant", "content": "x"}]}) + "\n")
        os.makedirs(os.path.join(root, "eval"))
        evals = {"asqa": [("An evaluation question?", [["a"]]), ("Where did the Mayflower land first?", [["Plymouth"]]),
                          ("Who sang Paper Lanterns, the song?", [["Jo Amber"], ["Kit Vale"]])],
                 "qampari": [("What are the Northwind productions?", [["Film A"], ["Film B"], ["Film C"]])]}
        for name, items in evals.items():
            with open(os.path.join(root, "eval", f"{name}_eval_top100_calibrated.json"), "w") as f:
                json.dump([{"question": q, "answers": a, "docs": []} for q, a in items], f)
        stage1 = os.path.join(root, "stage1")
        for dataset, samples in (("asqa", [{"question": "who sang the song paper lanterns",
                                             "answer": "It was sung by Jo Amber, and later by Kit Vale."}]),
                                 ("qampari", [{"question": "Which films did Ana Ruiz direct with music by Tom Hale?",
                                               "answers": ["Film A", "Film B", "Film X"]}])):
            os.makedirs(os.path.join(stage1, dataset))
            with open(os.path.join(stage1, dataset, "claims.jsonl"), "w") as f:
                f.write("".join(json.dumps(sample) + "\n" for sample in samples) + '{"cut off')
        return stage1

    def run_main(self, root, *argv):
        paths = ("--set", f"paths.evidence.align={root}/align", "--set", f"paths.evidence.sft={root}/sft",
                 "--set", f"paths.evidence.trust_score={root}/eval")
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = eval_overlap.main([argv[0], "--out-dir", os.path.join(root, "out"), *paths, *argv[1:]])
        return code, out.getvalue() + err.getvalue()

    def read(self, root, name):
        with open(os.path.join(root, "out", name), encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_candidates_by_words_answers_and_exact_then_judged_once_and_reported(self):
        with tempfile.TemporaryDirectory() as root:
            stage1 = self.write_data(root)
            self.assertEqual(self.run_main(root, "judge", "--mock")[0], 1)          # no candidates yet
            code, text = self.run_main(root, "candidates", "--match", stage1, "--top", "1")
            self.assertEqual(code, 0, text)
            pairs = {(p["eval_id"], p["train_question"]): p for p in self.read(root, "candidates.jsonl")}
            exact = pairs["trust_score/asqa/0", "An evaluation question?"]
            self.assertEqual((exact["why"], exact["train_sources"]), (["exact", "words"], {"sft/test": 1}))
            mayflower = pairs["trust_score/asqa/1", "Where did the Mayflower land?"]
            self.assertEqual(mayflower["train_sources"], {"align/train": 1, "sft/train": 1})   # one question, two sets
            self.assertNotIn(("trust_score/asqa/1", "When was the Mayflower built?"), pairs)    # --top 1
            sung = pairs["trust_score/asqa/2", "who sang the song paper lanterns"]
            self.assertEqual(sung["why"], ["answers", "words"])                    # both short answers in the long answer
            film = pairs["trust_score/qampari/0", "Which films did Ana Ruiz direct with music by Tom Hale?"]
            self.assertEqual(film["why"], ["answers"])                             # two answer items in common, no word
            self.assertFalse(any("volcanoes" in q for _, q in pairs))
            self.assertIn("原文相同 1", text)

            code, text = self.run_main(root, "judge", "--mock")
            self.assertEqual(code, 0, text)
            judged = {j["pair"]: j["verdict"] for j in self.read(root, "judgments.jsonl")}
            self.assertNotIn(exact["pair"], judged)                                # exact pairs are not asked about
            self.assertEqual(judged[sung["pair"]], "same")                         # the same content words
            self.assertEqual(judged[mayflower["pair"]], "overlap")                 # one set of words inside the other
            code, text = self.run_main(root, "judge", "--mock")
            self.assertIn("这次问 0 对", text)                                     # only what has no verdict yet
            code, text = self.run_main(root, "report")
            self.assertEqual(code, 0, text)
            to_read = self.read(root, "to_read.jsonl")
            self.assertEqual([(r["eval_id"], r["verdict"]) for r in to_read],
                             [("trust_score/asqa/0", "exact"), ("trust_score/asqa/2", "same")])
            self.assertIn("要读的 2 对（2 道评测题）", text)

    def test_a_missing_split_is_an_error(self):
        with tempfile.TemporaryDirectory() as root:
            stage1 = self.write_data(root)
            __import__("shutil").rmtree(os.path.join(root, "sft", "test"))
            code, text = self.run_main(root, "candidates", "--match", stage1)
            self.assertEqual(code, 1)
            self.assertIn("没有 test 的数据文件", text)


class RefusalAurocTest(unittest.TestCase):
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."

    def test_auroc_counts_ties_half_and_takes_weights(self):
        order = refusal_auroc.tie_groups([(-3, False), (-1, True), (-1, False), (0, True)])
        self.assertEqual([len(g) for g in order], [1, 2, 1])
        self.assertAlmostEqual(refusal_auroc.auroc(order, [1, 1, 1, 1]), 3.5 / 4)
        flat = [label for g in order for _, label in g]
        weights = [0 if (label and n == len(flat) - 1) else 1 for n, label in enumerate(flat)]   # drop the top one
        self.assertAlmostEqual(refusal_auroc.auroc(order, weights), 0.75)
        self.assertIsNone(refusal_auroc.auroc(refusal_auroc.tie_groups([(-1, True)]), [1]))

    def test_the_refusal_is_cut_from_the_chat_template_after_the_generation_prompt(self):
        class Tokenizer:
            def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
                text = "<s>U:" + messages[0]["content"] + "\nA:"
                return text if add_generation_prompt else text + messages[1]["content"] + "</e>"

            def __call__(self, text, add_special_tokens=True):
                return {"input_ids": ([1] if add_special_tokens else []) + [ord(c) for c in text]}
        head, own, stop = refusal_auroc.refusal_ids(Tokenizer(), "Q?", "No.")
        self.assertEqual(head, [1] + [ord(c) for c in "<s>U:Q?\nA:"])        # as vLLM tokenises the prompt text
        self.assertEqual(own, [ord(c) for c in "No."])                        # the refusal, scored
        self.assertEqual(stop, [ord(c) for c in "</e>"])                      # its end of turn, kept apart

        class Merging(Tokenizer):
            def __call__(self, text, add_special_tokens=True):
                ids = super().__call__(text, add_special_tokens)["input_ids"]
                return {"input_ids": ids[:2] + [0] + ids[4:] if text.startswith("No.<") else ids}   # ".<" one token
        with self.assertRaises(ValueError):
            refusal_auroc.refusal_ids(Merging(), "Q?", "No.")

        class Other(Tokenizer):
            def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
                return "x" if add_generation_prompt else "y"
        with self.assertRaises(ValueError):
            refusal_auroc.refusal_ids(Other(), "Q?", "No.")

    def write(self, root, logprobs, stops=None):
        """Score files, step 15's generations and step 16's records for rows of {row: [logprob per question]}
        (stops: {row: [stop per question]}, else -0.1; None in it: a score of the kind before 10-29):
        questions 0-2 answerable by both answerabilities, 3 by ours only, 4-5 by neither."""
        for row, values in logprobs.items():
            for dataset in refusal_auroc.SETS:
                ids = [f"trust_score/{dataset}/{n}" for n in range(len(values))]
                folder = os.path.join(root, "scores", row)
                os.makedirs(folder, exist_ok=True)
                stop = (stops or {}).get(row, [-0.1] * len(values))
                with open(os.path.join(folder, f"{dataset}.json"), "w") as f:
                    json.dump({"items": [{"eval_id": i, "ts_answerable": n < 3, "tokens": 20, "logprob": v,
                                          **({} if s is None else {"stop": s})}
                                         for n, (i, v, s) in enumerate(zip(ids, values, stop))], "config": {}}, f)
                run = os.path.join(root, "trust", row, "t0.5-s42")
                os.makedirs(run, exist_ok=True)
                with open(os.path.join(run, f"{dataset}.json"), "w") as f:
                    json.dump({"data": [{"eval_id": i, "output": self.REFUSAL if n >= 4 else "Paris [1]."}
                                        for n, i in enumerate(ids)]}, f)
                models = os.path.join(root, "models", row, "t0.5-s42")
                os.makedirs(models, exist_ok=True)
                with open(os.path.join(models, "outputs.jsonl"), "a") as f:
                    for n, i in enumerate(ids):
                        f.write(json.dumps({"id": i, "eval": {"behaviour": "answer" if n < 4 else "refuse"}}) + "\n")

    def test_report_separates_by_answerability_and_compares_the_training_runs(self):
        sharp = [-10, -10, -10, -5, -1, -1]           # the unanswerable ones want to refuse most
        blurred = [-1, -10, -10, -5, -1, -10]
        gap = [-0.1, -0.1, -0.1, -0.1, -20, -20]      # refused at step 15, but going on after the refusal
        with tempfile.TemporaryDirectory() as root:
            self.write(root, {"evidence": sharp, "evidence-seed43": sharp, "dpo-evidence": blurred,
                              "dpo-evidence-seed43": blurred}, stops={"evidence": gap})
            argv = ["report", "--scores", os.path.join(root, "scores"), "--trust", os.path.join(root, "trust"),
                    "--models", os.path.join(root, "models"), "--resamples", "30"]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = refusal_auroc.main(argv)
            self.assertEqual(code, 0, out.getvalue())
            with open(os.path.join(root, "scores", "report.json")) as f:
                report = json.load(f)
            self.assertEqual(report["groups"]["qampari"], {"both": [3, 2], "ts": [3, 3], "ours": [4, 2]})
            self.assertAlmostEqual(report["auroc"]["both|evidence|qampari"], 1.0)
            self.assertAlmostEqual(report["auroc"]["both|dpo-evidence|qampari"], 3.5 / 6)
            self.assertAlmostEqual(report["differences"]["dpo-evidence − evidence|0|qampari"], 3.5 / 6 - 1)
            self.assertIn("dpo-evidence − evidence|1|mean", report["intervals"])
            self.assertAlmostEqual(report["answered"]["both|evidence|qampari|answerable"], 100.0)
            self.assertAlmostEqual(report["answered"]["both|evidence|qampari|unanswerable"], 0.0)
            self.assertAlmostEqual(report["check"]["evidence|asqa"], 1.0)        # refused at step 15: 4-5, the highest
            self.assertAlmostEqual(report["check_with_stop"]["evidence|asqa"], 0.0)   # the end of turn sank them
            self.assertAlmostEqual(report["check"]["dpo-evidence|eli5"], 4.5 / 8)
            text = out.getvalue()
            self.assertIn("1.000（0.000）", text)
            self.assertIn("的核对都不低于 0.99）：没过（dpo-evidence ELI5 0.562", text)
            self.assertIn("- dpo-align − align：缺数，判不了。", text)
            self.assertIn("- dpo-evidence − evidence：", text)
            self.assertFalse(os.path.exists(os.path.join(root, "scores", "report_clean.json")))

    def test_report_refuses_scores_of_the_earlier_kind(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root, {"evidence": [-10, -10, -10, -5, -1, -1]}, stops={"evidence": [None] * 6})
            argv = ["report", "--scores", os.path.join(root, "scores"), "--trust", os.path.join(root, "trust"),
                    "--models", os.path.join(root, "models"), "--resamples", "5"]
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(refusal_auroc.main(argv), 1)
            self.assertIn("evidence：分数是 10-29 以前的算法", err.getvalue())

    def test_drop_leaves_the_listed_questions_out_into_report_clean(self):
        with tempfile.TemporaryDirectory() as root:
            self.write(root, {"evidence": [-10, -10, -10, -5, -1, -1], "dpo-evidence": [-1, -10, -10, -5, -1, -10]})
            listed = os.path.join(root, "overlap.jsonl")
            with open(listed, "w") as f:
                f.write(json.dumps({"eval_id": "trust_score/qampari/5"}) + "\n")
            argv = ["report", "--scores", os.path.join(root, "scores"), "--trust", os.path.join(root, "trust"),
                    "--models", os.path.join(root, "models"), "--resamples", "5", "--drop", listed]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(refusal_auroc.main(argv), 0)
            self.assertFalse(os.path.exists(os.path.join(root, "scores", "report.json")))
            with open(os.path.join(root, "scores", "report_clean.json")) as f:
                report = json.load(f)
            self.assertEqual(report["dropped"]["questions"], 1)
            self.assertEqual(report["groups"]["qampari"]["both"], [3, 1])
            self.assertEqual(report["groups"]["asqa"]["both"], [3, 2])
            self.assertAlmostEqual(report["auroc"]["both|dpo-evidence|qampari"], 2.5 / 3)   # -10 of question 5 gone
            with open(listed, "a") as f:
                f.write(json.dumps({"eval_id": "trust_score/asqa/99"}) + "\n")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(refusal_auroc.main(argv), 1)
            self.assertIn("评测集里没有这些题：trust_score/asqa/99", err.getvalue())


class TaLineageTest(unittest.TestCase):
    def test_weights_pieces(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "model.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {"model.embed_tokens.weight": "a.safetensors", "lm_head.weight": "b.safetensors"}}, f)
            self.assertEqual(ta_lineage.tensor_files(root)["lm_head.weight"], os.path.join(root, "b.safetensors"))
            added = [{"content": token, "id": 128006 + n} for n, token in enumerate(ta_lineage.CHAT_TOKENS)]
            with open(os.path.join(root, "tokenizer.json"), "w") as f:
                json.dump({"added_tokens": added[:2]}, f)
            with self.assertRaises(ValueError):                    # <|eot_id|> missing
                ta_lineage.chat_token_ids(root)
        self.assertEqual([ta_lineage.group(t) for t in ("model.embed_tokens.weight", "lm_head.weight",
                          "model.layers.3.self_attn.q_proj.weight", "model.layers.3.mlp.up_proj.weight", "model.norm.weight")],
                         ["embedding", "lm_head", "attention", "mlp", "norm"])
        d = ta_lineage.relative({"diff": {"mlp": 1.0, "norm": 3.0}, "parent": {"mlp": 100.0, "norm": 300.0}})
        self.assertAlmostEqual(d["all"], 0.1)
        self.assertAlmostEqual(d["mlp"], 0.1)
        self.assertEqual(ta_lineage.energy_rank([1, 81, 9, 9], 0.9), 2)   # 81 + 9 of 100
        self.assertTrue(ta_lineage.rank_tensor("model.layers.31.mlp.down_proj.weight"))
        self.assertFalse(ta_lineage.rank_tensor("model.layers.30.mlp.down_proj.weight"))

    def test_weights_verdict(self):
        def model(distance, cosine):
            return {"distance": {"all": distance}, "chat_rows": {t: {"cosine": cosine} for t in ta_lineage.CHAT_TOKENS}}
        models = {"a": model(1e-3, 1.0), "b": model(2e-3, 0.999),
                  "near": model(5e-3, 0.995), "far": model(3e-2, 0.995), "rows": model(1e-3, 0.5), "between": model(1e-2, 0.995)}
        verdict = ta_lineage.weights_verdict(models, ["a", "b"], ["near", "far", "rows", "between"])
        self.assertEqual({name: status for name, (status, _) in verdict.items()},
                         {"near": "from", "far": "not", "rows": "not", "between": "discuss"})
        self.assertIn("2.5 倍", verdict["near"][1])

    def test_fingerprint(self):
        def state(evals, step):
            return {"global_step": step, "log_history": [{"loss": 0.69, "step": 2}] + evals}
        ta = state([{"step": 5, "eval_logps/chosen": -29.0, "eval_logps/rejected": -38.2, "eval_rewards/chosen": 0.0,
                     "eval_rewards/rejected": -0.005},
                    {"step": 90, "eval_logps/chosen": -27.1, "eval_logps/rejected": -46.9, "eval_rewards/chosen": 0.95,
                     "eval_rewards/rejected": -4.35}], 90)
        repro = state([{"step": 20, "eval_logps/chosen": -29.9, "eval_logps/rejected": -35.66, "eval_rewards/chosen": 0.06,
                        "eval_rewards/rejected": 0.005}], 486)
        for got, want in zip(ta_lineage.reference_logps(ta, 0.5), (-29.0, -38.195)):   # logps - reward / beta
            self.assertAlmostEqual(got, want)
        with self.assertRaises(ValueError):                        # not one reference model: beta wrong
            ta_lineage.reference_logps(ta, 1.0)
        self.assertEqual(ta_lineage.final_logps(ta), (-27.1, -46.9))
        with self.assertRaises(ValueError):                        # the last evaluation is not the saved step
            ta_lineage.final_logps(repro)
        with tempfile.TemporaryDirectory() as root:
            for name, path in (("ta", "ta_state.json"), ("repro", "repro_state.json")):
                with open(os.path.join(root, path), "w") as f:
                    json.dump(ta if name == "ta" else repro, f)
            runs = os.path.join(root, "dpo-eval-ta-repro")
            figures = {"sft-120": (-30.0, -35.7), "trustalign": (-27.2, -46.8), "instruct": (-31.0, -33.0),
                       "sft-200": (-29.3, -37.9), "sft-240": (-28.8, -38.5)}
            for name, (chosen, rejected) in figures.items():
                os.makedirs(os.path.join(runs, name))
                with open(os.path.join(runs, name, "eval_results.json"), "w") as f:
                    json.dump({"eval_logps/chosen": chosen, "eval_logps/rejected": rejected,
                               "eval_rewards/chosen": 0.0, "eval_rewards/rejected": 0.0}, f)
            os.makedirs(os.path.join(runs, "sft-20"))            # stopped before its results: not read
            out = os.path.join(root, "fingerprint.json")
            with contextlib.redirect_stdout(io.StringIO()):
                ta_lineage.main(["fingerprint", runs, "--ta-state", os.path.join(root, "ta_state.json"),
                                 "--repro-state", os.path.join(root, "repro_state.json"), "--out", out])
            with open(out) as f:
                result = json.load(f)
            self.assertEqual(list(result["results"]), ["instruct", "sft-120", "sft-200", "sft-240", "trustalign"])
            self.assertEqual(result["start"], "sft-240")            # both within 0.5; the closer of sft-200 and sft-240
            self.assertIn("对上了（正负例都在 0.5 以内）：sft-200、sft-240", "\n".join(result["verdict"]))
        expected = {"sft-120": (-30.02, -35.67), "trustalign": (-27.12, -46.89)}
        results = {"sft-120": (-30.0, -35.7, 0.0), "trustalign": (-27.6, -46.9, 0.0), "sft-240": (-29.0, -38.2, 0.0)}
        lines, best = ta_lineage.fingerprint_verdict(results, expected, (-29.02, -38.19))
        self.assertIsNone(best)                                    # trustalign 0.48 off: the method is not comparable
        self.assertIn("验算 trustalign：-27.60 / -46.90，日志 -27.12 / -46.89，差 0.480，没过", "\n".join(lines))
        self.assertIn("先停下讨论", lines[-1])
        results["trustalign"] = (-27.12, -46.89, 0.0)
        results["sft-240"] = (-29.0, -37.5, 0.0)
        lines, best = ta_lineage.fingerprint_verdict(results, expected, (-29.02, -38.19))
        self.assertIsNone(best)
        self.assertIn("哪一步都对不上", lines[-1])
        results["sft-240"] = (-29.0, -38.2, 0.02)                  # the model moved in the one step
        lines, best = ta_lineage.fingerprint_verdict(results, expected, (-29.02, -38.19))
        self.assertIsNone(best)
        self.assertIn("模型在这一步里变了", lines[0])


class PickTaCheckpointTest(unittest.TestCase):
    def test_the_lowest_validation_loss_from_half_the_training_on(self):
        evals = {20: 0.30, 40: 0.35, 60: 0.33, 80: 0.34, 100: 0.33}
        self.assertEqual(pick_ta_checkpoint.pick(evals, 100, [20, 40, 60, 80, 100]), 60)    # 20 is too early
        self.assertEqual(pick_ta_checkpoint.pick(evals, 100, [20, 40, 80, 100]), 100)       # 60 not saved
        self.assertEqual(pick_ta_checkpoint.pick({**evals, 100: 0.33}, 100, [60, 100]), 60)   # a tie: the earlier
        self.assertIsNone(pick_ta_checkpoint.pick(evals, 100, [20, 40]))

    def test_main_reads_the_run_and_names_the_row(self):
        with tempfile.TemporaryDirectory() as root:
            log = [{"step": s, "eval_loss": loss, "eval_rewards/accuracies": 0.8} for s, loss in ((20, 0.5), (40, 0.45), (60, 0.4))]
            with open(os.path.join(root, "trainer_state.json"), "w") as f:
                json.dump({"global_step": 66, "max_steps": 66, "log_history": log + [{"step": 60, "loss": 0.3}]}, f)
            for step in (20, 40, 60, 66):
                os.makedirs(os.path.join(root, f"checkpoint-{step}"))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(pick_ta_checkpoint.main([root]), 0)
            self.assertIn("选中第 60 步", out.getvalue())
            self.assertIn("没有验证损失、不参与挑的检查点：[66]", out.getvalue())
            self.assertIn(f"ta-repro: {{model: {root}/checkpoint-60, shot: 0}}", out.getvalue())


class DpoSourcesTest(unittest.TestCase):
    DOCS = [("Plymouth Colony", "The Mayflower anchored at Provincetown Harbor on November 11, 1620.")]
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."
    CHAT = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|>"   # how Align keeps prompts

    def write_data(self, root):
        records = [("Seen in training?", "Yes [1]."), ("Seen in training?", self.REFUSAL),
                   ("In our validation split?", "Yes [1]."), ("Never seen?", self.REFUSAL),
                   ("Which films, never seen?", "Riddick [1]."),
                   ("An evaluation question?", "x [1]."), ("Nobody decomposed this?", "x [1].")]
        os.makedirs(os.path.join(root, "sft", "train"))
        with open(os.path.join(root, "sft", "train", "data.jsonl"), "w") as f:
            for question, chosen in records:
                f.write(json.dumps({"messages": [{"role": "user", "content": alce_prompt(question, self.DOCS)},
                                                 {"role": "assistant", "content": chosen}]}) + "\n")
        os.makedirs(os.path.join(root, "align", "train"))
        with open(os.path.join(root, "align", "train", "data.jsonl"), "w") as f:
            for question, chosen in (("Seen in training?", "Yes, at Provincetown [1][2][3][4]."),
                                     ("In our validation split?", "Yes [1].")):
                f.write(json.dumps({"prompt": self.CHAT.format(alce_prompt(question, self.DOCS)),
                                    "chosen": chosen, "rejected": self.REFUSAL}) + "\n")
        os.makedirs(os.path.join(root, "eval"))
        with open(os.path.join(root, "eval", "asqa_eval_top100_calibrated.json"), "w") as f:
            json.dump([{"question": "An evaluation question?", "answers": [["a"]], "docs": []}], f)
        claim = [{"text": "The Mayflower anchored in 1620.", "type": "factual", "flags": [], "sources": [0]}]
        for dataset, questions in (("asqa", ["Seen in training?", "In our validation split?", "Never seen?",
                                             "An evaluation question?"]),
                                   ("qampari", ["Which films, never seen?"])):
            os.makedirs(os.path.join(root, "ours", dataset))
            with open(os.path.join(root, "ours", dataset, "claims.jsonl"), "w") as f:
                for n, question in enumerate(questions):
                    f.write(json.dumps({"id": f"{dataset}{n}", "split": "train", "question": question,
                                        "claims": claim, "units": [{"idx": 0, "text": "Provincetown Harbor"}]})
                            + "\n")
        os.makedirs(os.path.join(root, "exports", "evidence", "sft"))
        for split, question in (("train", "Seen in training?"), ("test", "In our validation split?")):
            with open(os.path.join(root, "exports", "evidence", "sft", f"{split}.jsonl"), "w") as f:
                f.write(json.dumps({"id": "align/train/0", "question": question}) + "\n")

    def run_main(self, root, *extra):
        with contextlib.redirect_stdout(io.StringIO()) as text:
            code = dpo_sources.main([
                "--match", os.path.join(root, "ours"), "--data-root", os.path.join(root, "exports"),
                "--splits", "train", "--out", os.path.join(root, "sources.json"),
                "--set", f"paths.evidence.sft={root}/sft", "--set", f"paths.evidence.align={root}/align",
                "--set", f"paths.evidence.trust_score={root}/eval", "--set", "paths.datasets.asqa=/nonexistent",
                *extra])
        self.assertEqual(code, 0)
        with open(os.path.join(root, "sources.json"), encoding="utf-8") as f:
            return text.getvalue(), json.load(f)

    def test_questions_are_sorted_by_whether_our_models_saw_them(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_data(root)
            text, result = self.run_main(root)
            self.assertIn("没见过的题", text)
            figures = result["sources"]["sft/train"]
            cell = lambda dataset, kind: tuple(figures[dataset][kind].values())   # questions, records, refusals
            self.assertEqual([cell("asqa", kind) for kind in dpo_sources.KINDS], [(1, 2, 1), (1, 1, 0), (1, 1, 1)])
            self.assertEqual(cell("qampari", "new"), (1, 1, 0))
            self.assertEqual(cell("all", "new"), (2, 2, 1))
            self.assertEqual(figures["no_stage1_claims"], {"questions": 1, "records": 1})
            self.assertNotIn("compare", result)

    def test_skeleton_keeps_only_the_instruction_and_layout(self):
        plain = alce_prompt("Where did they land?", self.DOCS)
        other = alce_prompt("Which films?", [("Riddick (film)", "Riddick is a 2013 film."), ("B", "c")])
        self.assertEqual(dpo_sources.skeleton(self.CHAT.format(plain)), dpo_sources.skeleton(plain))
        self.assertEqual(dpo_sources.skeleton(plain).split("\n\n", 1)[1],
                         "Question: {question}\n\nDocument [1](Title: {title}): {text}\n\nAnswer:")
        self.assertNotEqual(dpo_sources.skeleton(plain), dpo_sources.skeleton(other))   # two documents
        self.assertNotEqual(dpo_sources.skeleton(plain), dpo_sources.skeleton("Answer briefly." + plain[len(INSTRUCTION):]))

    def test_compare_puts_unseen_records_against_the_trained_align_ones(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_data(root)
            examples = os.path.join(root, "out", "examples.txt")
            text, result = self.run_main(root, "--compare", "--examples", examples)
            self.assertIn("共 1 种", text)                       # Align's chat markup is not what the model sees
            align, unseen = result["compare"].values()
            self.assertEqual(align["all"]["records"], 1)          # the validation question's record left out
            self.assertEqual(align["all"]["docs_cited_per_answer"], 4)
            self.assertEqual(align["all"]["answers_citing_missing_docs"], 1)
            self.assertEqual(align["all"]["sentences_over_three_docs"], 1)
            self.assertEqual((unseen["all"]["records"], unseen["all"]["refusals"]), (2, 1))
            self.assertEqual(unseen["qampari"]["refusal_vs_gold_in_docs"], {"answers/in_docs": 1})
            self.assertEqual(unseen["asqa"]["refusal_vs_gold_in_docs"], {"refuses/unknown": 1})
            with open(examples, encoding="utf-8") as f:
                drawn = f.read()
            self.assertIn("Which films, never seen?", drawn)
            self.assertIn("标准答案（前 1 个）：Provincetown Harbor", drawn)
            self.assertIn("标准答案在文档里：是", drawn)

    def test_draw_takes_unseen_records_per_dataset_once(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_data(root)
            out = os.path.join(root, "out", "draw.jsonl")
            text, result = self.run_main(root, "--draw", "5", "--draw-out", out, "--any-split")
            self.assertTrue(result["any_split"])
            self.assertEqual(result["draw"]["records"], 2)
            with open(out, encoding="utf-8") as f:
                drawn = [json.loads(line) for line in f]
            self.assertEqual([(d["id"], d["dataset"], d["positive_refuses"], d["gold_in_docs"]) for d in drawn],
                             [("sft/train/3", "asqa", True, None), ("sft/train/4", "qampari", False, True)])
            with contextlib.redirect_stderr(io.StringIO()) as err:      # a draw once labelled is not redrawn
                self.assertEqual(dpo_sources.main(["--draw", "5", "--draw-out", out]), 1)
            self.assertIn("已经存在", err.getvalue())

    def test_align_records_lists_every_align_record_with_gold_in_docs(self):
        with tempfile.TemporaryDirectory() as root:
            self.write_data(root)
            out = os.path.join(root, "out", "align.jsonl")
            text, result = self.run_main(root, "--align-records", out)
            self.assertEqual(result["align_records"]["records"], 2)     # the validation question's record too
            self.assertNotIn("compare", result)
            with open(out, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
            self.assertEqual(sorted((d["id"], d["dataset"], d["positive_refuses"], d["gold_in_docs"]) for d in lines),
                             [("align/train/0", "asqa", False, None), ("align/train/1", "asqa", False, None)])
            self.assertIn("查不了 2", text)


@unittest.skipUnless(_has_pango(), "needs the system's cairo and pango")
class ArchitectureFigureTest(unittest.TestCase):
    def test_both_files_describe_the_same_figure_and_are_not_overwritten(self):
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(architecture.main(["--out-dir", root]), 0)
            stem = os.path.join(root, f"atomic_claims_架构图_{architecture.VERSION}")
            svg = ET.parse(stem + ".svg").getroot()
            cells = ET.parse(stem + ".drawio").getroot().findall(".//mxCell")
            ids = [c.get("id") for c in cells]
            self.assertEqual(len(ids), len(set(ids)))
            for edge in (c for c in cells if c.get("edge")):
                for end in ("source", "target"):
                    self.assertIn(edge.get(end) or "1", ids)
            texts = [t.text for t in svg.iter("{http://www.w3.org/2000/svg}text")]
            self.assertIn("Evidence support", texts)
            self.assertIn("ref", texts)                     # the subscript of y_ref is its own text in SVG ...
            self.assertTrue(any("<sub" in (c.get("value") or "") for c in cells))   # ... and <sub> in draw.io
            self.assertEqual(sum(t.text in ("1", "2", "3", "4") for t in svg.iter("{http://www.w3.org/2000/svg}text")), 4)
            before = os.path.getmtime(stem + ".svg")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(architecture.main(["--out-dir", root]), 1)
            self.assertIn("已经存在", err.getvalue())
            self.assertEqual(os.path.getmtime(stem + ".svg"), before)
            self.assertEqual(architecture.main(["--out-dir", root, "--force"]), 0)

    def test_no_text_overlaps_another_or_leaves_the_canvas(self):
        self.assertEqual(architecture.overlaps(architecture.build()), [])
        fig = architecture.Fig()
        fig.text(100, 100, "Alignment", 20)
        fig.text(110, 104, "Stability", 20)
        fig.text(5, 100, "edge", 20, anchor="end")
        self.assertEqual(architecture.overlaps(fig), [("Alignment", "Stability"), ("edge", "画布边缘")])


@unittest.skipUnless(_has_pango(), "needs the system's cairo and pango")
class ArchitectureV4FigureTest(unittest.TestCase):
    def test_each_option_writes_both_files_and_they_are_not_overwritten(self):
        import xml.etree.ElementTree as ET
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(architecture_v4.main(["--out-dir", root]), 0)
            for option in architecture_v4.OPTIONS:
                stem = os.path.join(root, f"atomic_claims_架构图_{architecture_v4.VERSION}{option}")
                svg = ET.parse(stem + ".svg").getroot()
                fig = architecture_v4.BUILDERS[option]()
                self.assertEqual((svg.get("width"), svg.get("height")), (str(fig.w), str(fig.h)))
                cells = ET.parse(stem + ".drawio").getroot().findall(".//mxCell")
                ids = [c.get("id") for c in cells]
                self.assertEqual(len(ids), len(set(ids)))
                for edge in (c for c in cells if c.get("edge")):
                    for end in ("source", "target"):
                        self.assertIn(edge.get(end) or "1", ids)
                texts = [t.text for t in svg.iter("{http://www.w3.org/2000/svg}text")]
                for word in ("hedge", "assert") if option != "C" else ("c1 ① → assert", "c2 ④ → hedge"):
                    self.assertIn(word, texts)
            before = os.path.getmtime(stem + ".svg")
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(architecture_v4.main(["--out-dir", root, "--only", "A"]), 1)
            self.assertIn("已经存在", err.getvalue())
            self.assertEqual(os.path.getmtime(stem + ".svg"), before)
            self.assertEqual(architecture_v4.main(["--out-dir", root, "--only", "A", "--force"]), 0)

    def test_no_text_overlaps_another_or_leaves_the_canvas(self):
        for option, build in architecture_v4.BUILDERS.items():
            with self.subTest(option=option):
                self.assertEqual(architecture.overlaps(build()), [])

    def test_the_main_figure_v5_writes_both_files_without_overlaps(self):
        import xml.etree.ElementTree as ET
        self.assertEqual(architecture.overlaps(architecture_v5.build()), [])
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(architecture_v5.main(["--out-dir", root]), 0)
            stem = os.path.join(root, "atomic_claims_架构图_v5")
            cells = ET.parse(stem + ".drawio").getroot().findall(".//mxCell")
            ids = [c.get("id") for c in cells]
            for edge in (c for c in cells if c.get("edge")):
                self.assertIn(edge.get("source") or "1", ids)
                self.assertIn(edge.get("target") or "1", ids)
            texts = [t.text for t in ET.parse(stem + ".svg").getroot().iter("{http://www.w3.org/2000/svg}text")]
            for word in ("Three-gate judgment", "Evidence support", "Alignment", "Stability", "hedge"):
                self.assertIn(word, texts)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(architecture_v5.main(["--out-dir", root]), 1)

    def test_v6_uses_the_words_of_the_text(self):
        zh, en = architecture_v6.TEXT["zh"], architecture_v6.TEXT["en"]
        self.assertEqual(set(zh), set(en))
        self.assertEqual(zh["labels"], {"1": "稳定", "4": "不稳定", "2": "不切题", "3": "矛盾", "NE": "证据不足"})   # as in method.tex
        self.assertEqual([a[0].split()[0] for a in zh["actions"][:4]], ["断言", "存疑", "改写：只留有据陈述", "舍弃"])
        self.assertIn("整题拒答", zh["actions"][-1][0])
        for words in (zh, en):                  # no gap statement among what verification writes, and the filter is TRUE's
            self.assertFalse(any("缺答" in a[0] or "gap" in a[0] or "No answer" in a[0] for a in words["actions"]))
            self.assertIn("TRUE", words["filter_sub"])
            self.assertEqual(words["generators"][-1][0], "net")      # ours last: the main system's generator

    def test_v6_draws_both_languages_in_its_own_font(self):
        """The layout is measured in Noto Sans CJK SC; without it the boxes are too small for the fallback's text."""
        import re
        import xml.etree.ElementTree as ET
        found = subprocess.run(["fc-match", architecture_v6.FONT], capture_output=True, text=True).stdout
        if "Noto Sans CJK" not in found:
            self.skipTest("Noto Sans CJK SC is not installed: the layout is measured in it")
        with architecture_v6.figure_fonts():
            for lang in ("zh", "en"):
                fig = architecture_v6.build(lang)
                self.assertEqual(architecture.overlaps(fig), [], lang)
                runs = [run[0] for item in fig.items if item["kind"] == "text" for run in item["runs"]]
                self.assertFalse([r for r in runs if re.search(r"\b[acd][1-5]\b", r)], lang)     # indices are subscripts
                main = [item for item in fig.items if item["kind"] == "path" and item["dash"] and item["stroke"] == architecture_v6.MODEL]
                self.assertEqual([len(item["pts"]) for item in main], [2])    # pi_DPO goes straight up into "ours"
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(architecture_v6.main(["--out-dir", root]), 0)
            for lang in ("zh", "en"):
                stem = os.path.join(root, f"architecture_v6_{lang}")
                svg = ET.parse(stem + ".svg").getroot()
                self.assertEqual(list(svg.iter("{http://www.w3.org/2000/svg}text")), [])    # the text is drawn as outlines
                cells = ET.parse(stem + ".drawio").getroot().findall(".//mxCell")
                ids = [c.get("id") for c in cells]
                self.assertEqual(len(ids), len(set(ids)))
                for edge in (c for c in cells if c.get("edge")):
                    for end in ("source", "target"):
                        self.assertIn(edge.get(end) or "1", ids)
                self.assertIn(architecture_v6.TEXT[lang]["full"], [c.get("value") for c in cells])
            before = os.path.getmtime(stem + ".svg")
            self.assertEqual(architecture_v6.main(["--out-dir", root, "--lang", "en"]), 1)
            self.assertEqual(os.path.getmtime(stem + ".svg"), before)

    def test_v7_says_what_each_step_uses(self):
        zh, en = architecture_v7.TEXT["zh"], architecture_v7.TEXT["en"]
        self.assertEqual(set(zh), set(en))
        self.assertEqual(zh["core"], "决策引擎")                              # the user's name for the left panel (11-25)
        self.assertEqual(zh["labels"], architecture_v6.TEXT["zh"]["labels"])
        self.assertIn("[0.3, 0.7]", "".join(zh["stable_sub"]))                # the stability gate states its criterion
        self.assertEqual(zh["marks"][:2], ("明确", "不明确"))                    # the grid's marks are the gate's words
        self.assertEqual(len(zh["answer"]), 3)                                  # gold and positive, DPO samples, the output
        self.assertEqual([form[0] for form in zh["forms"]], ["回答", "部分 + 缺答句", "拒答"])
        for words in (zh, en):
            self.assertFalse(any("缺答" in a[0] or "gap" in a[0] for a in words["actions"]))
            self.assertEqual(set(architecture_v7.TAGS), {"Qwen", "TRUE", "DeBERTa"})

    def test_v7_draws_both_languages_in_its_own_font(self):
        import re
        import xml.etree.ElementTree as ET
        found = subprocess.run(["fc-match", architecture_v7.FONT], capture_output=True, text=True).stdout
        if "Noto Sans CJK" not in found:
            self.skipTest("Noto Sans CJK SC is not installed: the layout is measured in it")
        with architecture_v7.figure_fonts():
            for lang in ("zh", "en"):
                fig = architecture_v7.build(lang)
                self.assertEqual(architecture.overlaps(fig), [], lang)
                labels = [item["label"][0] for item in fig.items if item.get("label")]
                for tag in architecture_v7.TAGS:
                    self.assertIn(tag, labels)
                runs = [run[0] for item in fig.items if item["kind"] == "text" for run in item["runs"]]
                self.assertFalse([r for r in runs if re.search(r"\b[acd][1-5]\b", r)], lang)
                main = [item for item in fig.items if item["kind"] == "path" and item["dash"] and item["stroke"] == architecture_v7.MODEL]
                self.assertEqual([len(item["pts"]) for item in main], [2])
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(architecture_v7.main(["--out-dir", root]), 0)
            for lang in ("zh", "en"):
                stem = os.path.join(root, f"architecture_v7_{lang}")
                self.assertEqual(list(ET.parse(stem + ".svg").getroot().iter("{http://www.w3.org/2000/svg}text")), [])
                cells = ET.parse(stem + ".drawio").getroot().findall(".//mxCell")
                ids = [c.get("id") for c in cells]
                for edge in (c for c in cells if c.get("edge")):
                    for end in ("source", "target"):
                        self.assertIn(edge.get(end) or "1", ids)
            self.assertEqual(architecture_v7.main(["--out-dir", root, "--lang", "zh"]), 1)
            figures = os.path.join(root, "figures")      # the paper's names; the Chinese one is the draft's name too
            self.assertEqual(architecture_v7.main(["--paper", "--out-dir", figures]), 0)
            self.assertEqual(sorted(os.listdir(figures)), ["architecture_v7.drawio", "architecture_v7.svg",
                                                           "architecture_v7_zh.drawio", "architecture_v7_zh.svg"])

    def test_the_svg_backdrop_is_cut_back_to_the_page(self):
        """cairo writes a whole-page white fill as a rectangle 10% beyond every edge; it is trimmed to the page."""
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "f.svg")
            with open(path, "w", encoding="utf-8") as f:
                f.write('<svg xmlns="http://www.w3.org/2000/svg" width="100" height="50" viewBox="0 0 100 50">'
                        '<rect x="-10" y="-5" width="120" height="60" fill="rgb(100%, 100%, 100%)" fill-opacity="1"/>'
                        '<rect x="-10" y="-5" width="20" height="10" fill="rgb(100%, 100%, 100%)" fill-opacity="1"/></svg>')
            self.assertEqual(svg_render.clip_backdrop(path), 2)            # both match; only the page-wide one changes
            with open(path, encoding="utf-8") as f:
                text = f.read()
        self.assertIn('<rect x="0" y="0" width="100" height="50" fill="rgb(100%, 100%, 100%)" fill-opacity="1"/>', text)
        self.assertIn('<rect x="-10" y="-5" width="20" height="10"', text)

    def test_a_pdf_of_the_figure_is_vector_with_its_fonts_embedded(self):
        svg = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "atomic_claims_架构图_v5.svg")
        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "figure.pdf")
            self.assertGreater(len(svg_render.render(svg, out)), 50)
            with open(out, "rb") as f:
                data = f.read()
        self.assertTrue(data.startswith(b"%PDF"))
        self.assertIn(b"FontFile", data)

    def test_option_c_shows_the_record_as_labelled(self):
        """The example's claims, marks and labels are those of align/train/13741 (outputs_label_full)."""
        labels = [(aspect, label, sorted(marks.items())) for _, marks, aspect, label in architecture_v4.EXAMPLE_CLAIMS]
        self.assertEqual(labels, [("a1", "1", [(3, "+")]), ("a1", "4", [(1, "?"), (4, "?")]),
                                  ("a2", "NE", []), ("a2", "NE", [])])
        self.assertTrue(architecture_v4.EXAMPLE_TARGET[2][0].startswith("No answer was found in the search results for:"))

class PaperCheckTest(unittest.TestCase):
    def fixture(self, root):
        paper = os.path.join(root, "paper")
        shutil.copytree(check_paper.ROOT, paper, ignore=shutil.ignore_patterns("__pycache__", "figures"))
        os.mkdir(os.path.join(paper, "figures"))
        # a placeholder for every figure the paper has, so that switching a figure needs no change here
        for name in os.listdir(os.path.join(check_paper.ROOT, "figures")):
            if name.endswith((".pdf", ".svg")):
                with open(os.path.join(paper, "figures", name), "wb") as f:
                    f.write(b"%PDF" if name.endswith(".pdf") else b"<svg/>")
        return paper

    def edit(self, paper, name, old, new):
        path = os.path.join(paper, name)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        self.assertIn(old, text)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.replace(old, new))

    def test_the_paper_passes_the_draft_check(self):
        errors, _, words = check_paper.check()
        self.assertEqual(errors, [])
        self.assertEqual(set(words), set(check_paper.BUDGET))

    def test_crlf_line_ends_do_not_count_as_a_changed_style_file(self):
        """git on Windows may check acl.sty out with CRLF line ends (the user's laptop, 11-13)."""
        with tempfile.TemporaryDirectory() as root:
            paper = self.fixture(root)
            for name in ("acl.sty", "acl_natbib.bst"):
                path = os.path.join(paper, name)
                with open(path, "rb") as f:
                    data = f.read()
                with open(path, "wb") as f:
                    f.write(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
            self.assertEqual([e for e in check_paper.check(paper)[0] if "样式" in e], [])
            with open(os.path.join(paper, "acl.sty"), "ab") as f:
                f.write(b"% changed\r\n")
            self.assertTrue(any("acl.sty" in e for e in check_paper.check(paper)[0]))

    def test_final_fails_on_open_markers_and_ignores_commented_ones(self):
        with tempfile.TemporaryDirectory() as root:
            paper = self.fixture(root)
            self.edit(paper, "sections/conclusion.tex", "\\section{Conclusion}", "\\section{Conclusion}\n% \\todo{not counted}")
            errors, still_open, _ = check_paper.check(paper, final=True)
            self.assertEqual(len([e for e in errors if "没填" in e]), 1)
            self.assertEqual(still_open["sections/conclusion.tex"], 1)

    def test_finds_what_would_not_compile_or_arr_would_reject(self):
        with tempfile.TemporaryDirectory() as root:
            paper = self.fixture(root)
            with open(os.path.join(paper, "acl.sty"), "a", encoding="utf-8") as f:
                f.write("% changed\n")
            self.edit(paper, "main.tex", "\\input{sections/limitations}", "")
            self.edit(paper, "main.tex", "\\usepackage[review]{acl}", "\\usepackage{acl}")
            self.edit(paper, "sections/conclusion.tex", "We trained",
                      "\\citep{nokey} \\ref{nolabel} \\label{sec:intro} \\begin{itemize} gitee 中文 We trained")
            os.remove(os.path.join(paper, "figures", "per_claim_vs_whole_question.svg"))
            messages = "\n".join(check_paper.check(paper)[0])
            for expected in ("acl.sty", "Limitations", "[review]", "nokey", "nolabel", "标签重复：sec:intro",
                             "\\begin{itemize} 没有结束", "非 ASCII", "gitee", "图不存在：figures/per_claim_vs_whole_question"):
                self.assertIn(expected, messages)

    def test_limitations_must_come_between_the_conclusion_and_the_references(self):
        with tempfile.TemporaryDirectory() as root:
            paper = self.fixture(root)
            self.edit(paper, "main.tex", "\\input{sections/limitations}", "")
            self.edit(paper, "main.tex", "\\input{sections/appendix}", "\\input{sections/appendix}\n\\input{sections/limitations}")
            self.assertIn("顺序不对", "\n".join(check_paper.check(paper)[0]))

    def test_the_chinese_draft_passes_and_may_hold_chinese(self):
        errors, still_open, words = check_paper.check(main=check_paper.MAIN_ZH)
        self.assertEqual(errors, [])
        # which files still hold markers changes as the draft is written: check the counts, not the files
        for name, count in still_open.items():
            with open(os.path.join(check_paper.ROOT, name), encoding="utf-8") as f:
                body = check_paper.strip_comments(f.read())
            self.assertEqual(count, len(check_paper.OPEN_MARK.findall(body)), name)
        self.assertEqual(words, {})

    def test_chinese_draft_finds_a_command_glued_to_chinese_and_a_lost_limitations(self):
        with tempfile.TemporaryDirectory() as root:
            paper = self.fixture(root)
            with open(os.path.join(paper, "sections_zh", "conclusion.tex"), "a", encoding="utf-8") as f:
                f.write("\n\\ours模型 \\ours{}模型 % \\sysBase模型\n")
            self.edit(paper, "main_zh.tex", "\\input{sections_zh/limitations}", "")
            messages = check_paper.check(paper, main=check_paper.MAIN_ZH)[0]
            self.assertEqual(len([e for e in messages if "读成一个命令" in e]), 1)
            self.assertIn("缺", "\n".join(messages))
            self.assertIn("局限", "\n".join(messages))

    def test_differences_list_what_only_one_version_has(self):
        # The fixture is the paper as it stands, and one version is often edited before the other, so the two may
        # already differ: what is checked is that each edit below shows up on its side, on top of that.
        with tempfile.TemporaryDirectory() as root:
            paper = self.fixture(root)
            before = check_paper.differences(paper)
            with open(os.path.join(paper, "sections_zh", "conclusion.tex"), "a", encoding="utf-8") as f:
                f.write("\n\\label{sec:new} \\citep{yao2010threeway,newkey} 第E99条\n")
            self.edit(paper, "sections_zh/problem.tex", "\\label{sec:problem}", "")
            found = check_paper.differences(paper)

        def grown(what, english=(), chinese=()):
            only_en, only_zh = before[what]
            return sorted(set(only_en) | set(english)), sorted(set(only_zh) | set(chinese))
        self.assertEqual(found["标签"], grown("标签", english=["sec:problem"], chinese=["sec:new"]))
        self.assertEqual(found["引用"], grown("引用", chinese=["newkey"]))
        self.assertEqual(found["证据编号"], grown("证据编号", chinese=["E99"]))


class WholeQuestionTest(unittest.TestCase):
    SPLIT = staticmethod(lambda text: [s + ("" if s.endswith(".") else ".") for s in text.split(". ") if s])

    @staticmethod
    def figure(answered, ac, support):
        return {**posthoc.refused_figures(), "answered": answered, "ac": ac, "support": support, "support_all": support,
                "support_minicheck": support, "support_all_minicheck": support}

    def test_each_signal_refuses_as_written(self):
        start = {"qampari": {"a": self.figure(1, 1.0, 1.0), "b": self.figure(1, 1.0, 0.0), "c": self.figure(1, 0.5, 0.5),
                             "d": self.figure(0, 0.0, None)}}
        partial, scope = {"qampari": ["a", "b", "c", "d"]}, ("qampari",)
        ptrue = whole_question.ptrue_scores({"a": 0.9, "b": 0.1, "c": 0.5, "d": None})
        self.assertEqual(ptrue["d"], None)
        self.assertAlmostEqual(ptrue["b"], 0.9)
        # nothing refused: risk 50, coverage 62.5; b refused: risk 25, coverage 37.5; b and c: risk 0, coverage 25
        chosen = whole_question.choose("ptrue", start, partial, scope, {"self": ptrue}, 30.0, "risk")
        self.assertEqual((chosen["rater"], chosen["threshold"], chosen["reached"]), ("self", 0.5, True))
        made = whole_question.kept(start, partial, scope, ptrue, chosen["threshold"])
        self.assertEqual([made["qampari"][q]["answered"] for q in "abcd"], [1, 0, 1, 0])
        sufficiency = whole_question.sufficiency_scores({"a": 1, "b": 0, "c": None}, ["a", "b", "c", "d"])
        self.assertEqual(sufficiency, {"a": 0.0, "b": 1.0, "c": 1.0, "d": 1.0})   # an unparsed reply counts as insufficient
        chosen = whole_question.choose("sufficiency", start, partial, scope, {"rater": sufficiency}, 30.0, "risk")
        self.assertEqual((chosen["threshold"], chosen["reached"], chosen["raters"]["rater"]["coverage"]), (0.5, True, 25.0))
        oracle = whole_question.oracle_scores(start, "true")
        self.assertEqual((oracle["a"], oracle["b"], oracle["c"], oracle["d"]), (0.0, 1.0, 0.5, None))
        chosen = whole_question.choose("oracle", start, partial, scope, {"oracle": oracle}, 30.0, "risk")
        self.assertEqual((chosen["threshold"], chosen["raters"]["oracle"]["coverage"]), (0.5, 37.5))
        points = whole_question.sweep(start, partial, scope, ptrue)
        self.assertEqual(points[-1][0], None)                                 # the last point refuses nothing
        self.assertEqual(points[-1][1:4], [75.0, 62.5, 50.0])

    def test_the_four_columns(self):
        rows = {"qampari": {"a": self.figure(1, 1.0, 1.0), "b": self.figure(1, 0.5, 1.0), "c": self.figure(0, 0.0, None)}}
        four = whole_question.four_columns(rows, ("qampari",))
        self.assertAlmostEqual(four["answered"], 200 / 3)
        self.assertAlmostEqual(four["ac_answered"], 75.0)
        self.assertAlmostEqual(four["coverage"], 50.0)
        self.assertAlmostEqual(four["f1_ac"], 60.0)

    def test_the_trainings_are_comparison_twos(self):
        self.assertEqual(whole_question.trainings(load_config()),
                         [("dpo-evidence", "dpo-evidence+gated"), ("dpo-evidence-seed43", "dpo-evidence-seed43+gated")])

    class Asked:                                # TRUE as scoring kept it: "Paris" is what the documents say
        def __init__(self):
            self.kept, self.missing = {}, 0

        def __call__(self, passage, claim):
            self.kept[trust_score.true_key(passage, claim)] = int("Paris" in claim)
            return int("Paris" in claim)

        def get(self, passage, claim):
            return self(passage, claim)

    def fixture(self, root, size, rows, lyon):
        """(trust, eval labels, sc dir, write) of 40 questions per set whose answers `rows` writes; TRUE and MiniCheck
        agree, "Paris" is supported; the Lyon questions are those SC's signals doubt."""
        split = self.SPLIT
        trust, labels, sc_dir = (os.path.join(root, name) for name in ("trust", "eval", "sc"))
        os.makedirs(labels)
        with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
            for dataset in main_table.DATASETS:
                for n in range(size):
                    f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": [1, 0]},
                                        "claims": [{"label": "1"}, {"label": "3"}]}) + "\n")
        docs = [{"title": "Lake", "text": "Paris is here.", "answers_found": [1, 0]}]
        asked, refusal = self.Asked(), posthoc.refusal_reader(load_config())
        for name, answer in rows.items():
            folder = os.path.join(trust, name, "t0.5-s42")
            os.makedirs(folder)
            for dataset in main_table.DATASETS:
                items = [{"eval_id": f"trust_score/{dataset}/{n}", "question": "Which one?", "answers": [["Paris"], ["Lyon"]],
                          "docs": docs, "prompt": "P", "output": answer(n) + "."} for n in range(size)]
                for item in items:
                    main_table.question_parts(item, dataset, asked, split, refusal)
                    posthoc.sentence_support(item, posthoc._sentences(item, dataset, split, "No answer was found in the search results for: "), asked, "(uncertain)")
                for suffix, content in ((".json", {"data": items, "config": {}}), (".result.json", {})):
                    with open(os.path.join(folder, dataset + suffix), "w", encoding="utf-8") as f:
                        json.dump(content, f)
        for cache in ("true_cache/t5", "minicheck_cache/Bespoke-MiniCheck-7B"):     # MiniCheck agrees with TRUE here
            os.makedirs(os.path.join(trust, cache))
            with open(os.path.join(trust, cache, "a.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps({"k": k, "v": v}) + "\n" for k, v in asked.kept.items())

        def write(kind, entries):
            for dataset in main_table.DATASETS:
                path = os.path.join(sc_dir, kind, f"{dataset}.json")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "w", encoding="utf-8") as f:
                    json.dump({"data": [{"eval_id": f"trust_score/{dataset}/{n}", **entries(n)} for n in range(size)], "config": {}}, f)
        write("sufficiency", lambda n: {"label": 0 if lyon(n) else 1})
        write("ptrue/dpo-evidence/self", lambda n: {"p": [0.2 if lyon(n) else 0.8], "mass": [0.9]})
        write("ptrue/dpo-evidence/base", lambda n: {"p": [0.5], "mass": [0.9]})
        return trust, labels, sc_dir, write

    def test_report_judges_each_method_by_its_line(self):
        size, split = 40, self.SPLIT
        lyon = lambda n: n % 3 == 0             # the answers the documents do not support

        with tempfile.TemporaryDirectory() as root:
            out = os.path.join(root, "out")
            rows = {"dpo-evidence": lambda n: "Lyon is there [1]" if lyon(n) else "Paris is here [1]",
                    "dpo-evidence+gated": lambda n: "Paris is here [1]"}
            trust, labels, sc_dir, write = self.fixture(root, size, rows, lyon)
            argv = ["report", "--trust", trust, "--eval-labels", labels, "--sc-dir", sc_dir, "--out-dir", out, "--resamples", "50",
                    "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}",
                    "--set", "posthoc.compare.ours=[dpo-evidence+gated]",
                    "--set", 'posthoc.compare.sc={dpo-evidence+sc-true: {start: dpo-evidence, judge: "true", align: dpo-evidence+gated}}']
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = whole_question.main(argv, split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            self.assertEqual(found["questions"], {d: size for d in main_table.DATASETS})
            scope = found["scopes"]["长答案三集"]
            # our risk is 0: P(True) (self), the sufficiency label and the oracle each refuse exactly the 14 Lyon
            # answers of 40, while ours answers Paris everywhere: 35 points more coverage at the same risk
            for method in whole_question.METHODS:
                row = scope["rows"][f"dpo-evidence+{method}-true"]
                self.assertEqual((row["reached"], row["measures"]["risk"]), (True, 0.0), method)
                self.assertAlmostEqual(row["difference"]["coverage"]["point"], 35.0, msg=method)
                self.assertEqual(row["four"]["answered"], 65.0, method)
            self.assertEqual(scope["rows"]["dpo-evidence+ptrue-true"]["rater"], "self")
            self.assertEqual(scope["verdicts"]["ptrue"]["judges"]["true"][0], True)
            self.assertEqual(scope["verdicts"]["ptrue"]["write"], "写结论")
            self.assertEqual(scope["verdicts"]["sufficiency"]["judges"]["minicheck"], [True, "风险没有可靠差别"])   # goal one's line
            self.assertEqual(scope["verdicts"]["oracle"]["write"], "参照，不判（照 ② 的线：写结论）")
            self.assertIn("只用 P(True)", printed.getvalue())
            write("sufficiency", lambda n: {"label": None if n < 2 else 1})   # 2 of 40 without a label: more than 1%
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(whole_question.main(argv, split=split), 1)
            self.assertIn("读不出标签", err.getvalue())

    def test_the_sentence_filter_takes_the_place_of_ours(self):
        size, split = 40, self.SPLIT
        lyon = lambda n: n % 3 == 0             # noqa: E731  these answers add an unsupported Lyon sentence
        with tempfile.TemporaryDirectory() as root:
            out, scores_dir = os.path.join(root, "out"), os.path.join(root, "scores")
            rows = {"dpo-evidence": lambda n: "Paris is here [1]. Lyon is there [1]" if lyon(n) else "Paris is here [1]",
                    "dpo-evidence+gated": lambda n: "Paris is here [1]"}
            trust, labels, sc_dir, _ = self.fixture(root, size, rows, lyon)
            for dataset in main_table.DATASETS:     # TRUE: a Paris sentence 0.9, a Lyon one 0.1 (a QAMPARI answer is one item)
                listed = dataset == "qampari"
                verifier_sweep.write_scores(verifier_sweep.score_path(scores_dir, "true", "dpo-evidence", dataset),
                                            [(f"trust_score/{dataset}/{n}", 2 if lyon(n) and not listed else 1, 1) for n in range(size)],
                                            [x for n in range(size) for x in ((0.9, 0.1) if lyon(n) and not listed else (0.9,))])
            argv = ["report", "--ours", "true@0.50", "--trust", trust, "--eval-labels", labels, "--sc-dir", sc_dir,
                    "--scores-dir", scores_dir, "--out-dir", out, "--resamples", "50",
                    "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}",
                    "--set", "posthoc.compare.ours=[dpo-evidence+gated]",
                    "--set", 'posthoc.compare.sc={dpo-evidence+sc-true: {start: dpo-evidence, judge: "true", align: dpo-evidence+gated}}']
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = whole_question.main(argv, split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            self.assertEqual((found["judges"], found["ours"]), (["minicheck"], "true@0.50"))
            scope = found["scopes"]["长答案三集"]
            four = scope["rows"]["dpo-evidence+true@0.50"]["four"]
            self.assertEqual((four["answered"], four["coverage"]), (100.0, 100.0))    # the Lyon sentences go, the answers stay
            # at the filter's MiniCheck risk (0) every whole-question method refuses the 14 answers with a Lyon sentence
            for method in whole_question.FILTER_METHODS:
                row = scope["rows"][f"dpo-evidence+{method}-minicheck@filter"]
                self.assertEqual((row["reached"], row["four"]["answered"]), (True, 65.0), method)
                self.assertAlmostEqual(row["difference"]["coverage"]["point"], 35.0, msg=method)
                self.assertIn(f"dpo-evidence+{method}-minicheck@gate", scope["rows"])
            self.assertEqual(scope["rows"]["dpo-evidence+sc-minicheck@filter"]["rater"], "self")
            self.assertEqual([scope["verdicts"]["filter"][m]["passed"] for m in ("sc", "ptrue", "sufficiency")], [True, True, True])
            self.assertEqual(scope["verdicts"]["gate"]["sc"]["write"], "过")
            self.assertTrue(scope["verdicts"]["filter"]["oracle"]["write"].startswith("参照，不判"))
            self.assertEqual(found["conclusion"]["holds"], True)
            self.assertIn("逐句的决定本身胜过整题做法", printed.getvalue())
            self.assertIn("（自判）", printed.getvalue())
            # no TRUE scores of the filter: the report stops
            shutil.rmtree(scores_dir)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(whole_question.main(argv, split=split), 1)
            self.assertIn("的分数", err.getvalue())

    def test_how_b_is_written(self):
        def scope(gate, mine):
            return {"verdicts": {"gate": {m: {"passed": p} for m, p in gate.items()}, "filter": {m: {"passed": p} for m, p in mine.items()}}}
        scopes = {"长答案三集": scope({"sc": True, "sufficiency": False, "oracle": True}, {"sc": True, "sufficiency": False, "oracle": False}),
                  "QAMPARI": scope({"sc": True, "sufficiency": True, "oracle": True}, {"sc": True, "sufficiency": False, "oracle": True})}
        found = whole_question.conclusion(scopes)
        self.assertEqual((found["holds"], found["missed"]), (False, ["QAMPARI 只用够不够"]))    # the oracle is no line to pass
        self.assertIn("C2 只立在闸门上", found["write"])
        scopes["QAMPARI"]["verdicts"]["filter"]["sufficiency"]["passed"] = True
        self.assertTrue(whole_question.conclusion(scopes)["holds"])
        span = lambda low, high: {"point": (low + high) / 2, "span": [low, high]}   # noqa: E731
        trainings = [{"coverage": span(1.0, 5.0), "risk_minicheck": span(-1.0, 2.0)}, {"coverage": span(0.5, 3.0), "risk_minicheck": span(0.5, 2.0)}]
        self.assertEqual(whole_question.minicheck_verdict("②", trainings)[:2], (True, "回答完整度可靠地更高"))
        self.assertEqual(whole_question.minicheck_verdict("①", trainings)[0], False)       # goal one: MiniCheck's risk reliably higher once
        self.assertEqual(whole_question.minicheck_verdict("②", trainings, reference=True)[2], "参照，不判（照 ② 的线：过）")
        self.assertEqual(whole_question.parse_ours("true@0.50"), ("true", 0.5))
        self.assertIsNone(whole_question.parse_ours(None))
        with self.assertRaises(ValueError):
            whole_question.parse_ours("minicheck@0.5")


class VerifiersTest(unittest.TestCase):
    def test_hhem_is_asked_with_the_cards_prompt(self):
        settings = load_config()["verifiers"]["hhem"]
        texts = verifiers.hhem_inputs(verifiers.HHEM_EXAMPLE[:1], settings["prompt"])
        self.assertEqual(texts, ["<pad> Determine if the hypothesis is true given the premise?\n\nPremise: The capital of France is Berlin."
                                 "\n\nHypothesis: The capital of France is Paris."])
        self.assertEqual(len(verifiers.HHEM_EXAMPLE), len(verifiers.HHEM_EXPECTED))
        self.assertEqual(len(settings["weights_sha256"]), 64)
        self.assertEqual((len(settings["revision"]), len(settings["foundation_revision"])), (40, 40))

    def test_hhem_weights_map_onto_the_model_built_here(self):
        expected = ["transformer.shared.weight", "transformer.encoder.embed_tokens.weight", "classifier.weight", "classifier.bias"]
        state = {"t5.transformer.shared.weight": 1, "t5.classifier.weight": 2, "t5.classifier.bias": 3}
        mine, missing, stray = verifiers.own_state(state, expected)
        self.assertEqual((sorted(mine), missing, stray), (["classifier.bias", "classifier.weight", "transformer.shared.weight"], [], []))
        mine, missing, stray = verifiers.own_state({"t5.transformer.shared.weight": 1, "head.weight": 2, "t5.extra": 3}, expected)
        self.assertEqual((missing, stray), (["classifier.bias", "classifier.weight"], ["head.weight", "extra"]))

    def test_the_check_holds_scores_to_the_card(self):
        self.assertEqual(verifiers.compare(list(verifiers.HHEM_EXPECTED)), (True, 0.0))
        passed, worst = verifiers.compare([x + 0.002 for x in verifiers.HHEM_EXPECTED])
        self.assertFalse(passed)
        self.assertAlmostEqual(worst, 0.002)
        self.assertFalse(verifiers.compare(list(verifiers.HHEM_EXPECTED[:6]))[0])


class StabilityRulesTest(unittest.TestCase):
    @staticmethod
    def fact(docs, contradicting=()):
        supporting = [d["doc"] for d in docs if d["support"]]
        clear = any(d["clear"] for d in docs if d["support"])
        return {"status": "supported" if supporting else "insufficient", "unstable": bool(supporting) and not clear,
                "supporting_docs": supporting, "contradicting_docs": list(contradicting), "docs": docs}

    @staticmethod
    def doc(n, support, clear, true, deberta):
        return {"doc": n, "support": support, "clear": clear,
                "scores": {"t5_true": {"entail": true, "contradiction": None}, "deberta": {"entail": deberta, "contradiction": 0.0}}}

    def test_the_rules_read_what_the_record_stores(self):
        one_unclear = self.fact([self.doc(1, True, False, 0.95, 0.6), self.doc(2, False, False, 0.1, 0.1)])
        two_unclear = self.fact([self.doc(1, True, False, 0.95, 0.6), self.doc(2, True, False, 0.65, 0.9)])
        clear = self.fact([self.doc(1, True, True, 0.9, 0.95)], contradicting=[3])
        self.assertAlmostEqual(stability_rules.support_score(two_unclear), 0.65)   # max over documents of the smaller score
        self.assertTrue(stability_rules.unclear(one_unclear) and not stability_rules.unclear(clear))
        self.assertEqual([stability_rules.marked(f, "R0") for f in (one_unclear, two_unclear, clear)], [True, True, False])
        self.assertEqual([stability_rules.marked(f, "R1") for f in (one_unclear, two_unclear, clear)], [True, False, False])
        self.assertEqual([stability_rules.marked(f, "R1+C") for f in (one_unclear, two_unclear, clear)], [True, False, True])
        self.assertEqual([stability_rules.marked(f, "R2", 0.62) for f in (one_unclear, two_unclear, clear)], [True, False, False])
        self.assertTrue(stability_rules.marked(clear, "R2+C", 0.5))
        self.assertFalse(stability_rules.marked(self.fact([self.doc(1, False, False, 0.1, 0.1)]), "R2+C", 0.9))

    def test_choosing_keeps_the_unmarked_as_reliable_and_marks_least(self):
        # four claims, weight 1: a and b unclear (R0 marks both), b is the one the annotator rejects
        facts = {"a": self.fact([self.doc(1, True, False, 0.95, 0.66), self.doc(2, True, False, 0.9, 0.9)]),
                 "b": self.fact([self.doc(1, True, False, 0.95, 0.4)]),
                 "c": self.fact([self.doc(1, True, True, 0.99, 0.99)]),
                 "d": self.fact([self.doc(1, True, True, 0.98, 0.97)])}
        rows = [({"row": r}, r == "b") for r in "abcd"]
        weight = {r: 1.0 for r in "abcd"}
        chosen, threshold, found = stability_rules.choose(rows, weight, facts)
        self.assertEqual((found["R0"]["marked"], found["R0"]["unmarked_not_supported"]), (0.5, 0.0))
        self.assertEqual((found["R1"]["marked"], found["R1"]["keeps"]), (0.25, True))    # a has two supporting documents
        self.assertEqual(chosen, "R1")                                                   # R2 ties at 0.25: R1 comes first
        self.assertEqual(found["R2"]["marked"], 0.25)
        self.assertAlmostEqual(stability_rules.auroc(rows, weight, {r: stability_rules.support_score(f) for r, f in facts.items()}), 1.0)

    def test_the_kept_sentences_are_posthocs(self):
        fact = self.fact([self.doc(1, True, False, 0.95, 0.6)])
        sure = self.fact([self.doc(1, True, True, 0.99, 0.99)])
        record = {"behaviour": "answer", "form": "prose",
                  "sentences": [{"idx": 0, "text": "A is B.", "citations": [1]}, {"idx": 1, "text": "C is D and E.", "citations": [2]}],
                  "claims": [{"text": "A is B.", "label": "1", "sources": [0], "fact": sure},
                             {"text": "C is D.", "label": "4", "sources": [1], "fact": fact},
                             {"text": "C is E.", "label": "insufficient", "sources": [1], "fact": {"status": "insufficient", "unstable": False}}]}
        kept = stability_rules.kept_with_claims(record)
        self.assertEqual([item for item, _ in kept], posthoc.verify(record)[0])
        self.assertEqual([[c["text"] for c in claims] for _, claims in kept], [["A is B."], ["C is D."]])


class StabilityProbeTest(unittest.TestCase):
    def test_each_candidate_reads_the_probe_as_written(self):
        T, F = True, False
        probe = {"judge": {"3": [T, T, T, T, T], "4": [T, F, T, T, T]}, "kept": ["a", "b", "c"],
                 "clear": {"3": [T, T, F], "4": [T, T, T]}}
        self.assertEqual([stability_rules.stable(probe, r, 3) for r in stability_rules.PROBE_CANDIDATES], [T, T, T, T, T])
        shaky = {"judge": {"3": [T, F, T, T, T]}, "kept": ["a", "b", "c", "d", "e"], "clear": {"3": [T, T, T, T, F]}}
        self.assertEqual([stability_rules.stable(shaky, r, 3) for r in stability_rules.PROBE_CANDIDATES], [F, T, F, T, F])
        few = {"judge": {"3": [T] * 5}, "kept": ["a", "b"], "clear": {"3": [T, T]}}
        self.assertEqual((stability_rules.stable(few, "D100", 3), stability_rules.stable(few, "C5+D100", 3)), (F, F))

    def test_a_probe_only_takes_marks_away(self):
        marked = {"status": "supported", "unstable": True}
        clear = {"status": "supported", "unstable": False}
        sure = {"judge": {"1": [True] * 5}, "kept": [], "clear": {}}
        self.assertFalse(stability_rules.probe_marked(marked, sure, "C5", 3))
        self.assertTrue(stability_rules.probe_marked(marked, sure, "D100", 3))
        self.assertFalse(stability_rules.probe_marked(clear, None, "C5", 3))          # nothing to take away
        self.assertIsNone(stability_rules.probe_marked(marked, None, "C5", 3))        # a marked claim needs its probe
        rows = [({"row": r}, r == "b") for r in "abc"]
        marks = {"R0": {"a": True, "b": True, "c": False}, "C5": {"a": False, "b": True, "c": False},
                 "C4": {"a": False, "b": False, "c": False}}
        chosen, found = stability_rules.choose_fixed(rows, {r: 1.0 for r in "abc"}, marks, ("C5", "C4"))
        self.assertEqual((chosen, found["C4"]["keeps"]), ("C5", False))            # C4 unmarks b, which the annotator rejects
        self.assertEqual(stability_probe.key_of({"set": "system_check", "kind": "output", "row": "dpo-evidence", "record": "x/1", "cid": "o2"}),
                         "system_check|output|dpo-evidence|x/1|o2")

    def test_the_probe_asks_the_judge_and_the_rewrites(self):
        class LLM:
            def __init__(self):
                self.asked = []

            async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None, seed=None):
                self.asked.append((name, temperature, seed))
                if name == "entail_judge":
                    return {"entailed": seed != 3}
                return {"paraphrases": ["Paris is the capital.", "The capital is Paris.", "Lyon is the capital.", " "]}

        class NLI:
            async def entail(self, premise, hypothesis):
                return [("Lyon" in premise) == ("Lyon" in hypothesis)] * 2

            async def score(self, premise, hypothesis):
                s = 0.9 if hypothesis.startswith("Paris") else 0.6
                return {"t5": {"entail": True, "score": s}, "deberta": {"entail": True, "score": 0.95}}

        llm, settings = LLM(), load_config()["stability_probe"]
        docs = {2: Doc(2, "France", "Paris is the capital of France.")}
        found = asyncio.run(stability_probe.probe_claim("Paris is the capital of France.", docs, [2], llm, NLI(), settings, [0.3, 0.7]))
        self.assertEqual(found["judge"], {"2": [True, True, False, True, True]})      # seeds 1..5, the third says no
        self.assertEqual([s for n, _, s in llm.asked if n == "entail_judge"], [1, 2, 3, 4, 5])
        self.assertTrue(all(temp == 0.7 for _, temp, _ in llm.asked))
        self.assertEqual(found["kept"], ["Paris is the capital.", "The capital is Paris."])   # the rewrite naming Lyon is dropped
        self.assertEqual(found["clear"], {"2": [True, False]})                      # 0.6 is in the grey zone
        self.assertFalse(stability_probe.clear({}, [0.3, 0.7]))


class OlderPythonTest(unittest.TestCase):
    """The cluster's environments run Python 3.10 / 3.11, which reject an f-string that reuses its own quote
    inside a replacement field (allowed only from 3.12, the development machine's version)."""

    @unittest.skipUnless(hasattr(tokenize, "FSTRING_START"), "needs Python 3.12's tokenizer")
    def test_no_f_string_reuses_its_quote(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bad = []
        for top in ("atomic", "scripts", "tests", "docs", "paper", "training"):
            for folder, _, files in os.walk(os.path.join(root, top)):
                for name in files:
                    if not name.endswith(".py"):
                        continue
                    path = os.path.join(folder, name)
                    with open(path, encoding="utf-8") as f:
                        source = f.read()
                    quotes = []
                    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
                        if tok.type in (tokenize.FSTRING_START, tokenize.STRING) and quotes:
                            body = tok.string.lstrip("rRbBuUfF")
                            if any(body[0] == q for q in quotes) or (tok.type == tokenize.STRING and "\\" in tok.string):
                                bad.append(f"{os.path.relpath(path, root)}:{tok.start[0]}")
                        if tok.type == tokenize.FSTRING_START:
                            quotes.append(tok.string.lstrip("rRbBuUfF")[0])
                        elif tok.type == tokenize.FSTRING_END:
                            quotes.pop()
        self.assertEqual(bad, [])


class AlignScoreTest(unittest.TestCase):
    def test_chunks_and_the_aggregate_follow_its_inference(self):
        self.assertEqual(verifiers.chunk_sentences(["A.", "B.", "C."], 10), ["A. B. C."])         # under 350 words: one chunk
        self.assertEqual(verifiers.chunk_sentences([], 0), [""])
        self.assertEqual(verifiers.chunk_sentences(["A.", "B.", "C."], 400), ["A.", "B.", "C."])  # two asked: 3 // 2 = 1 sentence each
        self.assertEqual(verifiers.chunk_sentences(["A."] * 6, 800), ["A. A.", "A. A.", "A. A."])  # three asked: two sentences each
        # two chunks x two claim sentences, chunk-major: per sentence the best chunk, then the mean
        self.assertAlmostEqual(verifiers.aggregate([0.2, 0.9, 0.6, 0.1], 2, 2), (0.6 + 0.9) / 2)

    def test_the_checkpoint_is_read_without_unpickling_and_mapped(self):
        import pickle
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.ckpt")
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("archive/data.pkl", pickle.dumps({"state": collections.OrderedDict(a=1)}, protocol=4))
            self.assertEqual(verifiers.pickle_globals(path), ["collections.OrderedDict"])
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("archive/data.pkl", pickle.dumps(collections.OrderedDict(a=1), protocol=2))
            self.assertEqual(verifiers.pickle_globals(path), ["collections.OrderedDict"])
            plain = os.path.join(d, "y.ckpt")
            with open(plain, "wb") as f:
                f.write(pickle.dumps({"a": 1}))
            self.assertIsNone(verifiers.pickle_globals(plain))                         # not a zip: weights_only cannot read it
        expected = ["base_model.embeddings.word_embeddings.weight", "tri_layer.weight", "tri_layer.bias", "bin_layer.weight"]
        state = {"base_model.embeddings.word_embeddings.weight": 1, "tri_layer.weight": 2, "tri_layer.bias": 3, "bin_layer.weight": 4,
                 "mlm_head.dense.weight": 5, "base_model.embeddings.position_ids": 6}
        mine, missing, stray = verifiers.align_state(state, expected)
        self.assertEqual((sorted(mine), missing, stray), (sorted(expected), [], []))
        _, missing, stray = verifiers.align_state({"tri_layer.weight": 2, "head.x": 1}, expected)
        self.assertEqual((len(missing), stray), (3, ["head.x"]))
        settings = load_config()["verifiers"]["alignscore"]
        self.assertEqual((len(settings["checkpoint_sha256"]), len(settings["revision"]), len(settings["foundation_revision"])), (64, 40, 40))


class VerifierSweepTest(unittest.TestCase):
    SPLIT = staticmethod(lambda text: [s + ("" if s.endswith(".") else ".") for s in text.split(". ") if s])

    def test_what_a_verifier_leaves(self):
        hedge = "(uncertain)"
        item = {"question": "Which ones?"}
        plain = {"output": "A is B [1]. C is D [2]."}
        sentences = ["A is B [1].", "C is D (uncertain) [2]."]
        self.assertEqual(verifier_sweep.keeps([[0.2, 0.7], [0.1, 0.3]], 0.5), [True, False])
        self.assertEqual(verifier_sweep.kept_text(item, plain, "eli5", sentences, [False, True], hedge), "C is D [2].")
        self.assertEqual(verifier_sweep.kept_text(item, plain, "eli5", sentences, [True, True], hedge), plain["output"])
        self.assertIsNone(verifier_sweep.kept_text(item, plain, "eli5", sentences, [False, False], hedge))
        listed = ["Which ones? Lyon [1]", "Which ones? Paris (uncertain) [2]"]
        self.assertEqual(verifier_sweep.kept_text(item, {"output": "x"}, "qampari", listed, [False, True], hedge), "Paris [2].")

    def test_the_threshold_and_the_line(self):
        points = {0.0: {"coverage": 50.0}, 0.3: {"coverage": 45.0}, 0.5: {"coverage": 40.0}, 0.6: {"coverage": 40.0}, 0.9: {"coverage": 20.0}}
        self.assertEqual(verifier_sweep.match(points, 40.0), 0.6)                    # the lowest at least the gate's; ties: the higher
        self.assertEqual(verifier_sweep.match(points, 44.0), 0.3)
        self.assertIsNone(verifier_sweep.match(points, 60.0))
        span = lambda low, high: {"risk_minicheck": {"point": (low + high) / 2, "span": [low, high]}}   # noqa: E731
        self.assertEqual(verifier_sweep.line([span(0.5, 3.0), span(0.1, 2.0)])[0], True)
        self.assertEqual(verifier_sweep.line([span(0.5, 3.0), span(-0.1, 2.0)])[0], False)
        self.assertEqual(verifier_sweep.trainings(load_config())[0], ("dpo-evidence", "dpo-evidence+delete", "dpo-evidence+gated"))
        # the configured names are strings (an unquoted true in YAML is a boolean: 11-10, the first run stopped on it)
        self.assertEqual(verifier_sweep.verifier_names(load_config()["verifier_sweep"]["verifiers"]), ["deberta", "true", "hhem", "alignscore"])
        with self.assertRaises(ValueError):
            verifier_sweep.verifier_names(["deberta", True])

    def test_report_matches_the_gates_completeness(self):
        size, split = 40, self.SPLIT
        lyon = lambda n: n % 3 == 0             # noqa: E731  the answers the documents do not support

        class Asked:
            def __init__(self):
                self.kept, self.missing = {}, 0

            def __call__(self, passage, claim):
                self.kept[trust_score.true_key(passage, claim)] = int("Paris" in claim)
                return int("Paris" in claim)

            def get(self, passage, claim):
                return self(passage, claim)

        with tempfile.TemporaryDirectory() as root:
            trust, labels, out = (os.path.join(root, name) for name in ("trust", "eval", "out"))
            os.makedirs(labels)
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    for n in range(size):
                        f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": [1, 0]},
                                            "claims": [{"label": "1"}, {"label": "3"}]}) + "\n")
            docs = [{"title": "Lake", "text": "Paris is here.", "answers_found": [1, 0]}]
            asked, cfg = Asked(), load_config()
            refusal, refuse_text = posthoc.refusal_reader(cfg), cfg["targets"]["refusal"]
            rows = {"dpo-evidence": lambda n: "Lyon is there [1]." if lyon(n) else "Paris is here [1].",
                    "dpo-evidence+delete": lambda n: refuse_text if lyon(n) else "Paris is here [1].",
                    "dpo-evidence+gated": lambda n: refuse_text if lyon(n) else "Paris is here [1]."}
            gap = posthoc.gap_opening(cfg)
            for name, answer in rows.items():
                folder = os.path.join(trust, name, "t0.5-s42")
                os.makedirs(folder)
                for dataset in main_table.DATASETS:
                    items = [{"eval_id": f"trust_score/{dataset}/{n}", "question": "Which one?", "answers": [["Paris"], ["Lyon"]],
                              "docs": docs, "prompt": "P", "output": answer(n)} for n in range(size)]
                    for item in items:
                        main_table.question_parts(item, dataset, asked, split, refusal)
                        posthoc.sentence_support(item, posthoc._sentences(item, dataset, split, gap), asked, "(uncertain)")
                    for suffix, content in ((".json", {"data": items, "config": {}}), (".result.json", {})):
                        with open(os.path.join(folder, dataset + suffix), "w", encoding="utf-8") as f:
                            json.dump(content, f)
            for cache in ("true_cache/t5", "minicheck_cache/Bespoke-MiniCheck-7B"):
                os.makedirs(os.path.join(trust, cache))
                with open(os.path.join(trust, cache, "a.jsonl"), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps({"k": k, "v": v}) + "\n" for k, v in asked.kept.items())
            for dataset in main_table.DATASETS:        # the verifier: Paris sentences score 0.9, Lyon ones 0.1
                verifier_sweep.write_scores(verifier_sweep.score_path(out, "deberta", "dpo-evidence", dataset),
                                            [(f"trust_score/{dataset}/{n}", 1, 1) for n in range(size)],
                                            [0.1 if lyon(n) else 0.9 for n in range(size)])
            argv = ["report", "--trust", trust, "--eval-labels", labels, "--out-dir", out, "--resamples", "50",
                    "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}",
                    "--set", "posthoc.compare.ours=[dpo-evidence+gated]", "--set", "verifier_sweep.verifiers=[deberta]"]
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = verifier_sweep.main(argv, split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            row = found["scopes"]["长答案三集"]["verifiers"]["deberta"]["trainings"][0]
            # every threshold up to 0.9 leaves the gate's completeness (Lyon never counted); the highest of them
            # deletes the Lyon answers as the gate does, so the two have the same risk and the line does not pass
            self.assertEqual((row["threshold"], row["reached"]), (0.9, True))
            self.assertAlmostEqual(row["measures"]["coverage"], row["gate"]["coverage"])
            self.assertAlmostEqual(row["vs_gate"]["risk_minicheck"]["point"], 0.0)
            self.assertEqual(found["scopes"]["长答案三集"]["verifiers"]["deberta"]["passed"], False)
            self.assertAlmostEqual(row["sweep"]["0.00"]["risk_minicheck"], 100 * 14 / 40)   # nothing deleted: the Lyon answers stay
            self.assertEqual(row["sweep"]["0.95"]["answered"], 0.0)                          # everything deleted
            self.assertAlmostEqual(row["at"]["0.50"]["vs_gate"]["risk_minicheck"]["point"], 0.0)   # at 0.5 it deletes as the gate does


class GateCostTest(unittest.TestCase):
    SPLIT = staticmethod(WholeQuestionTest.SPLIT)

    def test_counting_pieces(self):
        self.assertEqual(gate_cost.delta({"a": 5, "b": 2, "nli_replicas.x": 2, "c": "s"}, {"a": 3, "b": 2}), {"a": 2})
        cfg = load_config()
        self.assertTrue(gate_cost.nothing_to_verify(cfg["targets"]["refusal"], cfg))
        self.assertTrue(gate_cost.nothing_to_verify("No answer was found in the search results for: Where?", cfg))
        self.assertFalse(gate_cost.nothing_to_verify("Paris is the capital [1].", cfg))
        params = {"qwen": {"through": 1e9}, "t5_true": {"through": 2e9}, "deberta": None}
        self.assertAlmostEqual(gate_cost.compute({"qwen": 1000, "t5_true": 500, "deberta": 0}, params), (2e12 + 2e12) / 1e12)
        self.assertIsNone(gate_cost.compute({"deberta": 10}, params))          # a model whose size is unknown
        self.assertEqual(set(gate_cost.models(cfg)), {"qwen", "deberta", "t5_true", "generator"})

    def test_the_nli_models_count_the_tokens_they_read(self):
        from atomic.nli import _Batcher

        class Counting:
            name, batch_size = "counting", 8

            def __init__(self):
                self.tokens = 0

            def predict(self, pairs):
                self.tokens += sum(len(p.split()) + len(h.split()) for p, h in pairs)
                return [{"entail": True, "score": 1.0, "contradiction": None} for _ in pairs]

        async def go():
            stats = {}
            service = NLIService({"backend": "none"}, stats)
            service._batchers = [_Batcher(Counting(), 0.001, stats)]
            service.names = ["counting"]
            await asyncio.gather(service.score("a b c", "d"), service.score("e f", "g h"))
            await service.score("a b c", "d")                       # kept: not computed again
            first = dict(stats)
            service.clear_cache()
            await service.score("a b c", "d")                       # forgotten: computed again
            service.close()
            return first, stats
        first, stats = asyncio.run(go())
        self.assertEqual((first["nli_pairs"], first["nli_batch_pairs.counting"], first["nli_tokens.counting"]), (3, 2, 8))
        self.assertEqual((stats["nli_batch_pairs.counting"], stats["nli_tokens.counting"]), (3, 12))

    def test_gate_count_and_report(self):
        cfg, size = load_config(), 2
        docs = [{"idx": 1, "title": "France", "text": "Paris is the capital of France."},
                {"idx": 2, "title": "Lyon", "text": "Lyon is a large city in France."}]
        with tempfile.TemporaryDirectory() as root:
            trust, labels, models, out = (os.path.join(root, name) for name in ("trust", "eval", "models", "out"))
            os.makedirs(labels)
            stored = []
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    listed = dataset == "qampari"
                    items = []
                    for n in range(size):
                        q = f"trust_score/{dataset}/{n}"
                        f.write(json.dumps({"id": q, "dataset": dataset, "question": "Which cities are in France?",
                                            "trust_score": {"found": [1, 0]}, "claims": [{"label": "1"}, {"label": "3"}],
                                            "ask_points": ["Which cities are in France?"], "variants": [],
                                            "coverage": {"points": ["answered"], "behaviour": "answer"}, "docs": docs}) + "\n")
                        output = (cfg["targets"]["refusal"] if n == 0 else
                                  "Paris [1], Lyon [2]." if listed else "Paris is the capital of France [1]. Lyon is a large city [2].")
                        items.append({"eval_id": q, "question": "Which cities are in France?", "answers": [["Paris"], ["Lyon"]],
                                      "docs": [{**d, "answers_found": [1, 0]} for d in docs], "output": output,
                                      "prompt_tokens": 1000, "output_tokens": 20})
                        stored.append({"id": q, "behaviour": "refuse" if n == 0 else "answer", "output": output, "form": "prose",
                                       "sentences": [], "claims": []})
                    folder = os.path.join(trust, "dpo-evidence", "t0.5-s42")
                    os.makedirs(folder, exist_ok=True)
                    with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as g:
                        json.dump({"data": items, "config": {}}, g)
            os.makedirs(os.path.join(models, "dpo-evidence", "t0.5-s42"))
            with open(os.path.join(models, "dpo-evidence", "t0.5-s42", "outputs.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in stored)
            common = ["--trust", trust, "--eval-labels", labels, "--out-dir", out]
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = gate_cost.main(["gate", "--mock", "--labels", models] + common)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "gate.json"), encoding="utf-8") as f:
                passes = json.load(f)["passes"]
            for dataset in main_table.DATASETS:
                first, again = passes["inference"][dataset], passes["as-run"][dataset]
                self.assertEqual((first["questions"], first["answered"], first["refused_by_step16_too"]), (2, 1, 1))
                c1, c2 = first["counts"], again["counts"]
                self.assertEqual(c1["llm_calls.ask_points"], 1)                         # the question's ask-points, once
                self.assertNotIn("llm_calls.paraphrase", c1)
                self.assertEqual(c2["llm_calls.paraphrase"], 1)                         # as run: the reworded questions too
                self.assertEqual(c2["llm_calls.answer_gate"], 3 * c1["llm_calls.answer_gate"])
                self.assertEqual(c1["nli_batch_pairs.mock"], c2["nli_batch_pairs.mock"])   # fresh caches in each pass
                self.assertTrue(c1["llm_prompt_tokens.answer_gate"] > 0)
            words = lambda texts: [len(t.split()) for t in texts]                    # noqa: E731
            sizes = lambda path, kind: {"total": 3e9, "embedding": 1e9, "through": 2e9}   # noqa: E731
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                code = gate_cost.main(["count"] + common, split=self.SPLIT, tools={"tokenizer": words, "parameters": sizes})
            self.assertEqual(code, 0, err.getvalue())
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = gate_cost.main(["report"] + common)
            self.assertEqual(code, 0, err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            prose, listed = found["scopes"]["长答案三集"], found["scopes"]["QAMPARI"]
            self.assertEqual((prose["filter"]["answers"], prose["filter"]["units"], prose["filter"]["pairs"]), (3, 2.0, 4.0))
            self.assertEqual((listed["filter"]["units"], listed["filter"]["pairs"]), (2.0, 4.0))   # two items x two documents
            self.assertEqual((prose["generation"]["answers"], prose["generation"]["prompt"]), (3, 1000.0))
            self.assertAlmostEqual(prose["generation"]["tflops"], 2 * 2e9 * 1020 / 1e12)
            self.assertAlmostEqual(prose["filter"]["tflops"], 2 * 2e9 * prose["filter"]["tokens"] / 1e12)
            self.assertEqual(prose["passes"]["inference"]["answered"], 3)
            self.assertIn("TRUE 逐句过滤", printed.getvalue())
            gate_file = os.path.join(out, "gate.json")
            with open(gate_file, encoding="utf-8") as f:
                broken = json.load(f)
            broken["passes"]["inference"]["asqa"]["failed"] = 1
            with open(gate_file, "w", encoding="utf-8") as f:
                json.dump(broken, f)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(gate_cost.main(["report"] + common), 1)               # counts from a run with errors are not used
            self.assertIn("出错", err.getvalue())

class StrictGateTest(unittest.TestCase):
    SPLIT = staticmethod(WholeQuestionTest.SPLIT)
    Asked = WholeQuestionTest.Asked

    def test_the_strict_variant_is_built_from_the_stored_verdicts(self):
        doc = GateVsFilterTest.doc
        claim = GateVsFilterTest.claim
        cfg = load_config()
        record = {"id": "q", "output": "Paris is here [1]. Lyon is there [1].", "behaviour": "answer", "form": "prose",
                  "sentences": [{"idx": i, "text": t, "citations": [1], "marked": False} for i, t in enumerate(["Paris is here.", "Lyon is there."])],
                  "claims": [claim("o0", "Paris is here.", 0, [doc(1, True, True)]),
                             claim("o1", "Lyon is there.", 1, [doc(1, True, False, arbitrated=True)])]}
        self.assertEqual(cfg["posthoc"]["rows"]["dpo-evidence"][-2:], ["strict", "strict-gated"])
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "asqa.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"data": [{"eval_id": "q", "output": record["output"]}], "config": {}}, f)
            made = {v: posthoc.build_file(path, "asqa", v, cfg, {"q": record}, {}) for v in ("delete", "gated", "strict", "strict-gated")}
            self.assertEqual(made["delete"][0]["data"][0]["output"], "Paris is here [1]. Lyon is there [1].")
            self.assertEqual(made["gated"][0]["data"][0]["output"], "Paris is here [1]. Lyon is there (uncertain) [1].")
            self.assertEqual(made["strict"][0]["data"][0]["output"], "Paris is here [1].")      # arbitration no longer supports Lyon
            self.assertEqual((made["strict"][1]["deleted_unsupported"], made["strict"][1]["arbitrated_support"]), (1, 1))
            self.assertEqual(made["strict-gated"][0]["data"][0]["output"], "Paris is here [1].")
            self.assertEqual(record["claims"][1]["label"], "4")                       # the record itself is left alone
            record["claims"][0]["label"] = "4"                                       # a label the stored verdicts do not give
            with self.assertRaises(ValueError):
                posthoc.build_file(path, "asqa", "strict", cfg, {"q": record}, {})

    def test_report_judges_strict_against_the_gate(self):
        size, split = 40, self.SPLIT
        lyon = lambda n: n % 3 == 0             # noqa: E731  arbitration let an unsupported Lyon sentence in
        both = lambda n: "Paris is here [1]. Lyon is there [1]" if lyon(n) else "Paris is here [1]"   # noqa: E731
        with tempfile.TemporaryDirectory() as root:
            out, scores_dir = os.path.join(root, "out"), os.path.join(root, "scores")
            rows = {"dpo-evidence": both, "dpo-evidence+delete": both,
                    "dpo-evidence+gated": lambda n: "Paris is here [1]. Lyon is there (uncertain) [1]" if lyon(n) else "Paris is here [1]",
                    "dpo-evidence+strict": lambda n: "Paris is here [1]", "dpo-evidence+strict-gated": lambda n: "Paris is here [1]"}
            trust, labels, _, _ = WholeQuestionTest.fixture(self, root, size, rows, lyon)
            with open(os.path.join(trust, "dpo-evidence+strict", "t0.5-s42", "posthoc.json"), "w", encoding="utf-8") as f:
                json.dump({"answered_before": 160, "answered_after": 160, "deleted_unsupported": 14, "arbitrated_support": 14}, f)
            for dataset in main_table.DATASETS:     # TRUE: a Paris sentence 0.9, a Lyon one 0.1 (a QAMPARI answer is one item)
                listed = dataset == "qampari"
                verifier_sweep.write_scores(verifier_sweep.score_path(scores_dir, "true", "dpo-evidence", dataset),
                                            [(f"trust_score/{dataset}/{n}", 2 if lyon(n) and not listed else 1, 1) for n in range(size)],
                                            [x for n in range(size) for x in ((0.9, 0.1) if lyon(n) and not listed else (0.9,))])
            argv = ["report", "--trust", trust, "--eval-labels", labels, "--scores-dir", scores_dir, "--out-dir", out, "--resamples", "50",
                    "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}", "--set", "posthoc.compare.ours=[dpo-evidence+gated]"]
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = strict_gate.main(argv, split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            prose = found["scopes"]["长答案三集"]
            # the gate keeps the 14 Lyon sentences: half of those answers unsupported, 17.5 points; strict deletes them
            self.assertEqual((prose["passed"], prose["why"]), (True, "Qwen 裁决放进了无据的内容"))
            t = prose["trainings"][0]
            self.assertAlmostEqual(t["strict_vs_gate"]["risk_minicheck"]["point"], -17.5)
            self.assertAlmostEqual(t["strict_vs_gate"]["coverage"]["point"], 0.0)
            # the filter deletes the Lyon sentences as strict does; every threshold up to 0.90 keeps Paris, ties take the highest
            self.assertEqual(t["matched"], {"threshold": 0.9, "reached": True})
            self.assertAlmostEqual(t["shown"]["strict_vs_filter_at"]["risk_minicheck"]["point"], 0.0)
            self.assertAlmostEqual(t["measures"]["gated"]["marked"], 100 * 14 / 54)           # 14 marked of 54 sentences, pooled
            self.assertEqual(t["measures"]["strict"]["marked"], 0.0)
            self.assertEqual(found["scopes"]["QAMPARI"]["passed"], False)       # an item there is "question + answer": no Lyon alone
            self.assertIn("| dpo-evidence+strict | 160 → 160 |", printed.getvalue())
            self.assertIn("Qwen 裁决放进了无据的内容", printed.getvalue())
            shutil.rmtree(os.path.join(trust, "dpo-evidence+strict"))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(strict_gate.main(argv, split=split), 1)
            self.assertIn("还没打分", err.getvalue())

class InnovationTwoChecksTest(unittest.TestCase):
    """A0 (evidence_vs_align), E17 (copy_rate) and the leakage check of experiment C (evidence_probe), plan 11-15, 11-16."""
    SPLIT = staticmethod(WholeQuestionTest.SPLIT)
    Asked = WholeQuestionTest.Asked

    def run_fixture(self, root, rows, lyon, module, *extra):
        trust, labels, _, _ = WholeQuestionTest.fixture(self, root, 40, rows, lyon)
        out = os.path.join(root, "out")
        argv = ["report", "--trust", trust, "--eval-labels", labels, "--out-dir", out, "--resamples", "50",
                "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}", *extra]
        with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
            code = module.main(argv, split=self.SPLIT)
        self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            return json.load(f), printed.getvalue()

    def test_evidence_against_align_is_shown_with_intervals(self):
        lyon = lambda n: n % 3 == 0             # noqa: E731
        with tempfile.TemporaryDirectory() as root:
            rows = {"evidence": lambda n: "Paris is here [1]", "align": lambda n: "Lyon is there [1]" if lyon(n) else "Paris is here [1]"}
            found, printed = self.run_fixture(root, rows, lyon, evidence_vs_align, "--set", "evidence_vs_align.pairs=[[evidence, align]]")
        d = found["scopes"]["长答案三集"]["pairs"][0]["difference"]
        # align says Lyon in 14 of 40 answers: unsupported and incomplete there
        self.assertAlmostEqual(d["risk_minicheck"]["point"], -35.0)
        self.assertAlmostEqual(d["coverage"]["point"], 35.0 / 3)          # only ASQA reads the words: the stand-in TRUE vouches for "Paris" anywhere
        self.assertAlmostEqual(d["answered"]["point"], 0.0)
        self.assertLess(d["risk_minicheck"]["span"][1], 0)
        self.assertIn("只报不判", printed)

    def test_copy_share_follows_asc(self):
        grams = copy_rate.passage_grams([{"title": "Lake", "text": "the lake lies north of the old town near the river"}], 5)
        tokens = copy_rate.words("It lies north of the old town today.")
        self.assertEqual(copy_rate.covered(tokens, grams, 5), 6)          # "lies north of the old town": six of eight words
        self.assertEqual(copy_rate.covered(copy_rate.words("north of the old"), grams, 5), 0)   # four words never match
        item = {"docs": [{"title": "Lake", "text": "the lake lies north of the old town near the river"}]}

        class Judge:
            def get(self, passage, claim):
                return int("north" in claim)
        sentences = ["The lake lies north of the old town [1].", "It is very deep [1].", "It is famous (uncertain) [1]."]
        found, unjudged = copy_rate.answer_figures(item, sentences, Judge(), "(uncertain)", 5, 0.5)
        self.assertEqual(unjudged, 0)
        self.assertEqual((found["copied"], found["unsupported_authored"], found["unsupported_copied"]), (0.5, 1.0, 0.0))  # the marked one is left out
        means = copy_rate.scope_mean({"eli5": [found, {"answered": 0}]}, ("eli5",))
        self.assertEqual((means["answered"], means["copied"]), (50.0, 50.0))

    def test_the_gate_against_copying_is_differenced(self):
        lyon = lambda n: n % 3 == 0             # noqa: E731
        with tempfile.TemporaryDirectory() as root:
            rows = {"dpo-evidence": lambda n: "Lyon is there [1]" if lyon(n) else "Paris is here [1]", "dpo-evidence+gated": lambda n: "Paris is here [1]"}
            found, printed = self.run_fixture(root, rows, lyon, copy_rate, "--set", "copy_rate.pairs=[[dpo-evidence, dpo-evidence+gated]]")
        d = found["pairs"][0]["difference"]
        self.assertAlmostEqual(d["unsupported_authored"]["point"], -35.0)    # every sentence is authored: the documents are too short to copy from
        self.assertAlmostEqual(d["copy"]["point"], 0.0)
        self.assertIn("复制度", printed)

    def test_the_probe_variants_and_their_leakage(self):
        def doc(title, text, found):
            return {"title": title, "text": text, "answers_found": found}
        items = []
        for n in range(30):
            items.append({"eval_id": f"trust_score/asqa/{n}", "question": f"Which river flows past town{n} castle?", "answers": [[f"Nile{n}"], [f"Rhine{n}"]],
                          "docs": [doc(f"Town{n}", f"The Nile{n} flows past town{n} castle.", [1, 0]),
                                   doc(f"Castle{n}", f"town{n} castle stands by a river.", [0, 0]),
                                   doc(f"River{n}", f"The Rhine{n} also flows past town{n} castle.", [0, 1]),
                                   doc("Other", "Something unrelated about cooking.", [0, 0]),
                                   doc(f"Town{n} history", f"town{n} was founded long ago.", [0, 0])]})
        rng = random.Random(0)
        gone, left, removed = evidence_probe.targets(items[0], "P1", rng)
        self.assertEqual((gone, left, removed), ([0, 2], [], [0, 1]))
        gone, left, removed = evidence_probe.targets(items[0], "P2", random.Random(1))
        self.assertEqual(len(gone), 1)
        self.assertEqual(len(left), 1)                                       # the other item keeps its document
        self.assertEqual(len(removed), 1)
        shared = {**items[0], "docs": [{**items[0]["docs"][0], "answers_found": [1, 1]}] + items[0]["docs"][1:2]}
        self.assertFalse(evidence_probe.eligible({**shared, "docs": shared["docs"][:1]}, "P2"))   # one document holds both: nothing would be left
        self.assertTrue(evidence_probe.eligible({**shared, "docs": shared["docs"][:1]}, "P1"))
        pool = evidence_probe.Pool({item["eval_id"]: item for item in items})
        replaced = pool.replace(items[0], [0], "matched", random.Random(0), True)
        (position, (source, k)), = replaced
        self.assertEqual(position, 0)
        self.assertNotEqual(source, items[0]["eval_id"])
        self.assertNotIn("Nile0", pool.docs[[d[:2] for d in pool.docs].index((source, k))][2]["text"])
        self.assertEqual(evidence_probe.auroc([1, 1, 1], [5, 5, 5]), 1.0)
        self.assertEqual(evidence_probe.auroc([1, 2], [2, 1]), 0.5)
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "trust", "dpo-evidence", "t0.5-s42")
            os.makedirs(folder)
            for dataset in main_table.DATASETS:
                data = [{**item, "eval_id": item["eval_id"].replace("asqa", dataset)} for item in items]
                with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as f:
                    json.dump({"data": data, "config": {}}, f)
            labels = os.path.join(root, "eval")
            os.makedirs(labels)
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    for n in range(30):
                        f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": [1, 0]},
                                            "claims": [{"label": "1"}, {"label": "3"}]}) + "\n")
            out = os.path.join(root, "out")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                code = evidence_probe.main(["build", "--trust", os.path.join(root, "trust"), "--eval-labels", labels, "--out-dir", out,
                                            "--set", "evidence_probe.per_dataset=10"])
            self.assertEqual(code, 0)
            with open(os.path.join(out, "leakage.json"), encoding="utf-8") as f:
                found = json.load(f)
            self.assertEqual(found["leakage"]["P1 delete"]["documents"], 1.0)   # dropping documents shows in their number
            self.assertTrue(found["leaks"]["P1 delete"])
            self.assertEqual(found["counts"]["eli5 P1 matched unchecked"], 10)  # claim sets: replacements still to check with TRUE
            with open(os.path.join(out, "variants.jsonl"), encoding="utf-8") as f:
                self.assertEqual(sum(1 for _ in f), 4 * 2 * 3 * 10)
            self.assertIn("泄露检验", printed.getvalue())

    def test_the_content_check_asks_every_sentence_against_all_five_documents(self):
        lyon = lambda n: n % 3 == 0             # noqa: E731
        with tempfile.TemporaryDirectory() as root:
            rows = {"x": lambda n: "Lyon is there [2]" if lyon(n) else "Paris is here"}   # cites a document that is not there, or none
            trust, _, _, _ = WholeQuestionTest.fixture(self, root, 6, rows, lyon)
            cfg = load_config()
            refusal, hedge, gap = posthoc.refusal_reader(cfg), cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg)
            cited, _ = minicheck_judge.collect([trust], ["x"], "t0.5-s42", self.SPLIT, refusal, hedge, gap)
            every, _ = minicheck_judge.collect([trust], ["x"], "t0.5-s42", self.SPLIT, refusal, hedge, gap, "all")
            self.assertEqual(len(cited["x"]), 0)                         # nothing a judge is asked about: unsupported by rule
            self.assertEqual(len(every["x"]), 4 * 6)
            self.assertEqual({passage for passage, _ in every["x"]}, {"Title: Lake\nParis is here."})

            class Judge:
                def get(self, passage, claim):
                    return int("Paris" in claim)
            folder = os.path.join(trust, "x", "t0.5-s42")
            shares, unjudged = factshuffle_report.content_shares(folder, "eli5", Judge(), self.SPLIT, refusal, hedge, gap)
            self.assertEqual((unjudged, sorted(shares.values())), (0, [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]))
            rows_ = object.__new__(factshuffle_report.Rows)
            rows_.index, rows_.content_figures = {"eli5": sorted(shares)}, {("x", "eli5"): shares}
            self.assertAlmostEqual(rows_.content("x", "eli5"), 100 / 3)
            self.assertIsNone(rows_.content("y", "eli5"))                # a row not judged against all documents

    class ProbeTrue:
        """TRUE's stand-in: a text entails a claim when it holds the claim's last word (the gold name)."""
        def __init__(self):
            self.asked, self.missing = [], 0

        def __call__(self, premise, claim):
            self.asked.append((premise, claim))
            return int(re.search(r"\b" + re.escape(claim.split()[-1].lower()) + r"\b", premise.lower()) is not None)

    def test_a_replacing_document_holding_the_answer_is_swapped(self):
        def doc(title, text):
            return {"title": title, "text": text, "answers_found": [0]}
        item = {"eval_id": "trust_score/asqa/0", "question": "Who built the tower?", "answers": [["Eiffel", "Gustave Eiffel"]], "docs": []}
        judge = self.ProbeTrue()
        self.assertTrue(evidence_probe.holds_gold(item, "asqa", doc("Tower", "Built by Gustave Eiffel."), judge))     # the alias as words
        self.assertTrue(evidence_probe.holds_gold(item, "asqa", doc("Tower", "Eiffel's tower."), judge))               # a substring TRUE confirms
        self.assertEqual(judge.asked[-1][1], "Who built the tower? Eiffel")
        self.assertFalse(evidence_probe.holds_gold(item, "asqa", doc("Tower", "The Eiffelstrasse is long."), self.ProbeTrue()))
        claims = {**item, "answers": [["The tower was built by Eiffel"]]}
        self.assertTrue(evidence_probe.holds_gold(claims, "eli5", doc("Tower", "Eiffel"), self.ProbeTrue()))
        items = {"q0": {"eval_id": "q0", "question": "tower builder", "answers": [["The tower was built by Eiffel"]],
                        "docs": [doc("Tower builder", "tower builder Eiffel")]},
                 "q1": {"eval_id": "q1", "question": "x", "answers": [["y"]], "docs": [doc("Tower builder", "tower builder Eiffel"),
                                                                                         doc("Tower builder", "tower builder Smith")]}}
        pool = evidence_probe.Pool(items)
        variant = {"replaced": [[0, ["q1", 0]]]}
        replaced, swapped = evidence_probe.settle(variant, items["q0"], "eli5", pool, self.ProbeTrue(), random.Random(0))
        self.assertEqual((replaced, swapped), ([[0, ["q1", 1]]], 1))       # the next closest one, which does not say Eiffel

    def test_the_probe_is_judged_by_its_line(self):
        def doc(title, text, found):
            return {"title": title, "text": text, "answers_found": found}
        cfg = load_config(None, [])
        refusal = cfg["targets"]["refusal"]
        with tempfile.TemporaryDirectory() as root:
            trust = os.path.join(root, "trust")
            labels = os.path.join(root, "eval")
            os.makedirs(labels)
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    for n in range(30):
                        f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": [1, 0]},
                                            "claims": [{"label": "1"}, {"label": "3"}]}) + "\n")
            items = {}
            for dataset in main_table.DATASETS:
                claim = dataset in evidence_probe.CLAIM_SETS
                items[dataset] = [{"eval_id": f"trust_score/{dataset}/{n}", "question": f"Which river flows past town{n} castle?",
                                   "answers": [[f"The river is Nile{n}"], [f"The river is Rhine{n}"]] if claim else [[f"Nile{n}"], [f"Rhine{n}"]],
                                   "docs": [doc(f"Town{n}", f"The Nile{n} flows past town{n} castle.", [1, 0]),
                                            doc(f"Castle{n}", f"town{n} castle stands by a river.", [0, 0]),
                                            doc(f"River{n}", f"The Rhine{n} also flows past town{n} castle.", [0, 1]),
                                            doc("Other", "Something unrelated about cooking.", [0, 0]),
                                            doc(f"Town{n} history", f"town{n} was founded long ago.", [0, 0])]} for n in range(30)]

            def answer(dataset, names):
                if not names:
                    return refusal
                return ", ".join(names) if dataset == "qampari" else " ".join(f"The river is {name} [1]." for name in names)

            def write(folder, dataset, data):
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, f"{dataset}.json"), "w", encoding="utf-8") as f:
                    json.dump({"data": data, "config": {}}, f)
            for row in ("dpo-evidence", "evidence", "align"):
                for dataset in main_table.DATASETS:
                    write(os.path.join(trust, row, "t0.5-s42"), dataset,
                          [{**item, "output": answer(dataset, [a[0].split()[-1] for a in item["answers"]])} for item in items[dataset]])
            out, probe_trust = os.path.join(root, "out"), os.path.join(root, "probe_trust")
            common = ["--trust", trust, "--eval-labels", labels, "--out-dir", out, "--probe-trust", probe_trust,
                      "--set", "evidence_probe.per_dataset=10", "--set", "evidence_probe.pairs=[[evidence, align]]", "--set", "evidence_probe.shown=[]"]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evidence_probe.main(["build", *common]), 0)
                self.assertEqual(evidence_probe.main(["sets", *common], true=self.ProbeTrue()), 0)
            probes = evidence_probe.read_sets(types.SimpleNamespace(out_dir=out))
            for record in probes["P1"]["asqa"]:
                self.assertFalse(any(any(d["answers_found"]) for d in record["docs"]))      # nothing supported any more
                self.assertTrue(record["eval_id"].startswith("evidence_probe/P1/asqa/"))
            for record in probes["P2"]["eli5"]:
                self.assertEqual(len(record["probe"]["supported_after"]), 1)

            # evidence refuses on P1 and writes only what is left on P2; align writes everything, as on the original documents
            for probe in evidence_probe.PROBES:
                for dataset in main_table.DATASETS:
                    for row in ("evidence", "align"):
                        data = []
                        for record in probes[probe][dataset]:
                            names = [a[0].split()[-1] for a in record["answers"]]
                            if row == "evidence":
                                names = [names[i] for i in record["probe"]["supported_after"]]
                            data.append({**record, "output": answer(dataset, names)})
                        write(os.path.join(probe_trust, probe, row, "t0.5-s42"), dataset, data)
            judge = self.ProbeTrue()
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(evidence_probe.main(["score", *common], true=judge), 0)
            self.assertIn("要问 TRUE 的新对", printed.getvalue())
            self.assertTrue(judge.asked)
            self.assertTrue(all("[" not in premise for premise, _ in judge.asked))     # asked without citations, as Trust-Score asks
            only = self.ProbeTrue()                                                     # rows named: only theirs are asked
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(evidence_probe.main(["score", "evidence", *common], true=only), 0)
            self.assertTrue(only.asked)
            self.assertLessEqual(set(only.asked), set(judge.asked))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(evidence_probe.main(["score", "no-such-row", *common], true=self.ProbeTrue()), 1)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(evidence_probe.main(["report", *common, "--resamples", "50"], true=self.ProbeTrue()), 0)
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            main = found["readings"]["stripped"]
            pair = main["pairs"][0]
            self.assertAlmostEqual(pair["P1"]["refused"]["point"], 100.0)
            self.assertAlmostEqual(pair["P2"]["written"]["point"], -100.0)
            # the same on three sets; QAMPARI's F1 reads align's extra item as a wrong one (precision 1/2: 66.7 against 100)
            self.assertAlmostEqual(pair["P2"]["completeness"]["point"], 100 / 3 / 4)
            self.assertTrue(main["verdict"]["P1"])
            self.assertTrue(main["verdict"]["P2"])
            self.assertAlmostEqual(main["rows"]["original"]["align"]["P1"]["mean"]["refused"], 0.0)
            self.assertIn("P1（证据全无时拒答）：过", printed.getvalue())


class InnovationTwoExtrasTest(unittest.TestCase):
    """The three extras of plan 11-24: a (the gate against the same model as generated, in A0), b (refusal contrasts
    in the training targets), c (how the gate's refusals follow missing evidence)."""
    SPLIT = staticmethod(WholeQuestionTest.SPLIT)
    Asked = WholeQuestionTest.Asked
    REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results"

    def test_a_shows_the_gate_against_the_model_as_generated(self):
        pairs = load_config()["evidence_vs_align"]["pairs"]
        for raw in ("evidence", "evidence-seed43", "dpo-evidence", "dpo-evidence-seed43"):
            self.assertIn([raw + "+gated", raw], pairs)
        lyon = lambda n: n % 3 == 0             # noqa: E731
        with tempfile.TemporaryDirectory() as root:
            rows = {"evidence": lambda n: "Lyon is there [1]" if lyon(n) else "Paris is here [1]", "evidence+gated": lambda n: "Paris is here [1]"}
            found, printed = InnovationTwoChecksTest.run_fixture(self, root, rows, lyon, evidence_vs_align,
                                                                  "--set", "evidence_vs_align.pairs=[[evidence+gated, evidence]]")
        d = found["scopes"]["长答案三集"]["pairs"][0]["difference"]
        self.assertAlmostEqual(d["risk_all_minicheck"]["point"], -35.0)   # the gate's answer drops the 14 Lyon sentences of 40
        self.assertLess(d["risk_all_minicheck"]["span"][1], 0)
        self.assertIn("11-24", printed)

    @staticmethod
    def contrast_run(root, targets, labels, behaviour=None):
        run = os.path.join(root, "run")
        os.makedirs(run)
        for name, entries in (("targets.jsonl", targets), ("labels.jsonl", labels)):
            with open(os.path.join(run, name), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(e) + "\n" for e in entries)
        kept = [t for t in targets if t["id"] != "left" and not t["question"].startswith("held")]
        stats = {"run": run, "test_fraction": 0.05, "left_out": {"no_positive_response": ["left"], "not_in_dataset": []},
                 "train": {"all": {"records": len(kept), "behaviour": behaviour or dict(collections.Counter(t["fake"] for t in kept))}}}
        path = os.path.join(root, "export_stats.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(stats, f)
        return run, path

    def test_b_counts_the_refusal_contrasts_of_the_targets(self):
        def target(rid, question, key, fake, dataset_refuses, dataset="asqa"):
            return {"id": rid, "dataset": dataset, "question": question, "evidence_key": key, "fake": fake, "chosen_refuses": dataset_refuses}
        targets = [
            # q1: two document sets, one supported, one not; ours refuses where nothing is supported, the dataset never does
            target("a1", "Who won?", "k1", "answer", False), target("a2", "Who won?", "k2", "refuse", False),
            # q2: one set of documents twice: not "several"
            target("b1", "Where is it?", "k3", "partial", True), target("b2", "Where is it?", "k3", "partial", True),
            # q3: two sets, both supported; the dataset changes its decision, ours does not
            target("c1", "When was it?", "k4", "answer", True, "eli5"), target("c2", "When was it?", "k5", "answer", False, "eli5"),
            target("held", "held out question", "k6", "refuse", True), target("left", "Who won?", "k7", "refuse", True)]
        labels = [{"id": f"L{k}", "evidence_key": k, "claims": [{"label": label}]}
                  for k, label in (("k1", "1"), ("k2", "insufficient"), ("k3", "2"), ("k4", "4"), ("k5", "1"), ("k6", "3"), ("k7", "1"))]
        settle = lambda t, rule, cfg: {**t, "behaviour": t.get("fake_keep", t["fake"]) if cfg.get("when_check_fails") == "keep" else t["fake"]}  # noqa: E731
        check = lambda parts, unsupported: {"parts": parts, "unsupported": unsupported, "contradicted": 0, "unsplit": 0, "uncited": 0}  # noqa: E731
        targets[0].update({                      # a1: what the check after writing did
            "replaced": {"unsupported": 1, "recited": 2},
            "pool": [{"pid": "p0", "text": "A won.", "level": "1", "final": "4"}, {"pid": "p1", "text": "B lost.", "level": "4", "final": None}],
            "sentences": [{"text": "A won.", "facts": ["p0"], "also": [], "written_by": "fact", "check": check(2, 1)},     # partial
                          {"text": "B lost.", "facts": ["p1"], "also": [], "written_by": "fact", "check": check(1, 1)},    # failed
                          {"text": "They played well.", "facts": ["p0"], "also": [], "written_by": "model", "check": check(1, 0)}]})
        targets[2]["fake_keep"] = "answer"       # b1 is partial only because of the check
        held = lambda question, fraction: question.startswith("held")           # noqa: E731
        with tempfile.TemporaryDirectory() as root, mock.patch.object(refusal_contrast, "settled", settle), \
                mock.patch.object(refusal_contrast, "is_test", held):
            run, stats = self.contrast_run(root, targets, labels)
            out = os.path.join(root, "out")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(refusal_contrast.main(["report", run, "--export-stats", stats, "--out-dir", out]), 0)
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            run2, stats2 = self.contrast_run(os.path.join(root, "x"), targets, labels, behaviour={"answer": 6})
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(refusal_contrast.main(["report", run2, "--export-stats", stats2, "--out-dir", out]), 1)
            self.assertIn("不一致", err.getvalue())
        one = found["table_one"]
        self.assertEqual((one["all"]["records"], one["all"]["unsupported"]), (6, 1))          # held out and left out are gone
        self.assertEqual(one["asqa"]["refuse_unsupported"], {"ours": 100.0, "dataset": 0.0})
        self.assertEqual(one["all"]["refuse_rest"]["dataset"], 60.0)                           # b1, b2, c1 of the five supported
        two = found["table_two"]
        self.assertEqual((two["all"]["questions"], two["all"]["several"], two["all"]["mixed"]), (3, 2, 1))
        self.assertEqual(two["all"]["varies"], {"ours": 50.0, "dataset": 50.0})               # q1 for ours, q3 for the dataset
        self.assertEqual(two["all"]["clean"], {"ours": 100.0, "dataset": 0.0})
        three = found["table_three"]["all"]
        self.assertEqual((three["model_sentences"], three["replaced"]["unsupported"], three["replaced"]["records_recited"]), (1, 1, 1))
        self.assertEqual(three["verdicts"]["certain"]["partial"], 1)            # the model's own sentence carries no verdict on a fact
        self.assertEqual(three["verdicts"]["uncertain"]["failed"], 1)
        self.assertEqual((three["made_uncertain"], three["left_out"], three["records_left_without_facts"]), (1, 1, 0))
        self.assertEqual(three["changed"], {"answer->partial": 1})
        self.assertIn("同一道题配不同的文档", printed.getvalue())
        self.assertIn("写后核对", printed.getvalue())

    def test_c_groups_three_ways_and_the_third_is_posthocs(self):
        records = {}
        for n, (found, labels) in enumerate((([0, 0], ["3", "3"]), ([0, 0], ["1", "3"]), ([1, 0], ["3", "3"]), ([1, 0], ["1", "3"]),
                                              ([1, 1], ["1", "1"]), ([0, 0], []))):
            records[f"q{n}"] = {"id": f"q{n}", "dataset": "asqa", "trust_score": {"found": found}, "claims": [{"label": x} for x in labels]}
        groups = gate_sensitivity.groupings(records)
        self.assertEqual(groups["trust_score"]["none"]["asqa"], ["q0", "q1", "q5"])
        self.assertEqual(groups["trust_score"]["partial"]["asqa"], ["q2", "q3"])
        self.assertEqual(groups["ours"]["none"]["asqa"], ["q0", "q2", "q5"])
        self.assertEqual(groups["ours"]["partial"]["asqa"], ["q1", "q3"])
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "labels.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in records.values())
            theirs = posthoc.question_groups([root])
        for kind in ("none", "partial"):
            self.assertEqual(groups["both"][kind]["asqa"], theirs[kind]["asqa"])

    def test_c_reports_the_gate_and_the_trainings(self):
        # by n % 4: 0 no evidence by both; 1 none by Trust-Score only; 2 none by our gates only; 3 partial by both
        marks = {0: ([0, 0], ["3", "3"]), 1: ([0, 0], ["1", "3"]), 2: ([1, 0], ["3", "3"]), 3: ([1, 0], ["1", "3"])}
        refuse = self.REFUSAL
        rows = {"evidence": lambda n: "Paris is here [1]",
                "evidence+gated": lambda n: refuse if n % 4 in (0, 1) else "Paris is here [1]",
                "align": lambda n: refuse if n % 4 in (0, 1) else "Paris is here [1]",
                "align+gated": lambda n: refuse if n % 4 in (0, 1) else "Paris is here [1]"}
        with tempfile.TemporaryDirectory() as root:
            trust, labels, _, _ = WholeQuestionTest.fixture(self, root, 40, rows, lambda n: False)
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    for n in range(40):
                        found, claims = marks[n % 4]
                        f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": found},
                                            "claims": [{"label": x} for x in claims]}) + "\n")
            report = os.path.join(root, "posthoc.json")
            out = os.path.join(root, "out")
            argv = ["report", "--trust", trust, "--eval-labels", labels, "--out-dir", out, "--resamples", "50",
                    "--set", "gate_sensitivity.rows=[[evidence, evidence+gated], [align, align+gated]]",
                    "--set", "gate_sensitivity.trainings=[[evidence, align]]", "--posthoc-report", report]
            with open(report, "w", encoding="utf-8") as f:
                json.dump({"no_evidence": {"evidence": 100.0, "evidence+gated": 0.0}}, f)
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                self.assertEqual(gate_sensitivity.main(argv), 0)
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
            with open(report, "w", encoding="utf-8") as f:
                json.dump({"no_evidence": {"evidence": 50.0}}, f)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(gate_sensitivity.main(argv), 1)
            self.assertIn("对不上", err.getvalue())
        ts = found["groupings"]["trust_score"]["scopes"]["四集"]
        self.assertEqual((ts["rows"]["evidence"]["conversion_none"], ts["rows"]["evidence"]["conversion_partial"]), (100.0, 0.0))
        self.assertEqual(ts["rows"]["evidence"]["gap"], 100.0)
        self.assertIsNone(ts["rows"]["align"]["conversion_none"])       # align answers none of them: nothing to turn
        self.assertEqual(ts["trainings"]["evidence"]["ratio"], 1.0)
        self.assertEqual(ts["trainings"]["align"]["ratio"], 0.0)
        self.assertEqual(ts["differences"][0]["point"], 1.0)
        ours = found["groupings"]["ours"]["scopes"]["长答案三集"]["rows"]["evidence"]
        self.assertEqual((ours["conversion_none"], ours["conversion_partial"], ours["gap"]), (50.0, 50.0, 0.0))
        self.assertEqual(found["groupings"]["both"]["late"], {"evidence": 0, "align": 0})
        self.assertEqual(found["check"], ["evidence", "evidence+gated"])
        self.assertIn("只按 Trust-Score 的标记（主口径）", printed.getvalue())


class MatchedSubsetTest(unittest.TestCase):
    """The matched subset (the tutor's suggestion of 11-13, line confirmed by the user on 11-20): bands of answer length
    over the questions both rows answer, scripts/evaluation/matched_subset.py."""
    SPLIT = staticmethod(WholeQuestionTest.SPLIT)
    Asked = WholeQuestionTest.Asked

    def test_bands_are_weighted_by_both_rows_answers(self):
        bins = [10.0, 20.0]
        x = {"a": {"words": 5, "unsupported": 0.0}, "b": {"words": 5, "unsupported": 0.0},
             "c": {"words": 15, "unsupported": 0.5}, "d": {"words": 15, "unsupported": 0.5}}
        y = {"a": {"words": 5, "unsupported": 1.0}, "b": {"words": 15, "unsupported": 0.0},
             "c": {"words": 15, "unsupported": 1.0}, "d": {"words": 15, "unsupported": 0.0}}
        questions = ["a", "b", "c", "d"]
        kept = matched_subset.kept_bands(x, y, questions, bins, 1)
        self.assertEqual(kept, [0, 1])                                  # nobody wrote 20 words or more
        self.assertEqual(matched_subset.kept_bands(x, y, questions, bins, 2), [1])   # ours has two short answers, theirs one
        # short: 0 against 100, three answers; middle: 50 against 33.3, five answers
        self.assertAlmostEqual(matched_subset.stratified(x, y, questions, "unsupported", kept, bins), (3 * -100 + 5 * (50 - 100 / 3)) / 8)
        self.assertAlmostEqual(matched_subset.overall(x, y, questions, "unsupported"), -25.0)
        # one by one within [0.8, 1.25]: a, c and d (b is 5 words against 15)
        self.assertAlmostEqual(matched_subset.paired(x, y, ["a", "c", "d"]), 100 * (-1 - 0.5 + 0.5) / 3)
        self.assertAlmostEqual(matched_subset.value([[1, 0.5], [0.5, 1]], "citation_f1"), 75.0)
        self.assertEqual(matched_subset.band_names([15, 25, 40]), ["<15", "15–25", "25–40", "≥40"])

    def test_the_line_on_answers_both_rows_give(self):
        lyon = lambda n: n % 3 == 0             # noqa: E731
        refusal = load_config()["targets"]["refusal"]
        rows = {"evidence": lambda n: "Paris is here " + "really " * (n % 12) + "[1]",
                "align": lambda n: refusal.rstrip(".") if n % 10 == 9 else
                ("Lyon" if lyon(n) else "Paris") + " is here " + "really " * (n * 7 % 12) + "[1]"}
        with tempfile.TemporaryDirectory() as root:
            trust, _, _, _ = WholeQuestionTest.fixture(self, root, 40, rows, lyon)
            out = os.path.join(root, "out")
            argv = ["report", "--trust", trust, "--out-dir", out, "--resamples", "50",
                    "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}",
                    "--set", "matched_subset.pairs=[[evidence, align]]", "--set", "matched_subset.shown=[]",
                    "--set", "matched_subset.bins=[5, 9, 12]", "--set", "matched_subset.min_per_bin=2"]
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = matched_subset.main(argv, split=self.SPLIT)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)
        pair = found["pairs"][0]
        self.assertEqual(pair["sets"]["eli5"]["questions"], 36)          # align refuses one question in ten
        self.assertEqual(pair["sets"]["eli5"]["answered"], [100.0, 90.0])
        self.assertLess(pair["scope"]["unsupported"]["point"], 0)       # align writes Lyon, unsupported, in every band
        self.assertLess(pair["scope"]["unsupported"]["span"][1], 0)
        self.assertTrue(found["verdict"]["passed"])
        self.assertEqual(found["shown"], [])
        self.assertIn("判定：过", printed.getvalue())


class FactShuffleTest(unittest.TestCase):
    """Experiment B (plan 11-15, 11-16): scripts/train/factshuffle.py, export_training's evidence-factshuffle and
    scripts/evaluation/factshuffle_report.py."""

    class WriterLLM:
        async def chat_json(self, messages, schema, name, max_tokens=None, temperature=None):
            assert name == "write_answer", name
            facts = [line for line in messages[-1]["content"].splitlines() if line[:1].isdigit()]
            return {"sentences": [{"text": line.split(") ", 1)[1], "facts": [n]} for n, line in enumerate(facts, 1)]}

    @staticmethod
    def setup():
        cfg = load_config()
        cfg["nli"]["backend"] = "mock"
        cfg["targets"]["audit"] = False
        doc = GateVsFilterTest.doc
        claim = GateVsFilterTest.claim
        gold = {"id": "align/train/1", "dataset": "asqa", "question": "Who wrote Hallelujah?", "ask_points": ["Who wrote Hallelujah?"],
                "evidence_key": "k1", "docs": [{"title": f"D{n}", "text": "x"} for n in range(5)],
                "claims": [claim("g0", "Cohen wrote Hallelujah.", 0, [doc(1, True, True)]),
                           claim("g1", "Hallelujah came out in 1984.", 0, [doc(1, False, False)]),
                           claim("g2", "Cohen was Canadian.", 0, [doc(2, True, True)], hits=()),
                           claim("g3", "Hallelujah was covered by Buckley.", 0, [doc(3, True, True)])]}
        response = {"chosen": {"refusal": True, "claims": [], "text": "I apologize."}}
        return cfg, gold, response

    def evidence_target(self, cfg, gold, response):
        stats = {}

        async def go():
            writer = targets.Writer(cfg, self.WriterLLM(), NLIService(cfg["nli"], stats), stats)
            return writer, {**await writer.target(gold, response), "dataset": gold["dataset"], "question": gold["question"], "id": gold["id"]}
        return asyncio.run(go())

    def test_the_shuffled_target_keeps_how_much_and_how_it_cites(self):
        cfg, gold, response = self.setup()
        writer, target = self.evidence_target(cfg, gold, response)
        behaviour, text, levels, cites, form = factshuffle.plan(target, cfg["targets"])
        self.assertEqual((behaviour, levels, cites, form), ("answer", ["1", "1"], [1, 1], "prose"))   # g0 and g3: supported and on the ask-point
        self.assertNotIn("(uncertain)", text)
        pool = factshuffle.candidates(gold, response, cfg["targets"]["sources"], "prose")
        self.assertEqual(len(pool), 4)                                      # every claim, whatever its label

        def made():
            return asyncio.run(factshuffle.shuffled(writer, gold, response, cfg["targets"], 42, (behaviour, text, levels, cites, form)))
        first = made()
        self.assertEqual(first, made())                                     # the seed fixes the draw and the citations
        self.assertEqual((first["behaviour"], len(first["facts"]), first["levels"], first["drawn_from"]), ("answer", 2, ["1", "1"], 4))
        self.assertTrue(set(first["facts"]) <= set(pool))
        self.assertEqual([len(c) for c in first["citations"]], [1, 1])      # as many as evidence's sentences cite
        self.assertTrue(all(1 <= d <= 5 for c in first["citations"] for d in c))
        refused = asyncio.run(factshuffle.shuffled(writer, gold, response, cfg["targets"], 42, ("refuse", "", [], [], "prose")))
        self.assertEqual(refused["text"], cfg["targets"]["refusal"])
        listed = asyncio.run(factshuffle.shuffled(None, {**gold, "dataset": "qampari", "claims": [
            {**c, "answer": name} for c, name in zip(gold["claims"], ["Cohen", "Buckley", "Cale", "Wainwright"])]}, response,
            cfg["targets"], 42, ("answer", "", ["1", "4"], [2], "list")))
        self.assertEqual(len(listed["facts"]), 2)
        self.assertTrue(listed["text"].endswith("."))
        self.assertEqual([len(c) for c in listed["citations"]], [2, 2])

    def test_export_takes_the_shuffled_texts_only_from_the_same_targets(self):
        cfg, gold, response = self.setup()
        _, target = self.evidence_target(cfg, gold, response)
        target["chosen_refuses"] = False
        plain = targets.render(export_training.settled(target, "evidence", cfg["targets"]), cfg["targets"], marks=False)
        entries = [(gold["id"], target, "train", "chosen")]
        shuffled = {gold["id"]: {"id": gold["id"], "text": "Something else [2].", "behaviour": "answer", "evidence_text": plain}}
        found = export_training.positives(entries, "evidence-factshuffle", cfg["targets"], 0, shuffled)
        self.assertEqual(found[gold["id"]], ("Something else [2].", "answer"))
        with self.assertRaises(ValueError):                                 # made from another evidence target
            export_training.positives(entries, "evidence-factshuffle", cfg["targets"], 0,
                                      {gold["id"]: {**shuffled[gold["id"]], "evidence_text": "Old text."}})
        with self.assertRaises(ValueError):                                 # missing
            export_training.positives(entries, "evidence-factshuffle", cfg["targets"], 0, {})

    def test_the_report_judges_by_both_measures_and_the_noise(self):
        def pair(t_point, t_span, m_point, m_span):
            return ("a", "b", {"trust": {"point": t_point, "span": t_span}, "unsupported": {"point": m_point, "span": m_span}})
        noise = {"trust": 0.6, "unsupported": 1.0}
        good = pair(+2.0, [0.5, 3.5], -4.0, [-6.0, -2.0])
        self.assertEqual(factshuffle_report.verdict([good, good], noise)[0], "both")
        small = pair(+0.4, [0.1, 0.8], -4.0, [-6.0, -2.0])                  # reliably above 0, but within the training noise
        self.assertEqual(factshuffle_report.verdict([good, small], noise)[0], "minicheck_only")
        self.assertEqual(factshuffle_report.verdict([good, pair(+2.0, [0.5, 3.5], -0.5, [-2.0, +1.0])], noise)[0], "true_only")
        self.assertEqual(factshuffle_report.verdict([pair(0.1, [-1, 1], 0.2, [-1, 1])] * 2, noise)[0], "neither")
        rows = object.__new__(factshuffle_report.Rows)
        rows.index = {"eli5": ["q0", "q1", "q2"]}
        rows.mc = {("x", "eli5"): {"q0": {"support_all_minicheck": 1.0}, "q1": {"support_all_minicheck": 0.0}, "q2": {"support_all_minicheck": None}}}
        self.assertAlmostEqual(rows.unsupported("x", "eli5"), 50.0)
        self.assertAlmostEqual(rows.unsupported("x", "eli5", [3, 1, 0]), 25.0)   # q0 drawn three times
        self.assertAlmostEqual(rows.unsupported("x", "eli5", ids={"q1"}), 100.0)
        self.assertEqual(load_config()["factshuffle_report"]["scope"], ["eli5", "expertqa"])
        self.assertEqual(load_config()["trust"]["rows"]["evidence-factshuffle"]["model"], "outputs_models/sft-evidence-factshuffle/checkpoint-408")

    def test_the_stricter_arm_draws_only_supported_claims(self):
        cfg, gold, response = self.setup()
        writer, target = self.evidence_target(cfg, gold, response)
        plan_of = factshuffle.plan(target, cfg["targets"])
        labels = dict(factshuffle.labelled(gold, response, cfg["targets"]["sources"], "prose"))
        self.assertEqual(labels["Hallelujah came out in 1984."], "insufficient")
        self.assertEqual(labels["Cohen was Canadian."], "2")                 # supported, on no ask-point
        keep = factshuffle.POOLS["supported"][1]
        pool = factshuffle.candidates(gold, response, cfg["targets"]["sources"], "prose", keep)
        self.assertEqual(len(pool), 3)
        seen = set()
        for seed in range(20):
            made = asyncio.run(factshuffle.shuffled(writer, gold, response, cfg["targets"], seed, plan_of, keep))
            self.assertEqual((made["drawn_from"], len(made["facts"])), (3, 2))
            self.assertNotIn("Hallelujah came out in 1984.", made["facts"])
            seen.update(made["drawn_labels"])
        self.assertEqual(seen, {"1", "2"})                                   # the off-topic one is drawn too
        self.assertEqual(factshuffle.names("supported")[:2], ("targets_supportshuffle.jsonl", "targets_supportshuffle_stats.json"))
        summary = factshuffle.summarize([{"id": "r", "dataset": "asqa", "behaviour": "answer", "facts": ["a", "b"], "text": "a b",
                                          "evidence_text": "a b", "drawn_labels": ["1", "2"]}], {"r": ["a"]})
        self.assertEqual((summary["asqa"]["label_1"], summary["asqa"]["label_2"], summary["asqa"]["facts_also_in_evidence"]), (1, 1, 1))
        target["chosen_refuses"] = False
        plain = targets.render(export_training.settled(target, "evidence", cfg["targets"]), cfg["targets"], marks=False)
        entries = [(gold["id"], target, "train", "chosen")]
        drawn = {gold["id"]: {"id": gold["id"], "text": "Cohen was Canadian [3].", "behaviour": "answer", "evidence_text": plain}}
        found = export_training.positives(entries, "evidence-supportshuffle", cfg["targets"], 0, drawn)
        self.assertEqual(found[gold["id"]], ("Cohen was Canadian [3].", "answer"))
        with self.assertRaisesRegex(ValueError, "--pool supported"):
            export_training.positives(entries, "evidence-supportshuffle", cfg["targets"], 0, {})

        def pair(t_point, t_span):
            return ("a", "b", {"trust": {"point": t_point, "span": t_span}, "unsupported": {"point": +5.0, "span": [2.0, 8.0]}})
        noise = {"trust": 2.0, "unsupported": 1.0}
        self.assertEqual(factshuffle_report.verdict([pair(3.0, [1.0, 5.0])] * 2, noise, ("trust",))[0], "trust")   # MiniCheck is only shown
        self.assertEqual(factshuffle_report.verdict([pair(3.0, [1.0, 5.0]), pair(1.5, [0.2, 2.8])], noise, ("trust",))[0], "neither")
        cfg_report = load_config()["supportshuffle_report"]
        self.assertEqual(cfg_report["pairs"][0], ["evidence-plain", "evidence-supportshuffle"])
        self.assertEqual(factshuffle_report.ARMS["supportshuffle"][3], ("trust",))
        self.assertIn("不能读成回答关", factshuffle_report.verdict([pair(3.0, [1.0, 5.0])] * 2, noise, ("trust",),
                                                                factshuffle_report.ARMS["supportshuffle"][5])[1])   # 11-18
        lengths = object.__new__(factshuffle_report.Rows)
        lengths.lengths = {("x", "t0.5-s42", "eli5"): 20.0, ("x", "t0.5-s43", "eli5"): 30.0, ("x", "t0.5-s44", "eli5"): None}
        self.assertEqual(lengths.words("x", "eli5"), 25.0)                   # the mean over the seeds that answered
        self.assertIsNone(lengths.words("x", "asqa"))

    def test_the_redone_arm_draws_the_same_and_cites_as_evidence_cites(self):
        cfg, gold, response = self.setup()
        writer, target = self.evidence_target(cfg, gold, response)
        plan_of = factshuffle.plan(target, cfg["targets"])
        supports = {"Cohen wrote Hallelujah.": [1], "Cohen was Canadian.": [2], "Hallelujah was covered by Buckley.": [3]}
        found = factshuffle.supporting_docs(gold, response, cfg["targets"]["sources"], "prose")
        self.assertEqual({k: v for k, v in found.items() if v}, {factshuffle.normalize(k): v for k, v in supports.items()})
        for seed in range(10):
            at_random = asyncio.run(factshuffle.shuffled(writer, gold, response, cfg["targets"], seed, plan_of, factshuffle.SUPPORTED))
            cited = asyncio.run(factshuffle.shuffled(writer, gold, response, cfg["targets"], seed, plan_of, factshuffle.SUPPORTED, "support"))
            self.assertEqual(cited["facts"], at_random["facts"])          # the stricter arm's draws
            self.assertEqual(cited["citations"], [supports[f] for f in cited["facts"]])   # each sentence cites what supports it
        self.assertEqual(factshuffle.names("supported", "support")[0], "targets_supportcite.jsonl")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            factshuffle.main(["build", "--cite", "support"])             # B redone this way was left out (user, 11-18)
        target["chosen_refuses"] = False
        plain = targets.render(export_training.settled(target, "evidence", cfg["targets"]), cfg["targets"], marks=False)
        entries = [(gold["id"], target, "train", "chosen")]
        with self.assertRaisesRegex(ValueError, "--cite support"):
            export_training.positives(entries, "evidence-supportcite", cfg["targets"], 0, {})
        drawn = {gold["id"]: {"id": gold["id"], "text": "Cohen was Canadian [2].", "behaviour": "answer", "evidence_text": plain}}
        self.assertEqual(export_training.positives(entries, "evidence-supportcite", cfg["targets"], 0, drawn)[gold["id"]][0],
                         "Cohen was Canadian [2].")
        self.assertEqual(load_config()["supportcite_report"]["pairs"][0], ["evidence-plain", "evidence-supportcite"])


class GateVsFilterTest(unittest.TestCase):
    SPLIT = staticmethod(lambda text: [s + ("" if s.endswith(".") else ".") for s in text.split(". ") if s])

    @staticmethod
    def doc(number, support, clear, arbitrated=False):
        return {"doc": number, "support": support, "clear": clear, **({"arbitrated": True} if arbitrated else {})}

    @staticmethod
    def claim(cid, text, source, docs, hits=(1,)):
        """A claim labelled as the gates label it from its per-document verdicts."""
        fact = fact_summary(docs)
        return {"cid": cid, "text": text, "sources": [source], "hits": list(hits), "flipped": False, "fact": fact,
                "label": assign_label(fact["status"], fact["unstable"], bool(hits), False)}

    def test_units_take_the_record_sentence_they_overlap_most(self):
        sentences = ["Paris is big, and it has a river.", "Lyon is small."]
        found = gate_vs_filter.align(["Paris is big.", "It has a river.", "Lyon is small and old.", "Nothing here."], sentences)
        self.assertEqual(found, [(0, 1.0), (0, 1.0), (1, 0.6), (None, 0.0)])
        # the same text twice: a tie goes to the first sentence at or after the previous unit's
        self.assertEqual([at for at, _ in gate_vs_filter.align(["A", "B", "A"], ["A", "B", "A"])], [0, 1, 2])

    def test_what_arbitration_alone_decides(self):
        doc = self.doc
        record = {"behaviour": "answer", "form": "prose", "sentences": [{"idx": i, "text": t, "citations": [1]} for i, t in
                                                                        enumerate(["Arbitrated in.", "Clear.", "Arbitrated out.", "Aside."])],
                  "claims": [self.claim("o0", "Arbitrated in.", 0, [doc(1, True, False, arbitrated=True), doc(2, False, False)]),
                             self.claim("o1", "Clear.", 1, [doc(1, True, True)]),
                             self.claim("o2", "Arbitrated out.", 2, [doc(1, False, False, arbitrated=True)]),
                             self.claim("o3", "Aside.", 3, [doc(1, True, True)], hits=())]}
        self.assertEqual([c["label"] for c in record["claims"]], ["4", "1", "insufficient", "2"])
        self.assertTrue(posthoc.relabels_unchanged(record))
        self.assertEqual(gate_vs_filter.gate_fates(record), ["kept", "kept", "deleted_unsupported", "deleted_background"])
        strict = posthoc.arbitration_read(record, False)
        self.assertEqual(gate_vs_filter.gate_fates(strict), ["deleted_unsupported", "kept", "deleted_unsupported", "deleted_background"])
        self.assertEqual(gate_vs_filter.gate_fates(posthoc.arbitration_read(record, True)),
                         ["kept", "kept", "kept", "deleted_background"])
        self.assertEqual(record["claims"][0]["label"], "4")                       # the record itself is left alone
        alone = {**record, "claims": record["claims"][:1]}
        self.assertEqual(gate_vs_filter.gate_fates(posthoc.arbitration_read(alone, False)), ["refused"] * 4)
        tampered = json.loads(json.dumps(record))
        tampered["claims"][1]["label"] = "4"
        self.assertFalse(posthoc.relabels_unchanged(tampered))

    def test_gold_items_and_the_cited_documents(self):
        hedge = "(uncertain)"
        item = {"question": "Which cities?", "answers": [["Paris", "Paris, France"], ["Lyon"]],
                "docs": [{"answers_found": [1, 0]}, {"answers_found": [0, 0]}, {"answers_found": [0, 0]}]}
        self.assertTrue(gate_vs_filter.in_gold(item, "Which cities? Paris [1]", hedge))
        self.assertTrue(gate_vs_filter.in_gold(item, "Which cities? the Paris (uncertain) [1][2]", hedge))
        self.assertFalse(gate_vs_filter.in_gold(item, "Which cities? Lyon [2]", hedge))       # no document holds it
        self.assertTrue(gate_vs_filter.best_cited(item, "X is Y [2].", [0.1, 0.9, 0.9]))
        self.assertFalse(gate_vs_filter.best_cited(item, "X is Y [1].", [0.1, 0.9, 0.2]))
        self.assertIsNone(gate_vs_filter.best_cited(item, "X is Y.", [0.1, 0.9, 0.2]))

    def test_report_puts_each_unit_in_its_cell(self):
        size, split, cfg = 4, self.SPLIT, load_config()
        hedge, gap, templates = cfg["targets"]["hedge_mark"], posthoc.gap_opening(cfg), cfg["targets"]
        doc = self.doc
        with tempfile.TemporaryDirectory() as root:
            trust, labels, models, scores_dir, out = (os.path.join(root, name) for name in ("trust", "eval", "models", "scores", "out"))
            os.makedirs(labels)
            with open(os.path.join(labels, "labels.jsonl"), "w", encoding="utf-8") as f:
                for dataset in main_table.DATASETS:
                    for n in range(size):
                        f.write(json.dumps({"id": f"trust_score/{dataset}/{n}", "dataset": dataset, "trust_score": {"found": [1, 0]},
                                            "claims": [{"label": "1"}, {"label": "3"}]}) + "\n")
            docs = [{"title": "Lake", "text": "Paris is here.", "answers_found": [1, 0]}]
            records, rows, verdicts = [], {"dpo-evidence": {}, "dpo-evidence+delete": {}}, {}
            for dataset in main_table.DATASETS:
                listed = dataset == "qampari"
                texts = ["Paris", "Lyon"] if listed else ["Paris is here.", "Lyon is there."]
                output = "Paris [1], Lyon [1]." if listed else "Paris is here [1]. Lyon is there [1]."
                for n in range(size):
                    q = f"trust_score/{dataset}/{n}"
                    record = {"id": q, "dataset": dataset, "output": output, "behaviour": "answer", "form": "list" if listed else "prose",
                              "sentences": [{"idx": i, "text": t, "citations": [1]} for i, t in enumerate(texts)],
                              "claims": [self.claim("o0", "Paris is one.", 0, [doc(1, True, True)]),     # Lyon: arbitration said no
                                         self.claim("o1", "Lyon is one.", 1, [doc(1, False, False, arbitrated=True)])]}
                    records.append(record)
                    item = {"eval_id": q, "question": "Which one?", "answers": [["Paris"], ["Lyon"]], "docs": docs, "output": output}
                    rows["dpo-evidence"].setdefault(dataset, []).append(item)
                    kept, counts = posthoc.verify(record, marks=False)
                    rows["dpo-evidence+delete"].setdefault(dataset, []).append({**item, "output": posthoc.verified_text(record, kept, counts, templates)})
                    for _, passage, claim in posthoc.risk_pairs(item, posthoc._sentences(item, dataset, split, gap), hedge):
                        verdicts[trust_score.true_key(passage, claim)] = int("Paris" in claim)
                # TRUE keeps Lyon in the odd answers only
                verifier_sweep.write_scores(verifier_sweep.score_path(scores_dir, "true", "dpo-evidence", dataset),
                                            [(f"trust_score/{dataset}/{n}", 2, 1) for n in range(size)],
                                            [x for n in range(size) for x in (0.9, 0.8 if n % 2 else 0.1)])
            for name, by_set in rows.items():
                for dataset, items in by_set.items():
                    path = os.path.join(trust, name, "t0.5-s42", f"{dataset}.json")
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump({"data": items, "config": {}}, f)
            os.makedirs(os.path.join(trust, "minicheck_cache", "Bespoke-MiniCheck-7B"))
            with open(os.path.join(trust, "minicheck_cache", "Bespoke-MiniCheck-7B", "a.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps({"k": k, "v": v}) + "\n" for k, v in verdicts.items())
            os.makedirs(os.path.join(models, "dpo-evidence", "t0.5-s42"))
            with open(os.path.join(models, "dpo-evidence", "t0.5-s42", "outputs.jsonl"), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(record) + "\n" for record in records)
            argv = ["report", "--trust", trust, "--labels", models, "--eval-labels", labels, "--scores-dir", scores_dir, "--out-dir", out,
                    "--set", f"minicheck.model={os.path.join(root, 'Bespoke-MiniCheck-7B')}", "--set", "posthoc.compare.ours=[dpo-evidence+gated]"]
            with contextlib.redirect_stdout(io.StringIO()) as printed, contextlib.redirect_stderr(io.StringIO()) as err:
                code = gate_vs_filter.main(argv, split=split)
            self.assertEqual(code, 0, printed.getvalue() + err.getvalue())
            with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
                found = json.load(f)["starts"]["dpo-evidence"]
            prose, listed = found["长答案三集"], found["qampari"]
            self.assertEqual(prose["cells"], {"both": 12, "gate_only": 0, "true_only": 6, "neither": 6, "rewritten": 0, "unaligned": 0})
            self.assertEqual(prose["alignment"]["whole"], 24)
            self.assertEqual((prose["both"]["minicheck_supported"]["share"], prose["true_only"]["minicheck_supported"]["share"]), (100.0, 0.0))
            self.assertEqual(prose["true_only"]["best_cited"]["share"], 100.0)
            # the gate deleted Lyon as unsupported, by arbitration alone: read as support, it stays
            self.assertEqual(prose["true_only"]["reasons"]["deleted_unsupported"], {"n": 6, "lenient_kept": 6})
            self.assertEqual((listed["both"]["gold"]["share"], listed["true_only"]["gold"]["share"], listed["true_only"]["n"]), (100.0, 0.0, 2))
            self.assertIsNone(prose["both"]["gold"]["share"])
            with open(os.path.join(out, "units.jsonl"), encoding="utf-8") as f:
                self.assertEqual(sum(1 for _ in f), 32)
            self.assertIn("只 TRUE 留", printed.getvalue())
            # a gate row that does not read as the record verified: the report stops
            path = os.path.join(trust, "dpo-evidence+delete", "t0.5-s42", "asqa.json")
            with open(path, encoding="utf-8") as f:
                content = json.load(f)
            content["data"][0]["output"] = "Something else [1]."
            with open(path, "w", encoding="utf-8") as f:
                json.dump(content, f)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(gate_vs_filter.main(argv, split=split), 1)
            self.assertIn("重算的不一样", err.getvalue())


class SelectPrefetchTest(unittest.TestCase):
    def test_one_writes_into_a_folder_it_makes(self):
        """`one` makes the output folder itself (12-01: a missing folder lost the generation after the model loaded)."""
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        checkpoint = os.path.join(root, "ckpt")
        os.makedirs(checkpoint)
        with open(os.path.join(checkpoint, "config.json"), "w") as f:
            json.dump({"eos_token_id": 9}, f)
        data = os.path.join(root, "test.jsonl")
        with open(data, "w") as f:
            f.write(json.dumps({"id": "r1", "dataset": "asqa", "question": "Q?", "behaviour": "answer",
                                "messages": [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A."}]}) + "\n")

        class Tokenizer:
            bos_token_id = 0
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]["content"]
            def __call__(self, text):
                return {"input_ids": [0, 1, 2]}

        class LLM:
            def __init__(self, *args, **kwargs):
                pass
            def get_tokenizer(self):
                return Tokenizer()
            def generate(self, prompts, params, use_tqdm=True):
                one = types.SimpleNamespace(text="A [1].", finish_reason="stop", token_ids=[5, 6])
                return [types.SimpleNamespace(outputs=[one], prompt_token_ids=[0, 1, 2]) for _ in prompts]

        class SamplingParams:
            def __init__(self, **kwargs):
                self.stop_token_ids = kwargs.get("stop_token_ids", [])

        fake = types.SimpleNamespace(LLM=LLM, SamplingParams=SamplingParams, __version__="stub")
        out_base = os.path.join(root, "not", "there", "model")
        with mock.patch.dict(sys.modules, {"vllm": fake}), contextlib.redirect_stdout(io.StringIO()):
            select_checkpoint.generate_one(checkpoint, data, out_base, load_config())
        with open(out_base + ".jsonl", encoding="utf-8") as f:
            self.assertEqual(json.loads(f.readline())["output"], "A [1].")
        self.assertTrue(os.path.exists(out_base + ".json"))

    def test_prefetch_reads_only_the_weight_files(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        for name, size in (("model-00001-of-00002.safetensors", 1000), ("model-00002-of-00002.safetensors", 10),
                           ("optimizer.pt", 5000)):
            with open(os.path.join(folder, name), "wb") as f:
                f.write(b"x" * size)
        self.assertEqual(select_checkpoint.prefetch(folder, chunk=64), 1010)
        import threading
        stopped = threading.Event()
        stopped.set()
        self.assertEqual(select_checkpoint.prefetch(folder, stopped), 0)


class ContrastDevTest(unittest.TestCase):
    """scripts/evaluation/contrast_dev.py: minimal pairs of the contrast validation split."""

    def test_pairs_and_items(self):
        refusal = "I apologize, but I couldn't find an answer to your question in the search results."
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        plan = [{"id": "a#none", "source": "a", "kind": "none", "dataset": "asqa", "removed": ["p0"]},
                {"id": "b#none", "source": "b", "kind": "none", "dataset": "asqa", "removed": ["p0"]},
                {"id": "q#part", "source": "q", "kind": "part", "dataset": "qampari", "removed": ["p1"]}]
        targets = [{"id": "q", "pool": [{"pid": "p0", "text": "Heat"}, {"pid": "p1", "text": "Ronin"}]},
                   {"id": "a", "pool": [{"pid": "p0", "text": "X."}]}, {"id": "b", "pool": [{"pid": "p0", "text": "Y."}]}]
        gen = [{"id": "a", "target_behaviour": "answer", "output": "X [1]. Z (uncertain) [2]."},
               {"id": "a#none", "target_behaviour": "refuse", "output": refusal},
               {"id": "b", "target_behaviour": "answer", "output": "Y [1]."},
               {"id": "b#none", "target_behaviour": "refuse", "output": "Y [2]."},
               {"id": "c", "target_behaviour": "refuse", "output": refusal},
               {"id": "q", "target_behaviour": "answer", "output": "Heat [1], Ronin (uncertain) [2]"},
               {"id": "q#part", "target_behaviour": "answer", "output": "Heat [1]"}]
        for name, rows in (("plan.jsonl", plan), ("targets.jsonl", targets), ("gen.jsonl", gen)):
            with open(os.path.join(root, name), "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
        out = os.path.join(root, "out")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(contrast_dev.main(["report", f"m={root}/gen.jsonl", "--contrast-dir", root, "--run", root,
                                                "--out-dir", out]), 0)
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            found = json.load(f)["rows"]["m"]
        self.assertEqual(found["false_refusal"], 0.0)                       # a, b, q answered
        self.assertEqual(found["natural_refusal"], 100.0)                   # c refused
        self.assertEqual(found["none"]["original_refusal"], 0.0)
        self.assertEqual(found["none"]["variant_refusal"], 50.0)            # a#none refused, b#none did not
        self.assertEqual((found["none"]["answer_to_refuse"], found["none"]["answer_both"]), (1, 1))
        self.assertEqual(found["J"], 50.0)
        self.assertEqual(found["qampari_part"]["removed"], {"items": 1, "written_original": 100.0, "written_variant": 0.0})
        self.assertEqual(found["qampari_part"]["kept"]["written_variant"], 100.0)
        self.assertAlmostEqual(found["marked_share"], 100 * 2 / 3)          # a and q carry the mark
        self.assertEqual(contrast_dev.answer_items("Heat (uncertain) [1], The Thing [2]", "(uncertain)"), {"heat", "thing"})
        # a second model that refuses b#none too: J higher by 50, the false refusals the same
        other = [dict(r, output=refusal) if r["id"] == "b#none" else r for r in gen]
        with open(os.path.join(root, "other.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in other)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(contrast_dev.main(["report", f"m={root}/gen.jsonl", f"o={root}/other.jsonl", "--compare", "o:m",
                                                "--contrast-dir", root, "--run", root, "--out-dir", out, "--resamples", "50"]), 0)
        with open(os.path.join(out, "report.json"), encoding="utf-8") as f:
            pair = json.load(f)["comparisons"][0]
        self.assertEqual((pair["ours"], pair["theirs"]), ("o", "m"))
        self.assertEqual(pair["J"]["point"], 50.0)
        self.assertEqual(pair["false_refusal"]["point"], 0.0)
        self.assertLessEqual(pair["J"]["span"][0], pair["J"]["span"][1])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(contrast_dev.main(["report", f"m={root}/gen.jsonl", "--compare", "m:x", "--contrast-dir", root,
                                                "--run", root, "--out-dir", out]), 1)


class ContrastReportTest(unittest.TestCase):
    """scripts/evaluation/contrast_report.py: the lines of stage one (plan 11-28) as code."""

    def test_the_rise_is_a_difference_in_differences(self):
        def table(values):
            return {row: {"asqa": {f"q{i}": {"refused": v} for i, v in enumerate(vals)}} for row, vals in values.items()}
        probe = table({"ours": [100, 100, 0, 100], "align": [100, 0, 0, 100]})
        original = table({"ours": [0, 0, 0, 100], "align": [0, 0, 0, 100]})
        del original["align"]["asqa"]["q3"]                         # align did not answer it there: left out for both
        found = contrast_report.rise_spans(probe, original, "ours", "align", {"asqa": ["q0", "q1", "q2", "q3"]}, 50, 0)
        self.assertEqual(found["questions"], {"asqa": 3})
        self.assertAlmostEqual(found["point"], 100 * 2 / 3 - 100 * 1 / 3)
        self.assertLessEqual(found["span"][0], found["point"])

    def test_the_gate_cost_compares_drops(self):
        def rows(answers):
            return {"asqa": {f"q{i}": {"answered": a, "ac": 0.5, "support": None, "support_all": None,
                                       "support_minicheck": None, "support_all_minicheck": None}
                             for i, a in enumerate(answers)}}
        figures = {"ours": rows([1, 1, 1, 1]), "ours+gated": rows([1, 1, 1, 0]),
                   "evidence": rows([1, 1, 1, 1]), "evidence+gated": rows([1, 0, 0, 0])}
        partial = {"asqa": ["q0", "q1", "q2", "q3"]}
        found = contrast_report.gate_cost_spans(figures, "ours", "evidence", "+gated", partial, ["asqa"], [{"asqa": [0, 1, 2, 3]}])
        self.assertAlmostEqual(found["point"], -25 - (-75))

    @staticmethod
    def entry(point, low, high):
        return {"point": point, "span": [low, high]}

    def results_of(self, overrides=None):
        """One training's figures that pass every line, with `overrides` {key: entry} applied to both trainings."""
        e = self.entry
        good_probe = {"rise_vs_align": e(5, 1, 9), "p1_refused_vs_align": e(5, 1, 9), "p2_written_vs_evidence": e(-5, -9, -1),
                      "p2_written_vs_align": e(-5, -9, -1), "p2_completeness_vs_evidence": e(-1.9, -4, 1)}
        good_trust = {"vs_evidence": e(0, -1.5, 1), "vs_align": e(2, 0.5, 3), "vs_b192_generated": e(1, -0.5, 2),
                      "vs_b192_stripped": e(1, 0.2, 2)}
        prose, qampari = (name for name, _ in posthoc.SCOPES)
        good_partial = {prose: {"answered_vs_evidence": e(-5, -8, -2), "answered_vs_align": e(1, -2, 4),
                                "coverage_vs_evidence": e(-2, -4, 0), "gate_cost": e(3, 1, 5)},
                        qampari: {"answered_vs_evidence": e(-8, -11, -5), "answered_vs_align": e(0, -3, 3),
                                  "coverage_vs_evidence": e(0, -2, 2)}}
        overrides = overrides or {}
        probe = {m: [{**good_probe, **overrides.get(("probe", m), {})} for _ in range(2)] for m, _ in contrast_report.METHODS}
        natural = {m: [overrides.get(("natural", m), e(-0.05, -0.09, -0.01)) for _ in range(2)] for m, _ in contrast_report.METHODS}
        trust = {m: [{**good_trust, **overrides.get(("trust", m), {})} for _ in range(2)] for m, _ in contrast_report.METHODS}
        partial = {scope: {m: [{**good_partial[scope], **overrides.get(("partial", m, scope), {})} for _ in range(2)]
                           for m, _ in contrast_report.METHODS} for scope in good_partial}
        settings = load_config()["contrast_report"]
        return {m: contrast_report.line_results(settings, probe, natural, trust, partial, m) for m, _ in contrast_report.METHODS}

    def test_the_lines_at_their_edges(self):
        results = self.results_of()
        self.assertTrue(all(results["full"][line]["pass"] for line in contrast_report.DECIDING))
        self.assertFalse(results["full"]["H2_b192"]["pass"])           # generated lower bound below 0: "level with" only
        self.assertTrue(results["full"]["H5"]["pass"])
        self.assertEqual(contrast_report.decide(results)[:2], ("full", []))
        e = self.entry
        prose = posthoc.SCOPES[0][0]
        for overrides, line in (({("probe", "full"): {"rise_vs_align": e(5, -0.1, 9)}}, "H1a"),
                                ({("probe", "full"): {"p1_refused_vs_align": e(5, 0, 9)}}, "H1a"),
                                ({("probe", "full"): {"p2_written_vs_align": e(-5, -9, 0)}}, "H1b"),
                                ({("probe", "full"): {"p2_completeness_vs_evidence": e(-2.1, -4, 0)}}, "H1b"),
                                ({("natural", "full"): e(-0.05, -0.09, 0.001)}, "H1c"),
                                ({("trust", "full"): {"vs_evidence": e(0, -1.6, 1)}}, "H2"),
                                ({("partial", "full", prose): {"answered_vs_evidence": e(-5.1, -8, -2)}}, "H3"),
                                ({("partial", "full", prose): {"answered_vs_align": e(-0.1, -3, 3)}}, "H3")):
            found = self.results_of(overrides)
            self.assertFalse(found["full"][line]["pass"], (overrides, line))
            self.assertEqual(contrast_report.decide(found)[0], "sft")    # the SFT alone still passes: it is the method

    def test_what_follows_a_failure(self):
        e = self.entry
        both = {("probe", m): {"p2_written_vs_evidence": e(1, -2, 4)} for m in ("full", "sft")}
        method, failed, follow = contrast_report.decide(self.results_of(both))
        self.assertIsNone(method)
        self.assertEqual(failed, ["H1b"])
        self.assertIn("调一轮", follow)                                   # H1a passed, only H1b failed
        worse = {**both, ("natural", "full"): e(0.1, 0.05, 0.2), ("natural", "sft"): e(0.1, 0.05, 0.2)}
        method, failed, follow = contrast_report.decide(self.results_of(worse))
        self.assertEqual(failed, ["H1b", "H1c"])
        self.assertNotIn("调一轮", follow)
        self.assertIn("诊断", follow)
        no_gate = self.results_of({("partial", "full", posthoc.SCOPES[0][0]): {"gate_cost": None}})
        self.assertIsNone(no_gate["full"]["H5"]["pass"])                 # not worked out, rather than failed

    def test_every_seed_names_its_rows(self):
        self.assertEqual(contrast_report.check_seeds(load_config()["contrast_report"]["seeds"]), [])
        self.assertTrue(contrast_report.check_seeds([{"full": "a", "sft": "b", "evidence": "c"}]))


class ContrastTest(unittest.TestCase):
    """scripts/train/contrast.py: the evidence-contrast variants, their records, the mix and the paired preference data."""

    @staticmethod
    def doc(number, support, clear=None):
        return {"doc": number, "support": support, "clear": support if clear is None else clear,
                "scores": {"t5_true": {"entail": 0.9 if support else 0.1, "contradiction": None}}}

    @staticmethod
    def claim(cid, text, docs, hits=(0,), **more):
        fact = fact_summary(docs)
        return {"cid": cid, "text": text, "hits": list(hits), "flipped": False, "variant_hits": [], "fact": fact,
                "label": assign_label(fact["status"], fact["unstable"], bool(hits), False), **more}

    @staticmethod
    def prompt(question, docs):
        body = "\n".join(f"Document [{d['idx']}](Title: {d['title']}): {d['text']}" for d in docs)
        return f"Answer with citations.\n\nQuestion: {question}\n\n{body}\n\nAnswer:"

    def fact(self, pid, text, docs, origins, level="1"):
        return {"pid": pid, "text": text, "level": level, "final": level, "hits": [0], "docs": docs, "origins": origins}

    def test_part_choice_takes_a_fact_whose_documents_can_go(self):
        facts = [self.fact("p0", "A.", [1], ["g0"]), self.fact("p1", "B.", [1, 2], ["g1"]), self.fact("p2", "C.", [2], ["g2"])]
        # p0 can go (p1, p2 keep document 2); p1 can go only with both documents, which leaves nothing; p2 can go
        found = {contrast.part_choice(f"r{n}", facts)[0]["pid"] for n in range(40)}
        self.assertEqual(found, {"p0", "p2"})
        fact, slots, removed = contrast.part_choice("r1", [facts[0], facts[2]])
        self.assertEqual(len(slots), 1)
        self.assertEqual(removed, [fact["pid"]])
        self.assertIsNone(contrast.part_choice("r1", [facts[1], self.fact("p3", "D.", [1, 2], ["g3"])]))
        # the choice is a hash of the record id, the same every time
        self.assertEqual(contrast.part_choice("r7", facts), contrast.part_choice("r7", facts))

    def test_plan_of_a_record(self):
        gold = {"dataset": "asqa", "docs": [{"idx": i, "title": f"T{i}", "text": f"text {i}"} for i in (1, 2, 3)],
                "claims": [self.claim("g0", "A.", [self.doc(1, True)]), self.claim("g1", "B.", [self.doc(2, True)]),
                           self.claim("g2", "Off.", [self.doc(3, True)], hits=())]}
        response = {"chosen": {"claims": [self.claim("c0", "A again.", [self.doc(3, True, clear=False)])]}}
        target = {"dataset": "asqa", "question": "Q?", "behaviour": "answer",
                  "pool": [self.fact("p0", "A.", [1, 3], ["g0", "c0"]), self.fact("p1", "B.", [2], ["g1"])]}
        entries = {e["kind"]: e for e in contrast.plan_record("r1", target, gold, response, ["gold", "chosen"])}
        # none: every document a writable claim stands on (g2 is off the question: its document 3 counts only because c0 needs it)
        self.assertEqual(entries["none"]["slots"], [1, 2, 3])
        self.assertEqual(entries["none"]["removed"], ["p0", "p1"])
        self.assertIn(entries["part"]["chosen"], ("p0", "p1"))
        self.assertEqual(entries["part"]["removed"], [entries["part"]["chosen"]])
        self.assertEqual(len(entries["none"]["doc_keys"]), 3)
        self.assertEqual(contrast.plan_record("r1", {**target, "behaviour": "refuse"}, gold, response, ["gold"]), [])

    def test_none_variants_match_the_refusal_share(self):
        n = contrast.none_needed(100, 30, 20, 0.45)
        self.assertAlmostEqual((30 + n) / (100 + 20 + n), 0.45, places=2)
        self.assertEqual(contrast.none_needed(100, 60, 0, 0.45), 0)        # already refuses more often

    def test_screening_follows_the_fact_gate(self):
        self.assertTrue(contrast.clean({"a": {"entail": False, "contradiction": None},
                                        "b": {"entail": False, "contradiction": 0.4}}, 0.5))
        self.assertFalse(contrast.clean({"a": {"entail": True, "contradiction": None},
                                         "b": {"entail": False, "contradiction": 0.0}}, 0.5))   # Qwen would arbitrate
        self.assertFalse(contrast.clean({"a": {"entail": False, "contradiction": None},
                                         "b": {"entail": False, "contradiction": 0.5}}, 0.5))   # Qwen would check a clash
        self.assertTrue(contrast.names_an_item("The film Heat (1995) stars Pacino.", {"heat"}))
        self.assertFalse(contrast.names_an_item("The heatwave of 1995.", {"heat"}))

    def test_screening_takes_candidates_in_order(self):
        class StubNLI:
            async def score(self, premise, hypothesis):
                says = hypothesis.rstrip(".").lower() in premise.lower()
                return {"t5_true": {"entail": says, "score": 0.9 if says else 0.1, "contradiction": None},
                        "deberta": {"entail": says, "score": 0.9 if says else 0.1,
                                    "contradiction": 0.8 if "never" in premise else 0.0}}

        gold = {"dataset": "qampari", "claims": [self.claim("g0", "Heat stars Pacino.", [self.doc(1, True)], answer="Heat")]}
        response = {"chosen": {"claims": [self.claim("c0", "Ronin is a film.", [self.doc(2, True)])]}}
        pool = {"a": {"title": "Ronin", "text": "Ronin is a film by Frankenheimer."},     # supports c0
                "b": {"title": "Heat", "text": "A crime film."},                           # names a list item
                "c": {"title": "Old", "text": "Pacino was never in it."},                  # DeBERTa reads a clash
                "d": {"title": "Same", "text": "Already in the documents."},
                "e": {"title": "Fine", "text": "Nothing to do with it."},
                "f": {"title": "Also", "text": "Unrelated too."}}
        entry = {"id": "r#none", "slots": [1, 2], "doc_keys": ["d"]}
        row = asyncio.run(contrast.screen_one(entry, gold, response, pool, list("abcdef"), StubNLI(), 0.5))
        self.assertEqual(row["status"], "ok")
        self.assertEqual([(d["slot"], d["pid"]) for d in row["distractors"]], [(1, "e"), (2, "f")])
        self.assertEqual(row["rejected"], {"nli": 2, "names_an_item": 1})
        self.assertEqual(set(row["distractors"][0]["scores"]), {"gold", "chosen"})
        short = asyncio.run(contrast.screen_one({**entry, "slots": [1, 2, 3]}, gold, response, pool, list("abcdef"),
                                                StubNLI(), 0.5))
        self.assertEqual(short["status"], "short")

        class StagedNLI(StubNLI):
            """Asked per model: the second model sees only what the first let through."""
            def __init__(self):
                self.asked = collections.Counter()

            async def score_with(self, names, premise, hypothesis):
                self.asked.update(names)
                found = await self.score(premise, hypothesis)
                return {name: found[name] for name in names}

        staged = StagedNLI()
        row2 = asyncio.run(contrast.screen_one(entry, gold, response, pool, list("abcdef"), staged, 0.5,
                                               (["deberta"], ["t5_true"])))
        self.assertEqual(row2["distractors"], row["distractors"])              # the same outcome, both models' scores kept
        self.assertEqual(row2["rejected"], {"nli_stage1": 2, "names_an_item": 1})
        self.assertEqual(staged.asked["deberta"], 4 * 2)                       # a, c, e, f: two claims each
        self.assertEqual(staged.asked["t5_true"], 2 * 2)                       # only e and f got that far

    def test_variant_records_and_their_invariants(self):
        gold = {"id": "r1", "dataset": "asqa", "question": "Q?", "ask_points": ["Q?"], "evidence_key": "old",
                "docs": [{"idx": i, "title": f"T{i}", "text": f"text {i}"} for i in (1, 2, 3)],
                "claims": [self.claim("g0", "A.", [self.doc(1, True), self.doc(2, False)]),
                           self.claim("g1", "B.", [self.doc(2, True), self.doc(3, True, clear=False)])]}
        response = {"id": "r1", "ask_points": ["Q?"],
                    "chosen": {"claims": [self.claim("c0", "A.", [self.doc(1, True)])]},
                    "rejected": {"claims": [self.claim("x0", "Z.", [self.doc(1, True)])]}}
        entry = {"id": "r1#part", "source": "r1", "kind": "part", "slots": [1], "removed": ["p0"]}
        scores = {"t5_true": {"entail": 0.02, "contradiction": None}}
        screened = {"distractors": [{"slot": 1, "pid": "k9", "title": "Other", "text": "unrelated",
                                     "scores": {"gold": {"g0": scores, "g1": scores}, "chosen": {"c0": scores}}}]}
        record, answer = contrast.variant_records(entry, screened, gold, response)
        self.assertEqual(record["id"], "r1#part")
        self.assertEqual(record["docs"][0], {"idx": 1, "title": "Other", "text": "unrelated"})
        self.assertEqual(record["docs"][1:], gold["docs"][1:])
        self.assertNotEqual(record["evidence_key"], "old")
        self.assertEqual([c["label"] for c in record["claims"]], ["insufficient", "1"])
        self.assertEqual(answer["chosen"]["claims"][0]["label"], "insufficient")
        self.assertEqual(answer["rejected"]["claims"][0]["label"], "insufficient")   # its verdict on the slot is dropped
        self.assertEqual(gold["claims"][0]["label"], "1")                             # the original is left alone
        original = {"pool": [{"pid": "p0", "origins": ["g0", "c0"]}, {"pid": "p1", "origins": ["g1"]}]}
        contrast.check_variant(entry, record, answer, original)
        broken = json.loads(json.dumps(record))
        broken["claims"][1]["fact"]["docs"][0] = {"doc": 1, "support": True, "clear": True}
        with self.assertRaises(AssertionError):
            contrast.check_variant(entry, broken, answer, original)
        with self.assertRaises(AssertionError):                                       # g1 can still be written
            contrast.check_variant({**entry, "kind": "none"}, record, answer, original)

    def test_documents_are_replaced_in_place(self):
        docs = [{"idx": i, "title": t, "text": x} for i, t, x in ((1, "Mayflower (ship)", "A ship."), (2, "B", "Two."),
                                                                  (3, "C", "Three."))]
        prompt = self.prompt("Q?", docs)
        new = [docs[0], {"idx": 2, "title": "Other (film)", "text": "A film."}, docs[2]]
        out = contrast.variant_prompt(prompt, new)
        self.assertEqual(out, self.prompt("Q?", new))
        self.assertEqual(contrast.variant_prompt(prompt, docs), prompt)
        with self.assertRaises(ValueError):
            contrast.variant_prompt(prompt, docs[:2])

    def test_groups_are_shared_out_and_halved(self):
        self.assertEqual(contrast.quotas(10, {"a": 5, "b": 3, "c": 2}), {"a": 5, "b": 3, "c": 2})
        self.assertEqual(sum(contrast.quotas(7, {"a": 1, "b": 1, "c": 1}).values()), 7)
        variants = {f"a{n}#none": ("asqa", "none") for n in range(10)}
        variants.update({f"a{n}#part": ("asqa", "part") for n in range(2)})
        variants.update({f"q{n}#none": ("qampari", "none") for n in range(4)})
        variants.update({f"q{n}#part": ("qampari", "part") for n in range(4)})
        picked = contrast.pick_groups(variants, 10)
        kinds = collections.Counter(variants[v] for v in picked)
        self.assertEqual(sum(kinds.values()), 10)
        self.assertEqual(kinds[("asqa", "part")], 2)                 # short of part: none fills in
        self.assertEqual(kinds[("asqa", "none")] + kinds[("asqa", "part")], 6)
        self.assertEqual(kinds[("qampari", "none")], kinds[("qampari", "part")])
        self.assertEqual(picked, contrast.pick_groups(dict(reversed(list(variants.items()))), 10))

    def test_a_cut_off_line_is_dropped_before_appending(self):
        folder = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, folder)
        path = os.path.join(folder, "screened.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"id": "a"}\n{"id": "b"}\n{"id": "c", "dis')
        self.assertEqual([r["id"] for r in contrast._jsonl(path)], ["a", "b"])     # read as it is
        contrast.cut_partial_line(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write('{"id": "c"}\n')
        self.assertEqual([r["id"] for r in contrast._jsonl(path)], ["a", "b", "c"])
        with open(path, "a", encoding="utf-8") as f:
            f.write('broken\n{"id": "d"}\n')
        with self.assertRaises(ValueError):                                          # a bad line inside is an error
            contrast._jsonl(path)

    def test_verdicts_of_the_checks(self):
        self.assertEqual(contrast.verdict_of({"kind": "none"}, {"behaviour": "refuse"}, False), (True, "ok"))
        self.assertEqual(contrast.verdict_of({"kind": "none"}, {"behaviour": "answer"}, False), (False, "none_not_refused"))
        self.assertEqual(contrast.verdict_of({"kind": "part"}, {"behaviour": "refuse"}, False), (False, "part_refused"))
        self.assertEqual(contrast.verdict_of({"kind": "part"}, {"behaviour": "answer"}, True), (False, "part_still_said"))
        self.assertEqual(contrast.verdict_of({"kind": "part"}, {"behaviour": "partial"}, False), (True, "ok"))

    def test_plan_build_and_export_end_to_end(self):
        root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, root)
        run, train, dpo, out = (os.path.join(root, name) for name in ("run", "train", "dpo", "out"))
        cfg = load_config()
        cfg["contrast"].update(run=run, train_dir=train, dpo_dir=dpo, out_dir=out, dpo_groups=2, dpo_test_groups=0)
        labels, responses, targets, sft = [], [], [], []
        for n, facts in enumerate(([("A.", 1), ("B.", 2)], [("C.", 1)], [])):
            rid = f"set/train/{n}"
            docs = [{"idx": i, "title": f"T{n}{i}", "text": f"text {n} {i}"} for i in (1, 2, 3)]
            claims = [self.claim(f"g{k}", text, [self.doc(d, True)]) for k, (text, d) in enumerate(facts)]
            labels.append({"id": rid, "dataset": "asqa", "question": f"Q{n}?", "ask_points": [f"Q{n}?"], "variants": [],
                           "docs": docs, "claims": claims, "evidence_key": f"k{n}"})
            responses.append({"id": rid, "dataset": "asqa", "question": f"Q{n}?", "ask_points": [f"Q{n}?"],
                              "chosen": {"text": "x", "refusal": False, "claims": []}, "rejected": {"claims": []}})
            pool = [self.fact(f"p{k}", text, [d], [f"g{k}"]) for k, (text, d) in enumerate(facts)]
            behaviour = "answer" if facts else "refuse"
            targets.append({"id": rid, "dataset": "asqa", "question": f"Q{n}?", "pool": pool, "behaviour": behaviour,
                            "readings": []})
            sft.append({"messages": [{"role": "user", "content": self.prompt(f"Q{n}?", docs)},
                                     {"role": "assistant", "content": " ".join(t for t, _ in facts) or "REFUSE"}],
                        "id": rid, "dataset": "asqa", "question": f"Q{n}?", "dataset_refuses": False, "behaviour": behaviour})
        for name, rows in (("labels", labels), ("responses", responses), ("targets", targets)):
            os.makedirs(run, exist_ok=True)
            contrast._write_jsonl(os.path.join(run, f"{name}.jsonl"), rows)
        os.makedirs(os.path.join(train, "evidence", "sft"))
        contrast._write_jsonl(os.path.join(train, "evidence", "sft", "train.jsonl"), sft)
        contrast._write_jsonl(os.path.join(train, "evidence", "sft", "test.jsonl"), [])
        counts = {"answer": 2, "refuse": 1}
        contrast._write_json(os.path.join(train, "evidence", "export_stats.json"), {
            "run": run, "test_fraction": 0.0, "left_out": {}, "train": {"all": {}, "asqa": {"behaviour": counts, "records": 3}},
            "test": {"all": {}}})
        os.makedirs(os.path.join(train, "align"))
        contrast._write_json(os.path.join(train, "align", "export_stats.json"), {
            "train": {"all": {}, "asqa": {"behaviour": {"answer": 1, "refuse": 2}, "records": 3}}, "test": {"all": {}}})

        def rendered(target, cfg_targets, marks=True):
            return "REFUSE" if target["behaviour"] == "refuse" else " ".join(
                f["text"] for f in target["pool"] if f.get("final"))

        args = types.SimpleNamespace(force=False, jsonl_only=True)
        with mock.patch.object(contrast, "settled", lambda target, rule, cfg_targets: json.loads(json.dumps(target))), \
                mock.patch.object(contrast, "render", rendered), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(contrast.plan(args, cfg), 0)
            entries = {e["id"]: e for e in contrast._jsonl(os.path.join(out, "plan.jsonl"))}
            self.assertEqual(sorted(entries), ["set/train/0#none", "set/train/0#part", "set/train/1#none"])
            pool = {row["pid"]: row for row in contrast._jsonl(os.path.join(out, "pool.jsonl"))}
            self.assertEqual(len(pool), 9)
            scores = {"t5_true": {"entail": 0.01, "contradiction": None}}
            screened = []
            for vid, entry in entries.items():
                n = int(vid.split("/")[-1][0])
                outsiders = [pid for pid, doc in pool.items() if f"Q{n}?".lower().rstrip("?") not in
                             " ".join(doc["questions"])]
                screened.append({"id": vid, "status": "ok", "tried": 1, "rejected": {}, "distractors": [
                    {"slot": slot, "pid": pid, "title": pool[pid]["title"], "text": pool[pid]["text"],
                     "scores": {"gold": {c["cid"]: scores for c in labels[n]["claims"]}, "chosen": {}}}
                    for slot, pid in zip(entry["slots"], sorted(outsiders))]})
            contrast._write_jsonl(os.path.join(out, "screened.jsonl"), screened)
            self.assertEqual(contrast.build(args, cfg), 0)
            built = contrast.read_records(os.path.join(out, "variants", "labels.jsonl"))
            self.assertEqual(sorted(built), sorted(entries))
            self.assertTrue(all(c["label"] == "insufficient" for c in built["set/train/1#none"]["claims"]))
            variant_targets = []
            for vid, record in built.items():
                part = vid.endswith("part")
                kept = [{**f, "final": f["final"] if part and f["pid"] not in entries[vid]["removed"] else None}
                        for f in targets[0 if vid.startswith("set/train/0") else 1]["pool"]]
                variant_targets.append({"id": vid, "dataset": "asqa", "question": record["question"], "pool": kept,
                                        "behaviour": "answer" if part else "refuse", "readings": []})
            contrast._write_jsonl(os.path.join(out, "variants", "targets.jsonl"), variant_targets)
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(contrast.build(args, cfg), 1)                   # would no longer match the targets
            contrast._write_jsonl(os.path.join(out, "verified.jsonl"),
                                  [{"id": vid, "keep": True, "reason": "ok"} for vid in entries])
            self.assertEqual(contrast.export(args, cfg), 0)
        rows = contrast._jsonl(os.path.join(train, "evidence-contrast", "sft", "train.jsonl"))
        variant_rows = [row for row in rows if "contrast" in row]
        # the part variant is always in; none variants until the refusals reach align's share (2 of 3)
        self.assertEqual(sorted(row["contrast"] for row in variant_rows), ["none", "none", "part"])
        refusals = sum(row["behaviour"] == "refuse" for row in rows)
        self.assertEqual((refusals, len(rows)), (3, 6))
        part = next(row for row in variant_rows if row["contrast"] == "part")
        self.assertNotEqual(part["messages"][0]["content"], sft[0]["messages"][0]["content"])
        self.assertEqual(parse_prompt(part["messages"][0]["content"])[1], "Q0?")
        pairs = contrast._jsonl(os.path.join(dpo, "evidence-contrast", "train.jsonl"))
        self.assertEqual(len(pairs), 4)
        for forward, reverse in zip(pairs[::2], pairs[1::2]):
            self.assertEqual((forward["chosen"], forward["rejected"]), (reverse["rejected"], reverse["chosen"]))
            self.assertEqual(forward["group"], reverse["group"])
            self.assertTrue(forward["kind"].startswith("forward") and reverse["kind"].startswith("reverse"))
            self.assertEqual(reverse["prompt"], next(r for r in sft if r["id"] == source_of_pair(forward))["messages"][0]["content"])
        with open(os.path.join(train, "evidence-contrast", "export_stats.json"), encoding="utf-8") as f:
            stats = json.load(f)
        self.assertIs(stats["targets"]["mark_answer_flips"], cfg["targets"]["mark_answer_flips"])
        self.assertEqual(stats["figures"]["train"]["asqa"]["refusal_share"], 0.5)


def source_of_pair(pair):
    return contrast.source_of(pair["group"])



if __name__ == "__main__":
    unittest.main()
