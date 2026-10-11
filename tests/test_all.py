"""Run with: python -m unittest discover -s tests -v"""
import asyncio
import json
import os
import tempfile
import unittest

from atomic import checks, run
from atomic.config import load_config
from atomic.data import _clean_wiki, _split_of, clean_reddit, iter_samples
from atomic.llm import LLMError, parse_json
from atomic.nli import MockNLI, NLIService
from atomic.pipeline import Pipeline, Unit
from atomic.segment import split_sentences, window

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class SegmentTest(unittest.TestCase):
    def test_abbreviations_and_initials(self):
        text = "Dr. Smith met J. K. Rowling in the U.S. Army base. She was born in 1965! It cost No. 5 Ltd. a lot."
        self.assertEqual(split_sentences(text), [
            "Dr. Smith met J. K. Rowling in the U.S. Army base.",
            "She was born in 1965!",
            "It cost No. 5 Ltd. a lot.",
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
        path = os.path.join(FIXTURES, "eli5.jsonl")
        self.assertEqual(len(list(iter_samples("eli5", path, {"subreddits": ["explainlikeimfive"]}))), 0)

    def test_eli5_formats(self):
        samples = list(iter_samples("eli5", os.path.join(FIXTURES, "eli5.jsonl"), {"answers": "top1"}))
        self.assertEqual(len(samples), 3)
        self.assertTrue(samples[0].answer.startswith("Sunlight"))
        self.assertEqual(samples[0].id, "e1#a0")
        self.assertEqual(samples[2].answer, "Rivers carry dissolved salts to the ocean.")
        both = list(iter_samples("eli5", os.path.join(FIXTURES, "eli5.jsonl"), {"answers": "all"}))
        self.assertEqual(len(both), 4)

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

    def make(self, llm, **overrides):
        cfg = load_config()
        cfg["nli"]["backend"] = "mock"
        cfg["pipeline"].update(overrides)
        stats = {}
        return Pipeline(cfg, llm, NLIService(cfg["nli"], stats), stats), stats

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

            eli5 = self.read(os.path.join(out, "eli5", "claims.jsonl"))
            by_id = {s["id"]: s for s in eli5}  # lines are written in completion order
            self.assertEqual(by_id["e1#a0"]["non_content_units"], [2])

    def test_sharding_partitions_samples(self):
        with tempfile.TemporaryDirectory() as out:
            ids = []
            for shard in ("0/2", "1/2"):
                self.run_cli(out, "--dataset", "asqa", "--shard", shard,
                             "--data", os.path.join(FIXTURES, "asqa.json"))
                name = f"claims.shard{shard[0]}of2.jsonl"
                ids += [s["id"] for s in self.read(os.path.join(out, "asqa", name))]
            self.assertEqual(sorted(ids), ["q1#a0", "q1#a1", "q2#a0", "q3#a0"])


if __name__ == "__main__":
    unittest.main()
