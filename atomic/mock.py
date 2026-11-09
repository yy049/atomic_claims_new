"""Fake OpenAI-compatible server for local debugging (python -m atomic.run --mock).

It exercises the real HTTP client, schemas, resume logic and output files
without a GPU. The "model" is a few string rules, so the claims it produces
are NOT meaningful; only the plumbing is being tested.
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .checks import content_tokens

_SPLIT = re.compile(r",? and |; |, but ")
_FILLER = re.compile(r"hope this helps|^edit:|^thanks", re.IGNORECASE)


def _field(text, label):
    match = re.search(rf"{re.escape(label)}\s*(.*?)(?:\n\n|\Z)", text, re.DOTALL)
    return match.group(1).strip() if match else ""


def _line(text, label):
    match = re.search(rf"^{re.escape(label)}(.*)$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _respond(name, messages):
    user = messages[-1]["content"]
    if name == "decompose":
        sentence = _field(user, "Target sentence:")
        if _FILLER.search(sentence):
            return {"sentence_type": "non_content", "claims": []}
        parts = [p.strip().rstrip(".") + "." for p in _SPLIT.split(sentence) if p.strip()]
        return {"sentence_type": "content",
                "claims": [{"text": p, "type": "factual"} for p in parts]}
    if name == "readings":
        return {"kind": "fact", "expression": "", "readings": []}
    if name == "ask_points":
        question = _line(user, "Question: ")
        parts = [p.strip(" ?") + "?" for p in re.split(r" and |\? ", question) if p.strip(" ?")]
        return {"ask_points": parts or [question]}
    if name == "answer_gate":
        question = _line(user, "Question: ")
        points = re.findall(r"^\d+\. (.*)$", user, re.MULTILINE)
        claim = user.rsplit("Claim: ", 1)[1]
        hits = [n for n, point in enumerate(points, 1)
                if content_tokens(point) & content_tokens(claim)]
        return {"reason": "shares words with the ask-point" if hits else "no overlap", "hits": hits}
    if name == "second_look":       # reads every statement it is asked about as an answer
        return {"reason": "second look", "category": "answer"}
    if name == "closest_ask_point":
        return {"ask_point": 1}
    if name == "paraphrase":
        question = _line(user, "Question: ")
        return {"paraphrases": [f"Tell me: {question}", f"I would like to know: {question}"]}
    if name == "claim_paraphrase":   # the statement itself, and twice in other words
        claim = _line(user, "Statement: ")
        return {"paraphrases": [claim, f"It is so that {claim[:1].lower()}{claim[1:]}", f"Indeed, {claim}"]}
    if name == "conflict_judge":
        return {"claim_about": "a number", "same_thing": True, "document_says": "a different number",
                "contradicts": True, "type": "number"}
    if name == "match_judge":
        references = re.findall(r"^\d+\. ", user.split("Candidate ask-points:")[0], re.MULTILINE)
        return {"matches": [1] * len(references)}
    if name == "qampari":
        question = re.search(r"Question: (.*)\nAnswer: (.*)", user)
        return {"claims": [f"{question.group(2)} is an answer to: {question.group(1)}"]}
    if name == "write_answer":      # one sentence per fact, in the wording of the fact
        facts = re.findall(r"^(\d+)\. \((?:certain|uncertain)\) (.*)$", user, re.MULTILINE)
        return {"sentences": [{"text": text, "facts": [int(number)]} for number, text in facts]}
    if name == "entail_judge":
        premise, hypothesis = user.split("\n\nHypothesis:\n")
        return {"entailed": content_tokens(hypothesis) <= content_tokens(premise)}
    if name == "form_judge":
        return {"atomic": True, "self_contained": True}
    if name == "coverage_judge":
        return {"covered": True}
    if name == "non_content_judge":
        return {"has_information": False}
    if name == "qampari_judge":
        return {"correct": True}
    if name == "checklist":         # the question itself, and the same question narrowed
        question = _line(user, "Question: ").strip(" ?")
        return {"points": [f"{question}?", f"{question} in detail?"]}
    if name == "point_answer":      # takes the sub-question's words for its answer
        return {"found": True, "answer": _line(user, "Sub-question: ").strip(" ?") + "."}
    if name == "closed_book":
        return {"answer": _line(user, "Question: ").strip(" ?") + "."}
    if name == "claim_aspect":
        return {"question": _line(user, "Statement: ").strip(" .") + "?"}
    if name == "same_question":     # the same content words: same; one inside the other: overlap
        first, second = content_tokens(_line(user, "Question 1: ")), content_tokens(_line(user, "Question 2: "))
        verdict = ("same" if first == second else "overlap" if first and second and (first <= second or second <= first)
                   else "different")
        return {"reason": "compares the content words", "verdict": verdict}
    return {}


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        name = payload.get("response_format", {}).get("json_schema", {}).get("name", "")
        content = json.dumps(_respond(name, payload["messages"]))
        prompt_chars = sum(len(m["content"]) for m in payload["messages"])
        body = json.dumps({
            "choices": [{"finish_reason": "stop",
                         "message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": prompt_chars // 4, "completion_tokens": len(content) // 4},
        })
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def log_message(self, *args):
        pass


def start_mock_server():
    """Start the fake server on a free local port; returns (server, base_url)."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"
