"""Evidence-side data: questions with the retrieved documents a model gets to see.

Two public formats are read here.

* Training side (Trust-Align style, HF `save_to_disk` directories): each record is an
  ALCE prompt - instruction, question, numbered documents, "Answer:" - together with a
  positive response (`chosen` / the assistant message) and, for the DPO set, a negative
  one (`rejected`). Question and documents exist only inside the prompt text.
* Evaluation side (Trust-Score `*_eval_top100_calibrated.json`): question, gold answers
  (alias lists or claims) and the top-100 documents, each flagged with the gold answers
  it contains.
"""
import glob
import os
import re
from dataclasses import dataclass, field

from .data import _read_file

REFUSAL = "I apologize, but I couldn't find an answer to your question in the search results."

_QUESTION = re.compile(r"(?:^|\n)Question: ")
_DOC_HEADER = re.compile(r"(?:^|\n)Document \[(\d+)\]\(Title: ")
_ANSWER_CUE = re.compile(r"\n\s*Answer:\s*$")
_CHAT_MARKUP = re.compile(r"<\|[a-z_]+\|>")           # a prompt saved with the chat template applied
_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Doc:
    idx: int            # 1-based position in the prompt = the number used in citations
    title: str
    text: str


@dataclass
class EvidenceSample:
    id: str                                       # "<source>/<split>/<row>"
    source: str
    split: str
    question: str
    docs: list
    instruction: str = ""
    chosen: str = ""                              # the positive response; may be the refusal
    rejected: str = ""                            # the negative response (DPO data only)
    answers: list = field(default_factory=list)   # gold answers of the evaluation sets
    meta: dict = field(default_factory=dict)

    @property
    def chosen_refuses(self):
        return is_refusal(self.chosen)


def is_refusal(text):
    return text.strip().startswith("I apologize, but I couldn't find an answer")


def citations(text):
    """Document numbers cited in a response, in order of first appearance."""
    return list(dict.fromkeys(int(n) for n in _CITATION.findall(text)))


def _split_title(body):
    """"<title>): <passage>" -> (title, passage). Titles such as "Mayflower (ship)" contain
    brackets themselves, so the title ends at the first "): " that leaves them balanced."""
    first = None
    at = body.find("): ")
    while at != -1:
        title = body[:at]
        if first is None:
            first = at
        if title.count("(") == title.count(")"):
            return title, body[at + 3:]
        at = body.find("): ", at + 1)
    if first is None:
        return None, None
    return body[:first], body[first + 3:]


def plain_prompt(prompt):
    """The prompt text without the chat template it may have been saved with (Align keeps
    its prompts as "<|begin_of_text|><|start_header_id|>user<|end_header_id|>...<|eot_id|>")."""
    text = _CHAT_MARKUP.sub("", prompt).strip()
    return re.sub(r"^user\s*\n+", "", text)       # role header left by a chat template


def parse_prompt(prompt):
    """Split an ALCE-style prompt into (instruction, question, [Doc, ...]).

    Layout:  <instruction>\\n\\nQuestion: <q>\\n\\nDocument [1](Title: <t>): <text>\\n
             Document [2](Title: ...): ...\\n\\nAnswer:
    Raises ValueError when the text does not follow it.
    """
    text = plain_prompt(prompt)
    cue = _ANSWER_CUE.search(text)
    if cue:
        text = text[:cue.start()]
    question_at = _QUESTION.search(text)
    headers = list(_DOC_HEADER.finditer(text))
    if not question_at or not headers or headers[0].start() < question_at.end():
        raise ValueError("no 'Question:' followed by 'Document [n](Title: ...)' in the prompt")
    instruction = text[:question_at.start()].strip()
    question = text[question_at.end():headers[0].start()].strip()
    docs = []
    for header, following in zip(headers, headers[1:] + [None]):
        body = text[header.end():following.start() if following else len(text)]
        title, passage = _split_title(body)
        if title is None:
            raise ValueError(f"document {header.group(1)} has no '): ' after its title")
        docs.append(Doc(int(header.group(1)), title.strip(), passage.strip()))
    if [doc.idx for doc in docs] != list(range(1, len(docs) + 1)):
        raise ValueError(f"documents are not numbered 1..n: {[doc.idx for doc in docs]}")
    return instruction, question, docs


def _split_files(path, split):
    """The data files of one split of a `save_to_disk` directory (tokenised caches left out)."""
    files = sorted(glob.glob(os.path.join(path, split, "data-*.arrow")))
    if not files:
        files = sorted(f for f in glob.glob(os.path.join(path, split, "*"))
                       if f.endswith((".jsonl", ".json", ".parquet")))
    return files


def iter_prompt_records(path, source, split):
    """(id, raw record) of one split of a prompt-style training set. The id
    "<source>/<split>/<row>" is what every later step calls the record by."""
    row = 0
    for file in _split_files(path, split):
        for record in _read_file(file, None):
            yield f"{source}/{split}/{row}", record
            row += 1


def record_texts(record):
    """(prompt, positive response, negative response) of a raw record, DPO or chat format."""
    messages = record.get("messages") or []
    prompt = record.get("prompt") or next(
        (m["content"] for m in messages if m.get("role") == "user"), "")
    chosen = record.get("chosen") or next(
        (m["content"] for m in messages if m.get("role") == "assistant"), "")
    return prompt or "", chosen or "", record.get("rejected") or ""


def iter_prompt_samples(path, source, splits=("train", "test")):
    """EvidenceSamples of a prompt-style training set. Unparseable records are yielded with
    docs=[] and meta["parse_error"], so the caller can count them."""
    for split in splits:
        for record_id, record in iter_prompt_records(path, source, split):
            prompt, chosen, rejected = record_texts(record)
            sample = EvidenceSample(record_id, source, split, "", [], chosen=chosen, rejected=rejected)
            try:
                sample.instruction, sample.question, sample.docs = parse_prompt(prompt)
            except ValueError as err:
                sample.meta["parse_error"] = str(err)
                sample.meta["prompt"] = prompt
            yield sample


def eval_files(path):
    """The Trust-Score evaluation files under `path`, one per evaluation set."""
    return sorted(glob.glob(os.path.join(path or "", "*_eval_*.json")))


def iter_eval_samples(file, source, top_k=None):
    """EvidenceSamples of a Trust-Score evaluation file; `top_k` keeps the first k documents.
    The split is the evaluation set ("asqa", "eli5", "expertqa", "qampari")."""
    name = os.path.basename(file).split("_eval")[0]
    for row, record in enumerate(_read_file(file, None)):
        docs = record.get("docs") or []
        if top_k:
            docs = docs[:top_k]
        sample = EvidenceSample(
            f"{source}/{name}/{row}", source, name, record.get("question", ""),
            [Doc(i, d.get("title", ""), d.get("text", "")) for i, d in enumerate(docs, 1)],
            answers=record.get("answers") or [])
        sample.meta["answers_found"] = [d.get("answers_found") or [] for d in docs]
        yield sample
