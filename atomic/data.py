"""Dataset loading: turns the on-disk formats into a uniform stream of Samples.

The exact files on the cluster are not known in advance, so the readers accept
the common distributions of each dataset (original release, ALCE, HF, KILT).
Run scripts/inventory/inspect_dataset.py on the cluster if a loader reports 0 samples.
"""
import fnmatch
import gzip
import hashlib
import json
import os
import re
from dataclasses import dataclass, field

_HF_META = {"dataset_info.json", "state.json", "dataset_dict.json", "dataset_infos.json"}
_SPLIT_NAMES = {"train", "dev", "validation", "valid", "val", "test"}
_EXTENSIONS = (".jsonl.gz", ".json.gz", ".jsonl", ".json", ".parquet", ".arrow")


@dataclass
class Sample:
    id: str
    dataset: str
    question: str
    answer: str = ""                                  # asqa / eli5 / expertqa: gold long answer
    answers: list = field(default_factory=list)        # qampari: [{"text", "aliases"}]
    short_answers: list = field(default_factory=list)  # asqa: alias groups per qa_pair
    qa_pairs: list = field(default_factory=list)       # asqa: [{"question", "short_answers"}]
    meta: dict = field(default_factory=dict)           # provenance copied to the output


# ---------------------------------------------------------------- raw records

def _to_py(obj):
    """numpy / arrow containers -> plain python (parquet rows come back as arrays)."""
    if hasattr(obj, "tolist") and not isinstance(obj, (str, bytes)):
        obj = obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    return obj


def _list_of_dicts(value):
    """Accept a list of dicts or HF's dict-of-lists encoding of the same thing."""
    if isinstance(value, dict):
        if value and all(isinstance(v, list) for v in value.values()):
            keys = list(value)
            return [dict(zip(keys, row)) for row in zip(*(value[k] for k in keys))]
        return [value]
    if isinstance(value, list):
        return [v for v in value if isinstance(v, dict)]
    return []


def _first(rec, *keys):
    for key in keys:
        value = rec.get(key)
        if value not in (None, "", []):
            return value
    return None


def _split_of(file, root):
    """Split named by a parent directory (HF save_to_disk: dev/data-0.arrow) or the file name."""
    rel = os.path.relpath(file, root) if os.path.isdir(root) else os.path.basename(file)
    *folders, name = rel.lower().split(os.sep)
    for folder in reversed(folders):
        if folder in _SPLIT_NAMES:
            return folder
    matches = [split for split in _SPLIT_NAMES if split in name]
    return max(matches, key=len) if matches else None  # "validation" over "val"


def _discover(path, pattern):
    if os.path.isfile(path):
        return [path]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"dataset path does not exist: {path}")
    files = []
    for root, _, names in os.walk(path):
        for name in sorted(names):
            if name in _HF_META or name.startswith("."):
                continue
            if name.endswith(_EXTENSIONS) and fnmatch.fnmatch(name, pattern or "*"):
                files.append(os.path.join(root, name))
    return sorted(files)


def _records_from_json(obj, split):
    if isinstance(obj, list):
        for rec in obj:
            if isinstance(rec, dict):
                yield rec
        return
    if not isinstance(obj, dict):
        return
    if obj and set(obj) <= _SPLIT_NAMES:                 # {"train": ..., "dev": ...}
        for name, part in obj.items():
            if split and name != split:
                continue
            for rec in _records_from_json(part, None):
                rec.setdefault("_split", name)
                yield rec
    elif isinstance(obj.get("data"), list):              # {"data": [...]}
        yield from _records_from_json(obj["data"], None)
    elif obj and all(isinstance(v, dict) for v in obj.values()):   # {id: record}
        for key, rec in obj.items():
            rec.setdefault("_id", key)
            yield rec
    else:
        yield obj


def _read_file(path, split):
    lower = path.lower()
    if lower.endswith((".jsonl", ".jsonl.gz")):
        opener = gzip.open if lower.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    if isinstance(rec, dict):
                        yield rec
    elif lower.endswith((".json", ".json.gz")):
        opener = gzip.open if lower.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            yield from _records_from_json(json.load(f), split)
    elif lower.endswith(".parquet"):
        import pyarrow.parquet as pq
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=1024):
            for rec in batch.to_pylist():
                yield _to_py(rec)
    elif lower.endswith(".arrow"):
        from datasets import Dataset
        for rec in Dataset.from_file(path):
            yield _to_py(rec)


def iter_records(path, pattern="*", split=None):
    files = _discover(path, pattern)
    if not files:
        raise FileNotFoundError(f"no data files matching {pattern!r} under {path}")
    for file in files:
        file_split = _split_of(file, path)
        if split and file_split and file_split != split:
            continue
        for rec in _read_file(file, split):
            if file_split:
                rec.setdefault("_split", file_split)
            if split and rec.get("_split") and rec["_split"] != split:
                continue
            yield rec


# ------------------------------------------------------------ normalisation

def _make_id(rec, question, *keys):
    value = _first(rec, *keys, "_id")
    if value is None:
        value = hashlib.md5(question.encode("utf-8")).hexdigest()[:16]
    return str(value)


def _meta(rec, **extra):
    meta = {"split": rec.get("_split"), **extra}
    return {key: value for key, value in meta.items() if value not in (None, "")}


def _asqa(rec, cfg):
    question = _first(rec, "ambiguous_question", "question")
    if not question:
        return
    sid = _make_id(rec, question, "sample_id", "id")
    groups, pairs = [], []
    for pair in _list_of_dicts(rec.get("qa_pairs")):
        aliases = [a for a in (pair.get("short_answers") or []) if isinstance(a, str) and a.strip()]
        if aliases:
            groups.append(aliases)
            pairs.append({"question": pair.get("question") or "", "short_answers": aliases})
    answers = [a.get("long_answer") for a in _list_of_dicts(rec.get("annotations"))]
    answers = [a for a in answers if isinstance(a, str) and a.strip()]
    if not answers and isinstance(rec.get("answer"), str) and rec["answer"].strip():
        answers = [rec["answer"]]
    if cfg.get("annotations", "all") == "first":
        answers = answers[:1]
    for k, answer in enumerate(answers):
        yield Sample(f"{sid}#a{k}", "asqa", question, answer=answer, short_answers=groups,
                     qa_pairs=pairs, meta=_meta(rec))


_MD_LINK = re.compile(r"\[([^\]]+)\]\(\s*[^)\s]*\s*\)")
_URL_PLACEHOLDER = re.compile(r"_?URL_\d+_?")
_MD_EMPHASIS = re.compile(r"\*+([^\s*](?:[^*\n]*[^\s*])?)\*+")


def clean_reddit(text):
    """Drop Reddit markup that carries no content: [text](link), _URL_0_, *emphasis*."""
    text = _MD_LINK.sub(r"\1", text)
    text = _URL_PLACEHOLDER.sub("", text)
    return _MD_EMPHASIS.sub(r"\1", text)


def claim_answer(answers):
    """The gold answer of a Trust-Score ELI5 / ExpertQA record, which keeps it only as a few
    claims, each a one-item list (ALCE had text-davinci-003 write them from the long answer):
    the claims as the sentences of one answer. None for any other shape."""
    if not (isinstance(answers, list) and answers
            and all(isinstance(a, list) and len(a) == 1 and isinstance(a[0], str) for a in answers)):
        return None
    sentences = [" ".join(a[0].split()) for a in answers if a[0].strip()]
    return " ".join(s if s[-1] in ".!?" else s + "." for s in sentences) or None


def _eli5(rec, cfg, dataset="eli5"):
    """Free-prose answers: ELI5, and ExpertQA (`dataset`), which only comes as a Trust-Score file."""
    question = _first(rec, "question", "title", "input")
    if not question:
        return
    subreddits = cfg.get("subreddits")
    if (subreddits and rec.get("subreddit")
            and str(rec["subreddit"]).lower() not in {s.lower() for s in subreddits}):
        return
    sid = _make_id(rec, question, "q_id", "question_id", "id")
    claimed = claim_answer(rec.get("answers"))
    if claimed:                                     # an evaluation question of Trust-Score
        yield Sample(f"{sid}#a0", dataset, question, answer=claimed,
                     meta=_meta(rec, split="eval", source="trust_score"))
        return
    candidates = []  # (score, text)
    answers = rec.get("answers")
    if isinstance(answers, dict) and isinstance(answers.get("text"), list):
        scores = answers.get("score") or []
        for i, text in enumerate(answers["text"]):
            candidates.append((scores[i] if i < len(scores) else 0, text))
    elif isinstance(answers, list):
        for item in answers:
            if isinstance(item, str):
                candidates.append((0, item))
            elif isinstance(item, dict):
                candidates.append((item.get("score") or 0, _first(item, "text", "answer", "body")))
    for out in _list_of_dicts(rec.get("output")):            # KILT
        if isinstance(out.get("answer"), str):
            candidates.append((0, out["answer"]))
    if not candidates and isinstance(rec.get("answer"), str):  # ALCE
        candidates.append((0, rec["answer"]))
    candidates = [(s, t) for s, t in candidates if isinstance(t, str) and t.strip()]
    if not candidates:
        return
    if cfg.get("answers", "top1") == "top1":
        candidates = [max(candidates, key=lambda c: c[0])]   # max() keeps the first on ties
    for k, (_, text) in enumerate(candidates):
        yield Sample(f"{sid}#a{k}", dataset, question, answer=clean_reddit(text),
                     meta=_meta(rec, subreddit=rec.get("subreddit")))


_WIKI_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")


def _clean_wiki(text):
    """[[Target|Label]] -> Label, [[Target]] -> Target."""
    return _WIKI_LINK.sub(r"\1", text).strip()


def _qampari(rec, cfg):
    question = _first(rec, "question_text", "question")
    if not question:
        return
    sid = _make_id(rec, question, "qid", "id")
    raw = rec.get("answer_list") or rec.get("answers") or []
    answers, seen = [], set()
    for item in raw:
        if isinstance(item, str):
            text, aliases = item, []
        elif isinstance(item, list) and item:
            text, aliases = item[0], item[1:]
        elif isinstance(item, dict):
            text, aliases = _first(item, "answer_text", "text", "answer"), item.get("aliases") or []
        else:
            continue
        if not isinstance(text, str):
            continue
        text = _clean_wiki(text)
        if not text or text.lower() in seen:
            continue
        seen.add(text.lower())
        aliases = [_clean_wiki(a) for a in aliases if isinstance(a, str)]
        aliases = [a for a in dict.fromkeys(aliases) if a and a != text]
        answers.append({"text": text, "aliases": aliases})
    if answers:
        yield Sample(sid, "qampari", question, answers=answers, meta=_meta(rec))


_NORMALIZERS = {"asqa": _asqa, "eli5": _eli5, "qampari": _qampari,
                "expertqa": lambda rec, cfg: _eli5(rec, cfg, "expertqa")}
DATASETS = tuple(_NORMALIZERS)


def samples_from_record(dataset, rec, cfg=None):
    """The Samples one raw record yields (several when it has several gold answers)."""
    return _NORMALIZERS[dataset](rec, cfg or {})


def iter_samples(dataset, path, cfg=None):
    """Yield Samples for `dataset` from a file or directory (first occurrence of an id wins)."""
    cfg = cfg or {}
    seen = set()
    for rec in iter_records(path, cfg.get("files") or "*", cfg.get("split")):
        for sample in samples_from_record(dataset, rec, cfg):
            if sample.id not in seen:
                seen.add(sample.id)
                yield sample
