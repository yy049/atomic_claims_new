"""Off-the-shelf verifiers, the opponents of plan 11-09's next steps 2 (an NLI verifier deleting sentences) and 6
(RAGTruth): each scores a (premise, hypothesis) pair from 0 (not supported) to 1 (supported).

    python scripts/evaluation/verifiers.py check hhem     # GPU node or CPU (torch, transformers, safetensors): the card's example

HHEM-2.1-Open (vectara/hallucination_evaluation_model at verifiers.hhem.revision, Apache-2.0). Its repository
runs code of its own (trust_remote_code: configuration_hhem_v2.py, modeling_hhem_v2.py); that code is not
imported here but written again from it (user, 11-09). What it does: flan-t5-base's encoder with a two-way
token-classification head (transformers' T5ForTokenClassification: the encoder, dropout, a linear layer), the
pair put into its prompt (verifiers.hhem.prompt, the card's), tokenised with flan-t5-base's tokenizer, padded,
not truncated; the score is the softmax probability of class 1 ("consistent") at the first position. Here the
encoder is built from flan-t5-base's config (verifiers.hhem.foundation, downloaded at
verifiers.hhem.foundation_revision without its weights: HHEM's own code fetches that repository unpinned) and the
weights are read from HHEM's model.safetensors (tensors only, its sha256 checked against
verifiers.hhem.weights_sha256), in float32 as published. `check` scores the card's seven example pairs, in one
batch and one at a time, and stops when a score differs from the card's by more than CHECK_TOLERANCE.

    python scripts/evaluation/verifiers.py inspect alignscore   # anywhere: the classes its checkpoint's pickle names, none unpickled
    python scripts/evaluation/verifiers.py check alignscore     # GPU node or CPU: torch.load(weights_only=True), README's two pairs

AlignScore-large (yzha/AlignScore at verifiers.alignscore.revision, MIT; code github.com/yuh-zha/AlignScore at
verifiers.alignscore.code, read, not installed). Its checkpoint is a PyTorch Lightning one, a pickle: it is opened
only by torch.load(weights_only=True) (user, 11-09), and when that refuses it, AlignScore is not used. `inspect`
lists what the pickle refers to without unpickling it (pickletools over the archive's data.pkl). What its
inference does (inference.py, "nli_sp", the default): RoBERTa-large (config and tokenizer from
verifiers.alignscore.foundation, pinned, no weights: the checkpoint holds them) and its pooler, a three-way head on
the pooled output, the score the softmax probability of class 0; the premise split into sentences (NLTK) and
joined into chunks of about 350 words, the claim split into sentences, every (chunk, sentence) pair tokenised
with truncation='only_first' and padding to 512; per claim sentence the best chunk, then the mean over the claim's
sentences. The README gives no scores, so `check` only asks that its consistent pair score above 0.5 and its
inconsistent one below (a weaker check than HHEM's).
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from atomic.config import load_config  # noqa: E402

# The model card's example (README.md at verifiers.hhem.revision) and the scores it gives for them.
HHEM_EXAMPLE = (
    ("The capital of France is Berlin.", "The capital of France is Paris."),
    ("I am in California", "I am in United States."),
    ("I am in United States", "I am in California."),
    ("A person on a horse jumps over a broken down airplane.", "A person is outdoors, on a horse."),
    ("A boy is jumping on skateboard in the middle of a red bridge.", "The boy skates down the sidewalk on a red bridge"),
    ("A man with blond-hair, and a brown shirt drinking out of a public water fountain.", "A blond man wearing a brown shirt is reading a book."),
    ("Mark Wahlberg was a fan of Manny.", "Manny was a fan of Mark Wahlberg."),
)
HHEM_EXPECTED = (0.011061512865126133, 0.6473632454872131, 0.1290171593427658, 0.8969419002532959, 0.18462494015693665,
                 0.005031010136008263, 0.05432349815964699)
CHECK_TOLERANCE = 1e-3
WEIGHTS = "model.safetensors"
PREFIX = "t5."                                   # HHEM keeps its T5ForTokenClassification under self.t5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def hhem_inputs(pairs, template):
    """The texts HHEM's predict() gives its tokenizer."""
    return [template.format(text1=premise, text2=hypothesis) for premise, hypothesis in pairs]


def own_state(state, expected, tied=("transformer.encoder.embed_tokens.weight",)):
    """HHEM's tensors under the names of the model built here, and what is wrong with them: keys this model has
    that the file lacks (only tied copies of the shared embedding may be missing) and keys the file has that this
    model does not. `expected`: the model's own state-dict keys."""
    mine = {key[len(PREFIX):]: value for key, value in state.items() if key.startswith(PREFIX)}
    stray = sorted(key for key in state if not key.startswith(PREFIX)) + sorted(set(mine) - set(expected))
    missing = sorted(set(expected) - set(mine) - set(tied))
    return mine, missing, stray


def compare(found, expected=HHEM_EXPECTED, tolerance=CHECK_TOLERANCE):
    """(passed, largest absolute difference)."""
    worst = max(abs(a - b) for a, b in zip(found, expected)) if len(found) == len(expected) else float("inf")
    return worst <= tolerance, worst


class HHEM:
    """HHEM-2.1-Open as its predict() scores pairs, without its code. `device`: "cuda", "cpu" or None (cuda if there)."""

    def __init__(self, settings, device=None):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer, T5Config, T5EncoderModel

        weights = os.path.join(settings["model"], WEIGHTS)
        digest = sha256(weights)
        if digest != settings["weights_sha256"]:
            raise ValueError(f"{weights} 的 sha256 是 {digest}，不是 verifiers.hhem.weights_sha256")
        config = T5Config.from_pretrained(settings["foundation"])
        config.num_labels = 2

        class TokenClassifier(torch.nn.Module):       # transformers' T5ForTokenClassification, as HHEM builds it
            def __init__(self):
                super().__init__()
                self.transformer = T5EncoderModel(config)
                self.dropout = torch.nn.Dropout(getattr(config, "classifier_dropout", 0.0) or 0.0)
                self.classifier = torch.nn.Linear(config.d_model, config.num_labels)

            def forward(self, input_ids, attention_mask):
                hidden = self.transformer(input_ids=input_ids, attention_mask=attention_mask)[0]
                return self.classifier(self.dropout(hidden))

        model = TokenClassifier()
        state, missing, stray = own_state(load_file(weights), model.state_dict().keys())
        if missing or stray:
            raise ValueError(f"HHEM 的权重和这里搭的模型对不上：缺 {missing[:5]}，多 {stray[:5]}")
        model.load_state_dict(state, strict=False)
        model.transformer.encoder.embed_tokens = model.transformer.shared   # T5EncoderModel ties them; keep it so
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(settings["foundation"])
        self.template, self.torch = settings["prompt"], torch
        self.info = {"weights_sha256": digest, "device": self.device, "revision": settings["revision"],
                     "foundation_revision": settings["foundation_revision"]}

    def __call__(self, pairs, batch=32):
        """The scores of (premise, hypothesis) pairs, in order."""
        torch, out = self.torch, []
        texts = hhem_inputs(pairs, self.template)
        for start in range(0, len(texts), batch):
            inputs = self.tokenizer(texts[start:start + batch], return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                logits = self.model(inputs["input_ids"], inputs["attention_mask"])[:, 0, :]
            out += torch.softmax(logits.float(), dim=-1)[:, 1].tolist()
        return out


# The README's two pairs (github.com/yuh-zha/AlignScore at verifiers.alignscore.code): (premise, claim, consistent).
ALIGNSCORE_EXAMPLE = (
    ("The NBA season of 1975 -- 76 was the 30th season of the National Basketball Association.",
     "The 1975 -- 76 season of the National Basketball Association was the 30th season of the NBA.", True),
    ("Children smiling and waving at camera.", "The kids are frowning.", False),
)
CHUNK_WORDS = 350
ALIGN_HEADS = (("bin_layer", 2), ("tri_layer", 3), ("reg_layer", 1))


def pickle_globals(path):
    """The module.name of every class or function the pickle inside a torch checkpoint (a zip archive) refers to,
    read with pickletools, nothing unpickled; None when the file is not a zip archive."""
    import pickletools
    import zipfile
    if not zipfile.is_zipfile(path):
        return None
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        data = archive.read(name)
    found, strings = set(), []
    for opcode, arg, _ in pickletools.genops(data):
        if opcode.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
            strings.append(arg)
        elif opcode.name == "GLOBAL":
            found.add(arg.replace(" ", "."))
        elif opcode.name == "STACK_GLOBAL" and len(strings) >= 2:
            found.add(f"{strings[-2]}.{strings[-1]}")
    return sorted(found)


def chunk_sentences(sentences, words):
    """AlignScore's chunks of a premise: its sentences joined into about len(words) // CHUNK_WORDS + 1 pieces."""
    sentences = sentences or [""]
    pieces = words // CHUNK_WORDS + 1
    size = max(len(sentences) // pieces, 1)
    return [" ".join(sentences[i:i + size]) for i in range(0, len(sentences), size)]


def aggregate(scores, chunks, sentences):
    """AlignScore's score of a pair: per claim sentence its best chunk, then the mean over the sentences.
    `scores`: class-0 probabilities in chunk-major order."""
    rows = [scores[c * sentences:(c + 1) * sentences] for c in range(chunks)]
    return sum(max(row[s] for row in rows) for s in range(sentences)) / sentences


def align_state(state, expected):
    """The checkpoint's tensors this model takes, and what is wrong: keys this model has that the checkpoint lacks,
    and keys it has that this model does not (the masked-LM head, used only in training, and the position ids old
    transformers saved are left out, nothing else)."""
    mine = {k: v for k, v in state.items() if not k.startswith("mlm_head.") and not k.endswith("position_ids")}
    stray = sorted(set(mine) - set(expected))
    missing = sorted(k for k in set(expected) - set(mine) if not k.endswith("position_ids"))
    return {k: v for k, v in mine.items() if k in expected}, missing, stray


class AlignScore:
    """AlignScore-large as its inference.py scores pairs ("nli_sp"), without its code."""

    def __init__(self, settings, device=None, split=None):
        import torch
        from transformers import AutoTokenizer, RobertaConfig, RobertaModel

        path = os.path.join(settings["model"], settings["file"])
        digest = sha256(path)
        if digest != settings["checkpoint_sha256"]:
            raise ValueError(f"{path} 的 sha256 是 {digest}，不是 verifiers.alignscore.checkpoint_sha256")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)   # refuses anything but plain data
        config = RobertaConfig.from_pretrained(settings["foundation"])

        class Aligner(torch.nn.Module):            # BERTAlignModel at inference: the base model and its heads
            def __init__(self):
                super().__init__()
                self.base_model = RobertaModel(config)
                for name, size in ALIGN_HEADS:
                    setattr(self, name, torch.nn.Linear(config.hidden_size, size))

            def forward(self, input_ids, attention_mask):
                pooled = self.base_model(input_ids=input_ids, attention_mask=attention_mask).pooler_output
                return self.tri_layer(pooled)       # dropout is off at inference

        model = Aligner()
        state, missing, stray = align_state(checkpoint["state_dict"], model.state_dict().keys())
        if missing or stray:
            raise ValueError(f"AlignScore 的权重和这里搭的模型对不上：缺 {missing[:5]}，多 {stray[:5]}")
        model.load_state_dict(state, strict=False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(settings["foundation"])
        if split is None:
            from nltk import sent_tokenize as split
        self.split, self.torch = split, torch
        self.info = {"checkpoint_sha256": digest, "device": self.device, "revision": settings["revision"],
                     "foundation_revision": settings["foundation_revision"],
                     "checkpoint_keys": sorted(k for k in checkpoint if k != "state_dict")}

    def _probabilities(self, firsts, seconds, batch):
        torch, out = self.torch, []
        for start in range(0, len(firsts), batch):
            a, b = firsts[start:start + batch], seconds[start:start + batch]
            try:
                inputs = self.tokenizer(a, b, truncation="only_first", padding="max_length", max_length=self.tokenizer.model_max_length,
                                        return_tensors="pt")
            except Exception:                        # inference.py falls back alike when the claim alone is too long
                inputs = self.tokenizer(a, b, truncation=True, padding="max_length", max_length=self.tokenizer.model_max_length,
                                        return_tensors="pt")
            inputs = inputs.to(self.device)
            with torch.no_grad():
                logits = self.model(inputs["input_ids"], inputs["attention_mask"])
            out += torch.softmax(logits.float(), dim=-1)[:, 0].tolist()
        return out

    def __call__(self, pairs, batch=32):
        """The scores of (premise, claim) pairs, in order."""
        plans, firsts, seconds = [], [], []
        for premise, claim in pairs:
            chunks = chunk_sentences(self.split(premise), len(premise.strip().split()))
            sentences = self.split(claim) or [claim]
            plans.append((len(firsts), len(chunks), len(sentences)))
            for chunk in chunks:
                for sentence in sentences:
                    firsts.append(chunk)
                    seconds.append(sentence)
        found = self._probabilities(firsts, seconds, batch)
        return [aggregate(found[start:start + c * s], c, s) for start, c, s in plans]


def versions():
    found = {}
    for module in ("torch", "transformers", "safetensors"):
        try:
            found[module] = __import__(module).__version__
        except (ImportError, AttributeError):
            found[module] = None
    return found


def inspect(args, cfg):
    settings = cfg["verifiers"][args.name]
    path = os.path.join(settings["model"], settings["file"])
    if not os.path.exists(path):
        print(f"{path} 不在，先用 download_model.py 下载。", file=sys.stderr)
        return 1
    found = pickle_globals(path)
    if found is None:
        print(f"{path} 不是 zip 格式的 torch 检查点，torch.load(weights_only=True) 读不了它。", file=sys.stderr)
        return 1
    print(json.dumps({"file": path, "globals": found}, indent=2, ensure_ascii=False))
    return 0


def check_alignscore(args, cfg):
    settings = cfg["verifiers"]["alignscore"]
    for path in (os.path.join(settings["model"], settings["file"]), os.path.join(settings["foundation"], "config.json")):
        if not os.path.exists(path):
            print(f"{path} 不在，先用 download_model.py 下载。", file=sys.stderr)
            return 1
    try:
        model = AlignScore(settings, args.device)
    except Exception as error:                       # weights_only refusing the pickle lands here: then it is not used
        print(f"载入 AlignScore 失败（{type(error).__name__}：{error}）。按 11-09 的约定，载入不了就不用它。", file=sys.stderr)
        return 1
    scores = model([(p, c) for p, c, _ in ALIGNSCORE_EXAMPLE])
    passed = all((s > 0.5) == consistent for s, (_, _, consistent) in zip(scores, ALIGNSCORE_EXAMPLE))
    print(json.dumps({"versions": versions(), **model.info, "scores": [round(s, 6) for s in scores], "passed": passed},
                     indent=2, ensure_ascii=False))
    if not passed:
        print("README 的两对例子方向不对，不能用。", file=sys.stderr)
        return 1
    print("README 的两对例子方向对（一致的高于 0.5，不一致的低于 0.5）。")
    return 0


def check(args, cfg):
    if args.name == "alignscore":
        return check_alignscore(args, cfg)
    settings = cfg["verifiers"][args.name]
    for key in ("model", "foundation"):
        if not os.path.exists(os.path.join(settings[key], "config.json")):
            print(f"{settings[key]} 不在（verifiers.{args.name}.{key}），先用 download_model.py 下载。", file=sys.stderr)
            return 1
    try:
        model = HHEM(settings, args.device)
    except (ImportError, ValueError) as error:
        print(f"载入 HHEM 失败：{error}", file=sys.stderr)
        return 1
    together = model(HHEM_EXAMPLE, batch=len(HHEM_EXAMPLE))
    alone = [model([pair])[0] for pair in HHEM_EXAMPLE]
    ok_together, worst_together = compare(together)
    ok_alone, worst_alone = compare(alone)
    found = {"versions": versions(), **model.info, "batch": [round(x, 6) for x in together], "one_by_one": [round(x, 6) for x in alone],
             "card": list(HHEM_EXPECTED), "largest_difference": {"batch": worst_together, "one_by_one": worst_alone},
             "passed": ok_together and ok_alone}
    print(json.dumps(found, indent=2, ensure_ascii=False))
    if not found["passed"]:
        print(f"和模型卡的分数差超过 {CHECK_TOLERANCE}，不能用。", file=sys.stderr)
        return 1
    print("和模型卡一致。")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("check", "inspect"))
    parser.add_argument("name", choices=("hhem", "alignscore"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.command == "inspect":
        if args.name != "alignscore":
            print("只有 AlignScore 的检查点是 pickle。", file=sys.stderr)
            return 1
        return inspect(args, cfg)
    return check(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
