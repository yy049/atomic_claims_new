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


def versions():
    found = {}
    for module in ("torch", "transformers", "safetensors"):
        try:
            found[module] = __import__(module).__version__
        except (ImportError, AttributeError):
            found[module] = None
    return found


def check(args, cfg):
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
    parser.add_argument("command", choices=("check",))
    parser.add_argument("name", choices=("hhem",))
    parser.add_argument("--device", choices=("cuda", "cpu"), default=None)
    parser.add_argument("--config", help="yaml overriding configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    return check(args, cfg)


if __name__ == "__main__":
    sys.exit(main())
