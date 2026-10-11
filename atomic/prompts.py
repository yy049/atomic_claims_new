"""Prompts, few-shot examples and JSON schemas.

Everything static sits at the front of each conversation (system prompt, then
few-shot turns) so vLLM's prefix cache can reuse it across requests.
"""
import json

# ------------------------------------------------------------------ schemas

DECOMPOSE_SCHEMA = {
    "type": "object",
    "properties": {
        "sentence_type": {"type": "string", "enum": ["content", "non_content"]},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "type": {"type": "string", "enum": ["factual", "opinion"]},
                },
                "required": ["text", "type"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["sentence_type", "claims"],
    "additionalProperties": False,
}

QAMPARI_SCHEMA = {
    "type": "object",
    "properties": {"claims": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
    "required": ["claims"],
    "additionalProperties": False,
}


def _bool_schema(*names):
    return {
        "type": "object",
        "properties": {name: {"type": "boolean"} for name in names},
        "required": list(names),
        "additionalProperties": False,
    }


ENTAIL_SCHEMA = _bool_schema("entailed")
FORM_SCHEMA = _bool_schema("atomic", "self_contained")
QA_JUDGE_SCHEMA = _bool_schema("correct")
NON_CONTENT_SCHEMA = _bool_schema("has_information")

# ---------------------------------------------------------------- decompose

DECOMPOSE_SYSTEM = """You decompose ONE target sentence of an answer into atomic claims.

You are given the question, the full answer (context only) and the target sentence. Only decompose the target sentence.

Rules:
1. Atomic: each claim states exactly one fact and cannot be split into smaller claims without losing or changing meaning.
2. Self-contained: each claim must be fully understandable without the question, the answer or the other claims. Replace pronouns and vague references ("he", "it", "the film", "this") with the explicit entity they refer to, using ONLY the question and the full answer. Replace a generic "you"/"your" with "a person"/"a person's". Never write a bare "the film", "the game", "the group", "the song" when the question or the answer names it: write the name.
3. No fabrication: never add information that is not stated in the target sentence. Context may be used only to resolve references, never to add new facts.
4. No omission: together the claims must cover every piece of information in the target sentence.
5. Preserve qualifiers exactly: times, places, quantities, numbers, names, negation, hedges ("may", "probably", "often") and attribution ("according to X", "some scientists think").
6. Do not break logical relations: a condition ("if A, B"), a cause ("A because B"), a comparison or a contrast must stay inside ONE claim when splitting it would assert something the sentence does not assert.
7. Rephrasing is allowed; changing the meaning is not. Copy names, numbers and dates verbatim.
8. Label each claim "factual" (a checkable statement about the world) or "opinion" (a personal view, preference or recommendation; attribute it to "the author of the answer").
{rule_9}

Return only JSON: {"sentence_type": "content" | "non_content", "claims": [{"text": "...", "type": "factual" | "opinion"}]}"""


_RULE_9_ALLOW = (
    '9. If the target sentence carries no information about the topic (greetings, thanks, edit '
    'notes, pure filler, a bare question), return "sentence_type": "non_content" with an empty '
    'claims list. Otherwise use "content".'
)
_RULE_9_FORBID = (
    '9. Every target sentence carries information: always return "sentence_type": "content" with '
    "at least one claim. If the target sentence is an incomplete fragment, use the full answer to "
    "work out what it states."
)
_SYSTEM = {
    True: DECOMPOSE_SYSTEM.replace("{rule_9}", _RULE_9_ALLOW),
    False: DECOMPOSE_SYSTEM.replace("{rule_9}", _RULE_9_FORBID),
}


def decompose_user(question, context, sentence, must_keep=()):
    parts = [f"Question: {question}", f"Full answer (context only):\n{context}",
             f"Target sentence:\n{sentence}"]
    if must_keep:
        terms = "; ".join(f'"{t}"' for t in must_keep)
        parts.append(f"Terms that must appear verbatim in the claims: {terms}")
    return "\n\n".join(parts)


def _shot(question, context, sentence, claims, sentence_type="content", must_keep=()):
    output = {
        "sentence_type": sentence_type,
        "claims": [{"text": text, "type": kind} for text, kind in claims],
    }
    return [
        {"role": "user", "content": decompose_user(question, context, sentence, must_keep)},
        {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)},
    ]


_HALLELUJAH_Q = 'Who sang the song "Hallelujah"?'
_HALLELUJAH = (
    '"Hallelujah" is a song written by Canadian singer Leonard Cohen, originally released on '
    "his album Various Positions in 1984. It achieved little initial success, but found greater "
    "popular acclaim through a 1991 cover by John Cale."
)
_WIMBLEDON_Q = "Who won the men's singles title at Wimbledon?"
_WIMBLEDON = (
    "Novak Djokovic won the Wimbledon men's singles title in 2018 and 2019, while Carlos "
    "Alcaraz won it in 2023."
)
_SKY_Q = "Why is the sky blue?"
_SKY = (
    "Sunlight is made of many colors. According to NASA, the sky looks blue because air "
    "molecules scatter blue light more than red light."
)
_MEAL_Q = "Why do we get tired after eating a big meal?"
_MEAL = (
    "After a big meal, your body sends more blood to the digestive system, and some scientists "
    "think this may leave you feeling sleepy. If you eat a lot of carbs, your blood sugar spikes "
    "and then drops, which can make you feel sluggish. Personally, I think the best fix is a "
    "short walk. Hope this helps! Edit: thanks for the gold."
)

_SHOT_HALLELUJAH_1 = _shot(
    _HALLELUJAH_Q, _HALLELUJAH,
    '"Hallelujah" is a song written by Canadian singer Leonard Cohen, originally released on '
    "his album Various Positions in 1984.",
    [('The song "Hallelujah" was written by Leonard Cohen.', "factual"),
     ("Leonard Cohen is Canadian.", "factual"),
     ("Leonard Cohen is a singer.", "factual"),
     ('The song "Hallelujah" was originally released on the album Various Positions.', "factual"),
     ("Various Positions is an album by Leonard Cohen.", "factual"),
     ('The song "Hallelujah" was originally released in 1984.', "factual")],
    must_keep=("Leonard Cohen",),
)
_SHOT_HALLELUJAH_2 = _shot(
    _HALLELUJAH_Q, _HALLELUJAH,
    "It achieved little initial success, but found greater popular acclaim through a 1991 "
    "cover by John Cale.",
    [('The song "Hallelujah" achieved little initial success.', "factual"),
     ('The song "Hallelujah" found greater popular acclaim through a cover by John Cale.',
      "factual"),
     ('John Cale\'s cover of the song "Hallelujah" was released in 1991.', "factual")],
)
_SHOT_WIMBLEDON = _shot(
    _WIMBLEDON_Q, _WIMBLEDON, _WIMBLEDON,
    [("Novak Djokovic won the Wimbledon men's singles title in 2018.", "factual"),
     ("Novak Djokovic won the Wimbledon men's singles title in 2019.", "factual"),
     ("Carlos Alcaraz won the Wimbledon men's singles title in 2023.", "factual")],
)
_SHOT_SKY = _shot(
    _SKY_Q, _SKY,
    "According to NASA, the sky looks blue because air molecules scatter blue light more than "
    "red light.",
    [("According to NASA, the sky looks blue because air molecules scatter blue light more "
      "than red light.", "factual")],
)
_SHOT_MEAL_1 = _shot(
    _MEAL_Q, _MEAL,
    "After a big meal, your body sends more blood to the digestive system, and some scientists "
    "think this may leave you feeling sleepy.",
    [("After a big meal, a person's body sends more blood to the digestive system.", "factual"),
     ("Some scientists think that the body sending more blood to the digestive system after a "
      "big meal may leave a person feeling sleepy.", "factual")],
)
_SHOT_MEAL_2 = _shot(
    _MEAL_Q, _MEAL,
    "If you eat a lot of carbs, your blood sugar spikes and then drops, which can make you "
    "feel sluggish.",
    [("If a person eats a lot of carbs, the person's blood sugar spikes and then drops.",
      "factual"),
     ("A spike and then drop in blood sugar after eating a lot of carbs can make a person feel "
      "sluggish.", "factual")],
)
_SHOT_MEAL_3 = _shot(
    _MEAL_Q, _MEAL, "Personally, I think the best fix is a short walk.",
    [("The author of the answer thinks that the best fix for tiredness after a big meal is a "
      "short walk.", "opinion")],
)
_SHOT_MEAL_4 = _shot(
    _MEAL_Q, _MEAL, "Hope this helps!", [], sentence_type="non_content",
)

_FEWSHOT = {
    "asqa": _SHOT_HALLELUJAH_1 + _SHOT_HALLELUJAH_2 + _SHOT_WIMBLEDON + _SHOT_SKY,
    "eli5": _SHOT_SKY + _SHOT_MEAL_1 + _SHOT_MEAL_2 + _SHOT_MEAL_3 + _SHOT_MEAL_4
            + _SHOT_HALLELUJAH_2,
}


def decompose_messages(dataset, question, context, sentence, must_keep=(), allow_non_content=True):
    return (
        [{"role": "system", "content": _SYSTEM[bool(allow_non_content)]}]
        + _FEWSHOT[dataset]
        + [{"role": "user", "content": decompose_user(question, context, sentence, must_keep)}]
    )


# ------------------------------------------------------------------ qampari

QAMPARI_SYSTEM = """You turn a question and ONE of its correct answers into atomic declarative claims.

Rules:
1. The claims together must state exactly that the given answer is a correct answer to the question: nothing more, nothing less.
2. Usually one claim is enough. If the question combines several independent conditions (e.g. "directed by X and starring Y"), write one claim per condition.
3. Every claim must contain the answer text verbatim and must be understandable on its own (no pronouns, no reference to "the question").
4. If the question asks about a property of unnamed intermediate entities, keep them indefinite ("a member of ...", "a film produced by ...") instead of inventing names.
5. Do not add any fact that is not implied by the question and the answer.

Return only JSON: {"claims": ["...", ...]}"""


def qampari_user(question, answer):
    return f"Question: {question}\nAnswer: {answer}"


def _qa_shot(question, answer, claims):
    return [
        {"role": "user", "content": qampari_user(question, answer)},
        {"role": "assistant", "content": json.dumps({"claims": claims}, ensure_ascii=False)},
    ]


_QAMPARI_FEWSHOT = (
    _qa_shot("Which movies did Christopher Nolan direct?", "Inception",
             ["Christopher Nolan directed the movie Inception."])
    + _qa_shot("Which film was directed by Christopher Nolan and stars Leonardo DiCaprio?",
               "Inception",
               ["Christopher Nolan directed the film Inception.",
                "Leonardo DiCaprio stars in the film Inception."])
    + _qa_shot("In which cities were the members of the band Queen born?", "Stone Town",
               ["A member of the band Queen was born in the city of Stone Town."])
)


def qampari_messages(question, answer):
    return (
        [{"role": "system", "content": QAMPARI_SYSTEM}]
        + _QAMPARI_FEWSHOT
        + [{"role": "user", "content": qampari_user(question, answer)}]
    )


# ------------------------------------------------------------------- judges

ENTAIL_SYSTEM = """You are a strict natural language inference judge.
Decide whether the hypothesis is fully supported by the premise alone.
"entailed" is true only if every piece of information in the hypothesis (entities, numbers, dates, negation, hedges, attribution) is stated or directly implied by the premise. Pronouns in the hypothesis may be resolved with the premise. Do not use outside knowledge.
Return only JSON: {"entailed": true | false}"""


def entail_messages(premise, hypothesis):
    return [
        {"role": "system", "content": ENTAIL_SYSTEM},
        {"role": "user", "content": f"Premise:\n{premise}\n\nHypothesis:\n{hypothesis}"},
    ]


FORM_SYSTEM = """You check the form of a single claim that will be verified in isolation.

"atomic" is true if the claim states exactly one fact. It is false if the claim can be split into two or more independent claims without changing the meaning (e.g. "X was born in 1950 and died in 2000", "X is a Canadian singer").
A condition, cause, comparison or contrast that must stay together counts as ONE fact (e.g. "If water is heated to 100 C at sea level, it boils", "X is taller than Y", "Both A and B are needed to make C").

"self_contained" is true if a reader who sees only this claim can tell which entity every expression refers to.
It is false when the claim has an unresolved pronoun or a bare definite reference that needs earlier text to identify: "He won in 2019", "The film was written by Patricia Knop" (which film?), "The group finds Andrew" (which group?), "Ethan uses these weapons" (which weapons?).
It is true when the description itself identifies the entity, even if it starts with "the": "The plane crash in season 8 of Grey's Anatomy killed Lexie Grey", "The group that created Eveline is called The Connections", "The first iPhone was launched on June 29, 2007", "The song 'Hallelujah' was written by Leonard Cohen".
Do not require extra background: a person or work referred to by name is self-contained even if the reader may not know who or what it is. The fixed expressions "the author of the answer" and "the person asking the question" are always self-contained. Pronouns that refer to something named inside the same claim, and dummy "it" ("it is raining"), are fine.

Return only JSON: {"atomic": true | false, "self_contained": true | false}"""


def form_messages(claim):
    return [
        {"role": "system", "content": FORM_SYSTEM},
        {"role": "user", "content": f"Claim: {claim}"},
    ]


COVERAGE_SCHEMA = _bool_schema("covered")
COVERAGE_SYSTEM = """You check whether a list of claims covers ONE sentence of an answer.

"covered" is true if every piece of information the sentence gives (facts, numbers, names, qualifiers, conditions, causes, hedges, attribution) is stated by the claims taken together.
The claims are rewritten to stand alone, so they legitimately differ in wording: pronouns and vague references are replaced by what they refer to in the context, a generic "you" becomes "a person" or a role such as "a customer", and "I" becomes "the author of the answer" or a role. Such replacements do not make the sentence uncovered.
"covered" is false if some information in the sentence appears in no claim, or is changed.

Return only JSON: {"covered": true | false}"""


def coverage_messages(context, sentence, claims):
    listing = "\n".join(f"- {c}" for c in claims)
    return [
        {"role": "system", "content": COVERAGE_SYSTEM},
        {"role": "user", "content": f"Context before the sentence:\n{context}\n\n"
                                    f"Sentence:\n{sentence}\n\nClaims:\n{listing}"},
    ]


NUMBER_SCHEMA = _bool_schema("consistent")
NUMBER_SYSTEM = """You check the numbers in a rewrite. You get a source text, one target sentence taken from it, and claims rewritten from that sentence. An automatic check found numbers written differently in the claims and in the target sentence.

"consistent" is true if the claims keep every number, date and quantity of the target sentence with the same value, and use no number that the source does not support. Only the written form may differ, for example "1839-42" -> "1839 to 1842", "1/4" -> "one quarter", "12/19/1998" -> "December 19, 1998", "5%" -> "five percent", "the 90s" -> "the 1990s".
"consistent" is false if a number of the target sentence is dropped, a value is changed, or a claim contains a number that cannot be derived from the source.

Return only JSON: {"consistent": true | false}"""


def number_messages(source, sentence, claims, missing, extra):
    listing = "\n".join(f"- {c}" for c in claims)
    return [
        {"role": "system", "content": NUMBER_SYSTEM},
        {"role": "user", "content":
            f"Source:\n{source}\n\nTarget sentence:\n{sentence}\n\nClaims:\n{listing}\n\n"
            f"Numbers of the target sentence not found in the claims: {', '.join(missing) or 'none'}\n"
            f"Numbers in the claims not found in the source: {', '.join(extra) or 'none'}"},
    ]


NON_CONTENT_SYSTEM = """You decide whether one sentence of an answer carries any information about the topic of the question.
"has_information" is false only for greetings, thanks, edit notes, sign-offs, pure filler ("So..", "Hope this helps!") or a bare question. It is true for anything that states, explains, lists or even fragmentarily mentions something about the topic.
Return only JSON: {"has_information": true | false}"""


def non_content_messages(question, sentence):
    return [
        {"role": "system", "content": NON_CONTENT_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nSentence: {sentence}"},
    ]


ANSWER_PLACEHOLDER = "[ANSWER]"

QA_JUDGE_SYSTEM = """You check whether claims are a faithful declarative rewrite of a question and ONE of its answers.

The question usually has many correct answers; you are shown one of them. The answer is normally hidden behind the placeholder [ANSWER], in the answer line and in the claims: read [ANSWER] as the name of some entity you know nothing about. Take it as given that the answer is correct: do NOT use your own knowledge to decide whether the statement is true or plausible, and do not expect the claims to mention the other answers.

"correct" is true if the claims, read together, state that the answer satisfies the question: every condition in the question is expressed, and nothing beyond the question and the answer is added. Rewording, active/passive voice, singular/plural, word order and a category word taken from the question ("the film [ANSWER]") do not matter.
"correct" is false only if a condition of the question is missing or changed, the claims do not say that the answer is what the question asks for, or the claims add a fact that is in neither the question nor the answer.

Examples:
Question: Who are the members of the band Queen? / Answer: [ANSWER] / Claims: "[ANSWER] is a member of the band Queen." -> true
Question: What ships are registered to the Russian Empire? / Answer: [ANSWER] / Claims: "The ship [ANSWER] is registered to the Russian Empire." -> true
Question: Where did the directors of films produced by Miramax attend school? / Answer: [ANSWER] / Claims: "A director of a film produced by Miramax attended [ANSWER]." -> true
Question: What film was directed by Christopher Nolan with music scored by Hans Zimmer? / Answer: [ANSWER] / Claims: "Christopher Nolan directed the film [ANSWER]." -> false (the music condition is missing)
Question: Which movies did Christopher Nolan direct? / Answer: [ANSWER] / Claims: "Christopher Nolan directed the 2010 movie [ANSWER]." -> false (2010 is added)
Question: Who served as mayor of Springfield? / Answer: [ANSWER] / Claims: "Someone served as mayor of Springfield, according to [ANSWER]." -> false (it does not say that [ANSWER] was the mayor)

Return only JSON: {"correct": true | false}"""


def qa_judge_messages(question, answer, claims):
    listing = "\n".join(f"- {c}" for c in claims)
    return [
        {"role": "system", "content": QA_JUDGE_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nAnswer: {answer}\nClaims:\n{listing}"},
    ]


# ------------------------------------------------------------------- repair

def repair_message(issues):
    lines = "\n".join(f"- {issue}" for issue in issues)
    return (
        "Your previous output has the following problems:\n"
        f"{lines}\n\n"
        "Fix every problem while still following all the rules, and return the complete "
        "corrected JSON for the same input."
    )
