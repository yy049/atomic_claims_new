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


# =========================================================== stage 2: gates
#
# Ask-points (what a question asks for), the answer gate (does a claim answer an
# ask-point), the conflict judge of the fact gate, and helpers of the stability gate.

ASK_POINTS_SCHEMA = {
    "type": "object",
    "properties": {"ask_points": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
    "required": ["ask_points"],
    "additionalProperties": False,
}

ASK_POINTS_SYSTEM = """You break a question down into ask-points: the separate things a complete answer has to tell the asker.

You get the question and the search results a system retrieved for it. The search results are only there to show you what the question can refer to. Do not answer the question, and do not turn facts from the search results into ask-points.

Rules:
1. An ask-point is one self-contained question. Someone who reads only that ask-point must understand what is being asked.
2. A simple question with one reading has exactly one ask-point: the question itself, stated clearly.
3. A question that asks several things ("why ... and how ...", "what is X and when did it start") has one ask-point per thing asked.
4. If the search results show that the question has several distinct readings - different people, works, places, editions, time periods or senses behind the same words - give one ask-point per reading and name the reading explicitly. Only use readings that actually appear in the search results.
5. A question that asks for a list ("which films ...", "who are the members of ...") is ONE ask-point, however many items the list has. Keep all of its conditions inside that ask-point.
6. Do not add ask-points for background, definitions or details nobody asked for. Give between 1 and {max_points} ask-points.

Return only JSON: {{"ask_points": ["...", "..."]}}"""


def format_docs(docs):
    return "\n".join(f"[{doc.idx}] {doc.title}: {doc.text}" for doc in docs)


def ask_points_user(question, docs):
    return f"Question: {question}\n\nSearch results:\n{format_docs(docs)}"


class _Doc:      # few-shot documents only need the three fields format_docs reads
    def __init__(self, idx, title, text):
        self.idx, self.title, self.text = idx, title, text


def _ask_shot(question, docs, ask_points):
    docs = [_Doc(i, title, text) for i, (title, text) in enumerate(docs, 1)]
    return [
        {"role": "user", "content": ask_points_user(question, docs)},
        {"role": "assistant", "content": json.dumps({"ask_points": ask_points}, ensure_ascii=False)},
    ]


_ASK_FEWSHOT = (
    _ask_shot(
        "Who played the Joker in Batman?",
        [("Batman (1989 film)", "Batman is a 1989 superhero film directed by Tim Burton. Jack "
                                "Nicholson plays the Joker opposite Michael Keaton's Batman."),
         ("The Dark Knight", "The Dark Knight is a 2008 film directed by Christopher Nolan. Heath "
                             "Ledger's performance as the Joker won a posthumous Academy Award."),
         ("Gotham City", "Gotham City is the fictional home of Batman in DC Comics.")],
        ["Who played the Joker in the 1989 film Batman?",
         "Who played the Joker in the 2008 film The Dark Knight?"])
    + _ask_shot(
        "why do we get tired after a big meal and does coffee help",
        [("Postprandial somnolence", "Postprandial somnolence is a state of drowsiness after a "
                                     "meal. Blood flow to the digestive tract increases."),
         ("Caffeine", "Caffeine blocks adenosine receptors and temporarily wards off drowsiness.")],
        ["Why do people get tired after eating a big meal?",
         "Does drinking coffee help against tiredness after a big meal?"])
    + _ask_shot(
        "Which films directed by Christopher Nolan star Leonardo DiCaprio?",
        [("Inception", "Inception is a 2010 film written and directed by Christopher Nolan, "
                       "starring Leonardo DiCaprio as a professional thief."),
         ("Christopher Nolan", "Nolan's films include Memento, The Prestige, Interstellar and "
                               "Oppenheimer.")],
        ["Which films were directed by Christopher Nolan and star Leonardo DiCaprio?"])
    + _ask_shot(
        "how does a microwave oven heat food?",
        [("Microwave oven", "A microwave oven heats food by exposing it to electromagnetic "
                            "radiation, which makes polar molecules such as water rotate."),
         ("Convection oven", "A convection oven has fans that circulate hot air around food.")],
        ["How does a microwave oven heat food?"])
)


def ask_points_messages(question, docs, max_points=6):
    return (
        [{"role": "system", "content": ASK_POINTS_SYSTEM.format(max_points=max_points)}]
        + _ASK_FEWSHOT
        + [{"role": "user", "content": ask_points_user(question, docs)}]
    )


ANSWER_GATE_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "hits": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["reason", "hits"],
    "additionalProperties": False,
}

ANSWER_GATE_SYSTEM = """You decide whether one claim helps to answer a question.

You get the question, its ask-points (the separate things the question asks, numbered) and one claim. Take the claim as true; do not judge whether it is correct.

The claim HITS an ask-point if it gives the answer to that ask-point, or a part of that answer: one item of a requested list, one step or one cause in a requested explanation, the requested name, date, place or number.
The claim does NOT hit an ask-point if it only gives background: what or who something is, facts about things mentioned along the way, history or detail the ask-point does not ask for, or remarks about the person answering.

Examples
Question: Who played the Joker in Batman?
Ask-points: 1. Who played the Joker in the 1989 film Batman? 2. Who played the Joker in the 2008 film The Dark Knight?
Claim: Heath Ledger played the Joker in The Dark Knight. -> {"reason": "Names the actor asked for in ask-point 2.", "hits": [2]}
Claim: The Dark Knight was directed by Christopher Nolan. -> {"reason": "The director is not asked for.", "hits": []}
Claim: Heath Ledger won a posthumous Academy Award for playing the Joker. -> {"reason": "The award is background; the actor's identity is not what this claim adds.", "hits": []}

Question: Why do people get tired after eating a big meal?
Ask-points: 1. Why do people get tired after eating a big meal?
Claim: After a big meal, the body sends more blood to the digestive system. -> {"reason": "States one cause of the tiredness.", "hits": [1]}
Claim: Digestion begins in the mouth. -> {"reason": "General background, not a cause of tiredness.", "hits": []}

Return only JSON: {"reason": "<one short sentence>", "hits": [<numbers of the ask-points hit; empty if none>]}"""


def answer_gate_messages(question, ask_points, claim):
    listing = "\n".join(f"{n}. {point}" for n, point in enumerate(ask_points, 1))
    return [
        {"role": "system", "content": ANSWER_GATE_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nAsk-points:\n{listing}\nClaim: {claim}"},
    ]


CONFLICT_SCHEMA = {
    "type": "object",
    "properties": {
        "contradicts": {"type": "boolean"},
        "type": {"type": "string", "enum": ["number", "time", "entity", "negation", "other", "none"]},
        "evidence": {"type": "string"},
    },
    "required": ["contradicts", "type", "evidence"],
    "additionalProperties": False,
}

CONFLICT_SYSTEM = """You check whether a document contradicts a claim.

"contradicts" is true only if the document and the claim cannot both be true: about the same entity and the same matter, the document states something incompatible with the claim.
Give the kind of conflict in "type":
- "number": a different quantity, amount or count
- "time": a different date, year or order of events
- "entity": a different person, organisation, place or thing in the same role
- "negation": the document says the opposite (it did not happen / is not the case)
- "other": any other direct incompatibility
"contradicts" is false, with type "none", if the document simply does not mention the claim, talks about a different entity, edition or period, or is merely less specific.

Copy into "evidence" the few words of the document that conflict with the claim (empty when there is no conflict).

Return only JSON: {"contradicts": true | false, "type": "...", "evidence": "..."}"""


def format_passage(doc):
    """One document as an NLI premise, in the form ALCE and Trust-Score use."""
    return f"Title: {doc.title}\n{doc.text}"


def conflict_messages(doc, claim):
    return [
        {"role": "system", "content": CONFLICT_SYSTEM},
        {"role": "user", "content": f"Document:\n{format_passage(doc)}\n\nClaim:\n{claim}"},
    ]


PARAPHRASE_SCHEMA = {
    "type": "object",
    "properties": {"paraphrases": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
    "required": ["paraphrases"],
    "additionalProperties": False,
}

PARAPHRASE_SYSTEM = """Rewrite the question in {n} different ways.
Every rewrite must ask exactly the same thing: the same entities, conditions and scope, nothing added and nothing left out. Change only the wording and the word order. Do not answer the question.
Return only JSON: {{"paraphrases": ["...", ...]}}"""


def paraphrase_messages(question, n):
    return [
        {"role": "system", "content": PARAPHRASE_SYSTEM.format(n=n)},
        {"role": "user", "content": f"Question: {question}"},
    ]


MATCH_SCHEMA = {
    "type": "object",
    "properties": {"matches": {"type": "array", "items": {"type": "integer"}}},
    "required": ["matches"],
    "additionalProperties": False,
}

MATCH_SYSTEM = """You compare two lists of sub-questions of the same question: reference sub-questions and candidate ask-points.
For each reference sub-question, give the number of the candidate ask-point that asks for the same information under the same reading of the question, or 0 if no candidate does. A candidate may be used for several reference sub-questions only if it really covers each of them.
Return only JSON: {"matches": [<one number per reference sub-question, in order>]}"""


def match_messages(question, references, ask_points):
    refs = "\n".join(f"{n}. {text}" for n, text in enumerate(references, 1))
    points = "\n".join(f"{n}. {text}" for n, text in enumerate(ask_points, 1))
    return [
        {"role": "system", "content": MATCH_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nReference sub-questions:\n{refs}\n\n"
                                    f"Candidate ask-points:\n{points}"},
    ]
