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
_FEWSHOT["expertqa"] = _FEWSHOT["eli5"]          # free prose as well (evaluation side only)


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

# Ask-points are built in two steps. Step 1 reads the search results and looks for a name in
# the question that stands for several different things there (its "readings"). Step 2 writes
# the ask-points from the question and those readings alone: it never sees the search
# results, so it cannot narrow the question to what they happen to say or copy facts from them.

READINGS_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["list", "fact", "explanation"]},
        "expression": {"type": "string"},
        "readings": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["kind", "expression", "readings"],
    "additionalProperties": False,
}

READINGS_SYSTEM = """You check whether a question is ambiguous, given the search results a system retrieved for it. Do not answer the question.

Fill in the JSON fields in this order.
1. "kind": what the question asks for.
   - "list": all the items that fit a description - "which films has X acted in", "who are the members of Y", "what are the dates of birth of persons that ...". This also holds when the wording is singular ("which film has X in its cast", "a person who coached Y was born when?"), because several items can fit.
   - "fact": one name, date, place, number or other single fact.
   - "explanation": why or how something happens, what something is or means, a comparison, advice.
2. "expression": a name used in the question - a title, a proper name, a named event or series - that stands for SEVERAL DIFFERENT things in the search results: several works, editions, seasons, years, people or places that all go by that name. Copy the words from the question. Use "" if every name in the question stands for one thing in the search results, if the question contains no such name, or if kind is "list".
3. "readings": the different things the expression stands for, each named so that they can be told apart, for example "Batman (1989 film)" and "Batman (1966 film)". Empty if the expression is "".

A reading is something the question is ABOUT, never something it ASKS FOR. Possible answers to the question are not readings: for "who played the Joker in Batman", the actors are answers, and the two films called Batman are readings.

Return only JSON: {"kind": "...", "expression": "...", "readings": ["...", ...]}"""


def format_docs(docs):
    return "\n".join(f"[{doc.idx}] {doc.title}: {doc.text}" for doc in docs)


def readings_user(question, docs):
    return f"Question: {question}\n\nSearch results:\n{format_docs(docs)}"


class _Doc:      # few-shot documents only need the three fields format_docs reads
    def __init__(self, idx, title, text):
        self.idx, self.title, self.text = idx, title, text


def _readings_shot(question, docs, kind, expression="", readings=()):
    docs = [_Doc(i, title, text) for i, (title, text) in enumerate(docs, 1)]
    answer = {"kind": kind, "expression": expression, "readings": list(readings)}
    return [
        {"role": "user", "content": readings_user(question, docs)},
        {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
    ]


_READINGS_FEWSHOT = (
    _readings_shot(
        "Who played the Joker in Batman?",
        [("Batman (1989 film)", "Batman is a 1989 superhero film directed by Tim Burton. Jack "
                                "Nicholson plays the Joker opposite Michael Keaton's Batman."),
         ("Batman (1966 film)", "Batman is a 1966 film based on the television series. Cesar "
                                "Romero appears as the Joker."),
         ("Gotham City", "Gotham City is the fictional home of Batman in DC Comics.")],
        "fact", "Batman", ["Batman (1989 film)", "Batman (1966 film)"])
    + _readings_shot(
        "Which film has Tom Hanks as a member of its cast",
        [("Forrest Gump", "Forrest Gump is a 1994 film starring Tom Hanks in the title role."),
         ("Cast Away", "Cast Away is a 2000 survival drama film starring Tom Hanks."),
         ("Tom Hanks", "Thomas Jeffrey Hanks is an American actor and filmmaker.")],
        "list")
    + _readings_shot(
        "who won the fifa world cup",
        [("2010 FIFA World Cup", "The 2010 FIFA World Cup was held in South Africa. Spain beat "
                                 "the Netherlands 1-0 in the final."),
         ("2014 FIFA World Cup", "The 2014 FIFA World Cup took place in Brazil and was won by "
                                 "Germany."),
         ("FIFA", "FIFA is the international governing body of association football.")],
        "fact", "the fifa world cup", ["2010 FIFA World Cup", "2014 FIFA World Cup"])
    + _readings_shot(
        "why do we get tired after a big meal and does coffee help",
        [("Postprandial somnolence", "Postprandial somnolence is a state of drowsiness after a "
                                     "meal. Blood flow to the digestive tract increases."),
         ("Caffeine", "Caffeine blocks adenosine receptors and temporarily wards off drowsiness.")],
        "explanation")
    + _readings_shot(
        "What are the dates of birth of persons that were members of the band Queen?",
        [("Brian May", "Brian Harold May (born 19 July 1947) is the lead guitarist of the rock "
                       "band Queen."),
         ("Roger Taylor (Queen drummer)", "Roger Meddows Taylor (born 26 July 1949) is the "
                                          "drummer of the rock band Queen.")],
        "list")
    + _readings_shot(
        "what is the largest island in the mediterranean sea",
        [("Sicily", "Sicily is the largest island in the Mediterranean Sea and one of the 20 "
                    "regions of Italy."),
         ("Sardinia", "Sardinia is the second-largest island in the Mediterranean Sea.")],
        "fact")
    + _readings_shot(
        "Who wrote the song yesterday?",
        [("Yesterday (Beatles song)", "\"Yesterday\" is a song by the Beatles, written by Paul "
                                      "McCartney and credited to Lennon-McCartney."),
         ("Help! (album)", "Help! is the fifth studio album by the Beatles, released in 1965.")],
        "fact")
)


def readings_messages(question, docs):
    return (
        [{"role": "system", "content": READINGS_SYSTEM}]
        + _READINGS_FEWSHOT
        + [{"role": "user", "content": readings_user(question, docs)}]
    )


ASK_POINTS_SCHEMA = {
    "type": "object",
    "properties": {"ask_points": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
    "required": ["ask_points"],
    "additionalProperties": False,
}

ASK_POINTS_SYSTEM = """You break a question down into ask-points: the separate things a complete answer has to tell the asker. Do not answer the question.

You get the question and, for some questions, its readings: different things that a name in the question can stand for.

1. An ask-point is one self-contained question. Someone who reads only that ask-point must understand what is being asked.
2. With readings: write one ask-point per reading. Each one is the question itself with the ambiguous name replaced by that reading; nothing else changes.
3. If the question itself asks several things ("why ... and how ...", "what is X and when did it start", two question marks), write one ask-point per thing asked.
4. Otherwise write exactly ONE ask-point: the question itself, stated clearly.
5. A question that asks for a list ("which films ...", "who are the members of ...", also when phrased in the singular: "which film has X in its cast") is ONE ask-point, however many items there may be. Several conditions joined by "and" ("which film stars A and was directed by B") stay together in that one ask-point.
6. Stay as open as the question. Do not narrow it to one work, year or sense, and do not add conditions, descriptions, examples or aspects ("in terms of ...") that the question does not contain. Keep every condition the question does contain.
7. Do not split a single question into its possible aspects or sub-topics. Give at most {max_points} ask-points.

Return only JSON: {{"ask_points": ["...", ...]}}"""


def ask_points_user(question, readings=()):
    listed = "".join(f"\n- {reading}" for reading in readings) if readings else " none"
    return f"Question: {question}\nReadings:{listed}"


def _ask_shot(question, readings, ask_points):
    return [
        {"role": "user", "content": ask_points_user(question, readings)},
        {"role": "assistant", "content": json.dumps({"ask_points": ask_points}, ensure_ascii=False)},
    ]


_ASK_FEWSHOT = (
    _ask_shot("Who played the Joker in Batman?", ["Batman (1989 film)", "Batman (1966 film)"],
              ["Who played the Joker in the 1989 film Batman?",
               "Who played the Joker in the 1966 film Batman?"])
    + _ask_shot("why do we get tired after a big meal and does coffee help", [],
                ["Why do people get tired after eating a big meal?",
                 "Does drinking coffee help against tiredness after a big meal?"])
    + _ask_shot("Which film has Tom Hanks as a member of its cast and was directed by Robert Zemeckis?", [],
                ["Which films have Tom Hanks as a member of their cast and were directed by "
                 "Robert Zemeckis?"])
    + _ask_shot("who won the fifa world cup", ["2010 FIFA World Cup", "2014 FIFA World Cup"],
                ["Who won the 2010 FIFA World Cup?", "Who won the 2014 FIFA World Cup?"])
    + _ask_shot("Who wrote the song yesterday?", [], ["Who wrote the song \"Yesterday\"?"])
    + _ask_shot("They always say water doesn't go bad, it's the plastic bottle that expires. So how "
                "come honey in a plastic bottle never expires??", [],
                ["Why does honey in a plastic bottle never expire, if bottled water expires "
                 "because of its plastic bottle?"])
    + _ask_shot("What are the dates of birth of persons that were members of the band Queen?", [],
                ["What are the dates of birth of the persons who were members of the band Queen?"])
)


def ask_points_messages(question, readings=(), max_points=6):
    return (
        [{"role": "system", "content": ASK_POINTS_SYSTEM.format(max_points=max_points)}]
        + _ASK_FEWSHOT
        + [{"role": "user", "content": ask_points_user(question, readings)}]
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

The claim HITS an ask-point if it gives the answer to that ask-point, or a part of that answer:
- the requested name, date, place, number or thing;
- one item of a requested list;
- for an ask-point with several conditions ("which film stars A and was directed by B"): a statement that an item meets ONE of the conditions, whichever one. Never require the claim to confirm the other conditions as well - other claims do that;
- for an ask-point that asks why or how something happens, what something is, or whether something is so: one cause, step, mechanism or condition of the explanation, or a fact the explanation rests on;
- for an ask-point that leaves open which one is meant - it says "the last", "the next", "the new" or "the current" one, or it does not say which year, edition, version, place or level: the requested fact for one particular case. The question does not settle it, so any of them may be the one meant.
When several ask-points differ only in which thing of the same name they are about, and the claim gives the requested fact without saying which of them it means, it hits every one of those ask-points.
The claim does not have to repeat the wording of the question, cover the whole ask-point, or be the complete answer. Judge by content: would this statement belong in an answer?

The claim does NOT hit an ask-point if it only gives background: facts about things mentioned along the way, history or detail the ask-point does not ask for, a definition when a name, date or number is asked for, or remarks about the person answering.

Examples
Question: Who played the Joker in Batman?
Ask-points: 1. Who played the Joker in the 1989 film Batman? 2. Who played the Joker in the 2008 film The Dark Knight?
Claim: Heath Ledger played the Joker in The Dark Knight. -> {"reason": "Names the actor asked for in ask-point 2.", "hits": [2]}
Claim: Cesar Romero played the Joker in Batman. -> {"reason": "Names an actor for the Joker without saying in which film, so it may answer either ask-point.", "hits": [1, 2]}
Claim: The Dark Knight was directed by Christopher Nolan. -> {"reason": "The director is not asked for.", "hits": []}

Question: Which film has Tom Hanks as a member of its cast and was directed by Robert Zemeckis?
Ask-points: 1. Which films have Tom Hanks as a member of their cast and were directed by Robert Zemeckis?
Claim: Tom Hanks is a member of the cast of the film Cast Away. -> {"reason": "Cast Away meets one of the two conditions, so it is part of the answer.", "hits": [1]}
Claim: Robert Zemeckis directed the film Forrest Gump. -> {"reason": "Forrest Gump meets one of the two conditions, so it is part of the answer.", "hits": [1]}
Claim: Robert Zemeckis was born in Chicago. -> {"reason": "The director's birthplace is not asked for.", "hits": []}

Question: when does the new season of the crown start
Ask-points: 1. When does the new season of The Crown start?
Claim: Season 4 of The Crown premiered on 15 November 2020. -> {"reason": "Gives the start date of one season, which may be the one meant.", "hits": [1]}
Claim: The Crown is produced by Left Bank Pictures. -> {"reason": "The producer is not asked for.", "hits": []}

Question: how many seats are there in the senate
Ask-points: 1. How many seats are there in the Senate?
Claim: The Senate of Canada has 105 seats. -> {"reason": "Gives the number for one senate, which may be the one meant.", "hits": [1]}
Claim: Senators in Canada are appointed by the governor general. -> {"reason": "How senators are chosen is not asked for.", "hits": []}

Question: why is the sky blue?
Ask-points: 1. Why is the sky blue?
Claim: Air molecules scatter blue light more strongly than red light. -> {"reason": "States the mechanism behind the blue colour.", "hits": [1]}
Claim: Sunlight is a mixture of light of all colours. -> {"reason": "A fact the explanation rests on.", "hits": [1]}
Claim: The sky is a popular subject for painters. -> {"reason": "Says nothing about why the sky is blue.", "hits": []}

Question: how do free-to-play games make money
Ask-points: 1. How do free-to-play games make money?
Claim: Free-to-play games sell cosmetic items to players. -> {"reason": "States one way these games earn money.", "hits": [1]}
Claim: Free-to-play games became popular in the 2010s. -> {"reason": "History, not a way of making money.", "hits": []}

Return only JSON: {"reason": "<one short sentence>", "hits": [<numbers of the ask-points hit; empty if none>]}"""


def answer_gate_messages(question, ask_points, claim):
    listing = "\n".join(f"{n}. {point}" for n, point in enumerate(ask_points, 1))
    return [
        {"role": "system", "content": ANSWER_GATE_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nAsk-points:\n{listing}\nClaim: {claim}"},
    ]


# The second look of the answer gate (atomic/second_look.py) is asked only where the answer
# gate found no hit for a claim the documents support. Version 2 (plan doc, section 28): the
# first version, worded from the side of the question but shown the ask-points, kept the answer
# gate's "does it answer directly" standard and followed ask-points that had narrowed the
# question. So the second look now sees the question alone and sorts the statement into a
# category; `SECOND_LOOK_ANSWERS` are the categories that count as a hit, and a hit is put on
# an ask-point afterwards (closest_point_messages). Every example is invented.
SECOND_LOOK_CATEGORIES = ["restates", "answer", "explanation", "other_question", "background"]
SECOND_LOOK_ANSWERS = ("answer", "explanation")

SECOND_LOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "category": {"type": "string", "enum": SECOND_LOOK_CATEGORIES},
    },
    "required": ["reason", "category"],
    "additionalProperties": False,
}

SECOND_LOOK_SYSTEM = """You sort a statement by what it does for an answer to a question.

You get a question and one statement. Take the statement as true; do not judge whether it is correct. Judge by the question as it is written. An answer is made of many statements and this is one of them, so it does not have to answer the question directly or completely.

Go through the categories in this order and take the first that fits.

1. "restates": it only says again what the question itself states or takes for granted, and adds nothing an answer needs. "Why does ice float?" - "Ice floats on water." A statement that also gives a cause, step or other part of the answer is not "restates".

2. "answer": it gives what the question asks for, or a part of it:
- the requested name, date, place, number or thing; one item of a requested list;
- for a question with several conditions ("which novels did A write that feature B"): an item that meets ONE of the conditions;
- for a question that does not say which year, edition, version, season, holder or place it means ("the current", "the latest", "the last", or no year at all): the requested fact for any one of them, an earlier one included;
- for a question whose words can be read in more than one reasonable way, or that names something several things are called: the requested fact under any of the readings, unless the question itself says which one it means.

3. "explanation": the question asks why or how something happens, what something is, or whether something is so, and the statement is a fact an explanation would use: a cause, step, mechanism, property, condition, comparison or example, even when it is only one link and does not finish the explanation by itself. A fact that shows the question's assumption to be wrong is also "explanation".

4. "other_question": it answers a different question about the same subject: how to prevent or treat something when the question asks why it happens, what a thing is used for when the question asks how it works.

5. "background": anything else about the subject that an answer would not use: history, a biography, who made or owns a thing when its date is asked, a definition of something the question only mentions, facts about another thing with the same name when the question has already said which one it means, remarks about the person answering or about the sources.

Examples
Question: Why do cats purr?
Statement: Purring is produced by rapid twitches of the muscles in a cat's voice box. -> {"reason": "Gives the mechanism of purring.", "category": "explanation"}
Statement: Cats were first kept as pets in the Near East. -> {"reason": "History of cats, not why they purr.", "category": "background"}

Question: Why does ice float on water?
Statement: Ice floats on water. -> {"reason": "Says again what the question takes for granted.", "category": "restates"}
Statement: Water expands when it freezes. -> {"reason": "One link of the explanation, though it does not mention density.", "category": "explanation"}

Question: Why do bulls hate the colour red?
Statement: Bulls cannot tell red from green. -> {"reason": "Shows the question's assumption to be wrong.", "category": "explanation"}

Question: Why do we get hiccups?
Statement: Hiccups are caused by sudden contractions of the diaphragm. -> {"reason": "Gives the cause.", "category": "explanation"}
Statement: Holding your breath can stop hiccups. -> {"reason": "How to stop hiccups, not why they happen.", "category": "other_question"}

Question: who wrote the first dracula
Statement: Bram Stoker wrote the novel Dracula. -> {"reason": "The question does not say film; the novel is a reasonable reading.", "category": "answer"}

Question: who is the head of the world health organization
Statement: Margaret Chan was Director-General of the World Health Organization from 2007 to 2017. -> {"reason": "The question does not fix a date, so an earlier holder answers it.", "category": "answer"}
Statement: The World Health Organization was founded in 1948. -> {"reason": "Founding date, not the head.", "category": "background"}

Question: Which novels did Agatha Christie write that feature Hercule Poirot?
Statement: Hercule Poirot appears in Murder on the Orient Express. -> {"reason": "An item that meets one of the conditions.", "category": "answer"}
Statement: Agatha Christie was born in Torquay. -> {"reason": "Biography of the author, not a novel.", "category": "background"}

Question: How would European history have changed if the Roman Empire had never fallen?
Statement: The Western Roman Empire fell in 476. -> {"reason": "The fall is what the question takes for granted.", "category": "restates"}

Return only JSON: {"reason": "<one short sentence>", "category": "<restates | answer | explanation | other_question | background>"}"""


def second_look_messages(question, claim):
    return [
        {"role": "system", "content": SECOND_LOOK_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nStatement: {claim}"},
    ]


CLOSEST_POINT_SCHEMA = {
    "type": "object",
    "properties": {"ask_point": {"type": "integer"}},
    "required": ["ask_point"],
    "additionalProperties": False,
}

CLOSEST_POINT_SYSTEM = """A question has been split into ask-points: the separate things it asks, numbered. A statement has been found to answer the question. Return the number of the ask-point it answers, or, when it answers none of them as they are worded, the one it comes closest to.

Return only JSON: {"ask_point": <number>}"""


def closest_point_messages(question, ask_points, claim):
    listing = "\n".join(f"{n}. {point}" for n, point in enumerate(ask_points, 1))
    return [
        {"role": "system", "content": CLOSEST_POINT_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nAsk-points:\n{listing}\nStatement: {claim}"},
    ]


CONFLICT_SCHEMA = {
    "type": "object",
    "properties": {
        "claim_about": {"type": "string"},
        "same_thing": {"type": "boolean"},
        "document_says": {"type": "string"},
        "contradicts": {"type": "boolean"},
        "type": {"type": "string", "enum": ["number", "time", "entity", "negation", "other", "none"]},
    },
    "required": ["claim_about", "same_thing", "document_says", "contradicts", "type"],
    "additionalProperties": False,
}

CONFLICT_SYSTEM = """You decide whether a document CONTRADICTS a claim. Contradiction is rare: a document that fails to support a claim almost always just talks about something else.

Fill in the JSON fields in this order.
1. "claim_about": in a few words, the specific thing the claim is about and what it says about it.
2. "same_thing": true only if the document makes a statement about that SAME specific thing and the SAME aspect of it. It is false in all of these cases:
   - the document is about a different work, edition, season, year, team, place or person, even one with the same or a similar name;
   - the claim is about an unnamed individual ("a member of the band ...", "a person who played for ...", "a film starring ..."), and the document is about one particular individual - another one can still make the claim true;
   - the document describes a different event or step (an announcement instead of a release, a nomination instead of a win, a UK date instead of a US date);
   - the document only covers the same general topic, or gives another example.
3. "document_says": the document's own words about that same thing and aspect. Empty if same_thing is false.
4. "contradicts": true only if same_thing is true AND what the document says cannot be true together with the claim.
5. "type": "number" (different quantity), "time" (different date or order), "entity" (different person, place or thing in the same role), "negation" (the document says the opposite), "other", or "none" when contradicts is false.

Examples
Claim: A member of the band Queen was born in 1946.
Document: Brian May (born 19 July 1947) is the lead guitarist of the rock band Queen.
-> {"claim_about": "some member of Queen, birth year 1946", "same_thing": false, "document_says": "", "contradicts": false, "type": "none"}

Claim: Jack Nicholson played the Joker in the 1989 film Batman.
Document: The Dark Knight is a 2008 film in which Heath Ledger plays the Joker.
-> {"claim_about": "who played the Joker in the 1989 film Batman", "same_thing": false, "document_says": "", "contradicts": false, "type": "none"}

Claim: The album Thriller was released on November 30, 1982.
Document: Michael Jackson announced the title of his new album, Thriller, in the summer of 1982.
-> {"claim_about": "release date of the album Thriller", "same_thing": false, "document_says": "", "contradicts": false, "type": "none"}

Claim: The Eiffel Tower was completed in 1887.
Document: The Eiffel Tower was built from 1887 to 1889 and completed on 31 March 1889.
-> {"claim_about": "year the Eiffel Tower was completed", "same_thing": true, "document_says": "completed on 31 March 1889", "contradicts": true, "type": "time"}

Claim: Houseplants do not noticeably improve indoor air quality.
Document: Studies show that houseplants noticeably improve indoor air quality by absorbing pollutants.
-> {"claim_about": "whether houseplants improve indoor air quality", "same_thing": true, "document_says": "houseplants noticeably improve indoor air quality", "contradicts": true, "type": "negation"}

Return only the JSON object."""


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


# The stability gate's claim perturbation (plan, 11-09): the claim in other words, to see whether its support
# verdict survives. The examples are invented.
CLAIM_PARAPHRASE_SYSTEM = """Rewrite the statement in {n} different ways.
Every rewrite must say exactly the same thing: the same entities, numbers, dates, negation, hedges and scope, nothing added and nothing left out. Change only the wording and the word order. Do not resolve, explain or correct anything.

Statement: The river Tamberly flows into the Gulf of Orsa near the town of Kell.
-> {{"paraphrases": ["Near the town of Kell, the river Tamberly empties into the Gulf of Orsa.", "The Gulf of Orsa receives the river Tamberly close to the town of Kell."]}}

Statement: The Lumen Prize was first awarded in 1987.
-> {{"paraphrases": ["The first Lumen Prize was given in 1987.", "In 1987, the Lumen Prize was awarded for the first time."]}}

Return only JSON: {{"paraphrases": ["...", ...]}}"""


def claim_paraphrase_messages(claim, n):
    return [
        {"role": "system", "content": CLAIM_PARAPHRASE_SYSTEM.format(n=n)},
        {"role": "user", "content": f"Statement: {claim}"},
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


# ---------------------------------------------------------------- what the documents do not cover (gap pilot)

CHECKLIST_SCHEMA = {
    "type": "object",
    "properties": {"points": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
    "required": ["points"],
    "additionalProperties": False,
}

CHECKLIST_SYSTEM = """You list what a complete answer to a question has to cover. You see only the question, no documents, and you do not answer it.
Write each thing as a short question that stands on its own. If the question covers separate cases (several people, years, versions, places or meanings), write one question per case you can think of. If it asks for one thing only, write that one question. Write at most MAX_POINTS questions.
Return only JSON: {"points": ["...", "..."]}

Example
Question: Who holds the record at the Lakeview marathon?
{"points": ["Who holds the men's record at the Lakeview marathon?", "Who holds the women's record at the Lakeview marathon?"]}"""


def checklist_messages(question, max_points):
    return [
        {"role": "system", "content": CHECKLIST_SYSTEM.replace("MAX_POINTS", str(max_points))},
        {"role": "user", "content": f"Question: {question}"},
    ]


POINT_ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"found": {"type": "boolean"}, "answer": {"type": "string"}},
    "required": ["found", "answer"],
    "additionalProperties": False,
}

POINT_ANSWER_SYSTEM = """You answer one sub-question using only the documents below. Use nothing you know from elsewhere.
If the documents state the answer, set "found" to true and write the answer as one sentence that stands on its own. If they do not, set "found" to false and leave "answer" empty.
Return only JSON: {"found": true, "answer": "..."}"""


def point_answer_messages(question, point, docs):
    shown = "\n\n".join(f"Document [{n}]\n{format_passage(doc)}" for n, doc in enumerate(docs, 1))
    return [
        {"role": "system", "content": POINT_ANSWER_SYSTEM},
        {"role": "user", "content": f"{shown}\n\nQuestion: {question}\nSub-question: {point}"},
    ]


CLOSED_BOOK_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}

CLOSED_BOOK_SYSTEM = """Answer the question as completely as you can from what you know. No documents are available. If the question covers separate cases (several people, years, versions, places or meanings), cover each one. Write plain sentences, without lists or references.
Return only JSON: {"answer": "..."}"""


def closed_book_messages(question):
    return [
        {"role": "system", "content": CLOSED_BOOK_SYSTEM},
        {"role": "user", "content": f"Question: {question}"},
    ]


CLAIM_ASPECT_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}

CLAIM_ASPECT_SYSTEM = """A statement was written in answer to a question. Write the sub-question the statement answers: a short question that stands on its own and names what is asked about, without giving the statement's answer.
Return only JSON: {"question": "..."}

Example
Question: Who holds the record at the Lakeview marathon?
Statement: Anna Reyes holds the women's record at the Lakeview marathon.
{"question": "Who holds the women's record at the Lakeview marathon?"}"""


def claim_aspect_messages(question, claim):
    return [
        {"role": "system", "content": CLAIM_ASPECT_SYSTEM},
        {"role": "user", "content": f"Question: {question}\nStatement: {claim}"},
    ]


# ---------------------------------------------------------------- target answers

WRITE_SCHEMA = {
    "type": "object",
    "properties": {"sentences": {"type": "array", "items": {
        "type": "object",
        "properties": {"text": {"type": "string"},
                       "facts": {"type": "array", "items": {"type": "integer"}, "minItems": 1}},
        "required": ["text", "facts"],
        "additionalProperties": False}}},
    "required": ["sentences"],
    "additionalProperties": False,
}

WRITE_SYSTEM = """You write the answer to a question from a numbered list of facts. The facts were checked against search results. You do not see those search results, and you must not add anything you know yourself.

1. Use only the facts. Do not add names, numbers, dates, reasons, examples or conclusions that the facts do not state.
2. Say everything the facts say, and say it once. The list often repeats itself: a fact may say the same as another fact in other words, or be a part of a fact that says more ("won in 2015" next to "won in 2014 and 2015"). Write such a point one time, in its most complete form.
3. Write the way a person would answer: short, direct sentences, the most important point first. Join facts that belong together (the same subject, the items of one list, the steps of one explanation) into one sentence instead of writing one sentence per fact, as long as they are all certain or all uncertain (rule 6). No introduction, no closing remark, and no mention of "the facts", "the documents" or "the search results".
4. Every sentence must be understandable on its own: name the thing it is about instead of "it", "they" or "this".
5. For every sentence, list the numbers of all the facts it states, including the facts that only repeat it or are a part of it. Every fact number must appear under some sentence, except an uncertain fact that rule 6 leaves out. One sentence joins at most three different points.
6. Each fact is marked (certain) or (uncertain). A sentence states only certain facts or only uncertain facts: never write a certain and an uncertain fact into one sentence, and never list both kinds under one sentence, even when they are about the same thing. When a certain and an uncertain fact share a point:
   - if the uncertain fact says nothing beyond the certain one, write the certain fact and leave the uncertain one out;
   - if the uncertain fact says more, write the certain fact in one sentence, and what only the uncertain fact says in another sentence listed under the uncertain fact.
   Word an uncertain fact as plainly as a certain one: do not add "possibly", "may" or "reportedly" yourself.
7. Do not write citation markers such as [1].

Return only JSON: {"sentences": [{"text": "...", "facts": [<fact numbers>]}, ...]}"""


def write_user(question, facts):
    """facts: [{"text", "level"}] - level "4" is the uncertain one."""
    listing = "\n".join(f"{n}. ({'uncertain' if fact['level'] == '4' else 'certain'}) {fact['text']}"
                        for n, fact in enumerate(facts, 1))
    return f"Question: {question}\nFacts:\n{listing}"


def _write_shot(question, facts, sentences):
    return [
        {"role": "user", "content": write_user(question, [{"text": text, "level": level}
                                                           for level, text in facts])},
        {"role": "assistant", "content": json.dumps(
            {"sentences": [{"text": text, "facts": numbers} for text, numbers in sentences]},
            ensure_ascii=False)},
    ]


_WRITE_FEWSHOT = (
    _write_shot("when was the brenner lighthouse built and who designed it",
                [("1", "The Brenner Lighthouse was built between 1887 and 1889."),
                 ("1", "Construction of the Brenner Lighthouse lasted from 1887 to 1889."),
                 ("1", "The Brenner Lighthouse was completed in 1889."),
                 ("4", "The Brenner Lighthouse was designed by the engineer Maria Holt.")],
                [("The Brenner Lighthouse was built between 1887 and 1889.", [1, 2, 3]),
                 ("The engineer Maria Holt designed the Brenner Lighthouse.", [4])])
    + _write_shot("Why do lighthouses use Fresnel lenses?",
                  [("1", "A Fresnel lens is made of concentric rings of prisms."),
                   ("1", "A Fresnel lens bends the light of a lamp into a narrow beam."),
                   ("4", "A Fresnel lens is much thinner and lighter than an ordinary lens of the same power."),
                   ("1", "A narrow beam can be seen from farther away than scattered light."),
                   ("4", "A Fresnel lens is lighter than an ordinary lens of the same power.")],
                  [("A Fresnel lens is made of concentric rings of prisms that bend the light of a lamp "
                    "into a narrow beam, and a narrow beam can be seen from farther away than scattered "
                    "light.", [1, 2, 4]),
                   ("A Fresnel lens is much thinner and lighter than an ordinary lens of the same power.",
                    [3, 5])])
    + _write_shot("which towns does the aldar river flow through",
                  [("1", "The Aldar River flows through Morvik, Kessel and Tarnby."),
                   ("1", "The Aldar River flows through Kessel."),
                   ("1", "Tarnby lies on the Aldar River."),
                   ("4", "The Aldar River flows through Holm.")],
                  [("The Aldar River flows through Morvik, Kessel and Tarnby.", [1, 2, 3]),
                   ("The Aldar River flows through Holm.", [4])])
    # a certain and an uncertain fact on one point: the uncertain repeat is left out (2), what
    # only the uncertain fact says gets a sentence of its own (4)
    + _write_shot("Why were so many windmills built around Kessel?",
                  [("1", "Kessel lies on a flat, windy plain."),
                   ("4", "Kessel lies on a plain."),
                   ("1", "The windmills of Kessel pumped water out of the fields."),
                   ("4", "The windmills of Kessel pumped water out of the fields and ground grain.")],
                  [("Kessel lies on a flat, windy plain, and its windmills pumped water out of the "
                    "fields.", [1, 3]),
                   ("The windmills of Kessel also ground grain.", [4])])
)


def write_messages(question, facts):
    return ([{"role": "system", "content": WRITE_SYSTEM}] + _WRITE_FEWSHOT
            + [{"role": "user", "content": write_user(question, facts)}])


# Step 17: whether an evaluation question is a training question in other words (plan doc,
# section 32, 10-28; scripts/evaluation/eval_overlap.py). It sees the two questions only. "same"
# is what is left out of the evaluation sets for the clean version of the tables. Every example
# is invented (no name or question of the evaluation sets).
SAME_QUESTION_VERDICTS = ["same", "overlap", "different"]

SAME_QUESTION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": SAME_QUESTION_VERDICTS},
    },
    "required": ["reason", "verdict"],
    "additionalProperties": False,
}

SAME_QUESTION_SYSTEM = """You compare two questions from question-answering datasets and decide whether they ask for the same thing.

- "same": they ask for the same information, so that a complete, correct answer to one is a complete, correct answer to the other. Spelling, grammar, word order, abbreviations, synonyms, and the way a person, work or thing is referred to (a full name or part of it, a nickname, a character's first or last name) do not matter.
- "overlap": they are about the same subject and their answers share a large part, but they ask for different things: one asks for a part of what the other asks (a narrower or a wider question: one condition or two, one season or all of them), or the same subject from another side (who wrote a song and who sang it), or one fixes a year, season or edition that the other leaves open or calls "the current" or "the last".
- "different": they ask for different information. Two questions built on the same pattern with a different person, title, place, year or relation are "different", however many words they share.

Examples
Question 1: who plays marta on harbour lights
Question 2: Harbour Lights: which actress plays Marta?
-> {"reason": "The same role in the same show.", "verdict": "same"}

Question 1: whats the population of veltria city
Question 2: What is the population of Veltria City?
-> {"reason": "Only spelling differs.", "verdict": "same"}

Question 1: when did the first ferry cross lake tarn
Question 2: when did ferries start crossing lake tarn
-> {"reason": "Both ask when the first crossing was.", "verdict": "same"}

Question 1: Which films did Ana Ruiz direct that had music by Tom Hale?
Question 2: Which movies directed by Ana Ruiz were scored by Tom Hale?
-> {"reason": "The same two conditions.", "verdict": "same"}

Question 1: who has scored the most goals for riverside rovers
Question 2: who scored the most goals for riverside rovers in one season
-> {"reason": "One season is a narrower question than all time.", "verdict": "overlap"}

Question 1: who wrote the song paper lanterns
Question 2: who sings paper lanterns
-> {"reason": "The same song, but writer and singer are asked.", "verdict": "overlap"}

Question 1: how many times has northland won the harbour cup
Question 2: when did northland last win the harbour cup
-> {"reason": "The same wins, asked as a count and as the last one.", "verdict": "overlap"}

Question 1: who is the current mayor of port alden
Question 2: who was the mayor of port alden in 2015
-> {"reason": "One fixes a year the other leaves to the present.", "verdict": "overlap"}

Question 1: Which films did Ana Ruiz direct that had music by Tom Hale?
Question 2: Which films had music composed by Tom Hale?
-> {"reason": "The second drops one of the two conditions.", "verdict": "overlap"}

Question 1: Why does bread go stale?
Question 2: How do you make stale bread soft again?
-> {"reason": "The same subject, cause against remedy.", "verdict": "overlap"}

Question 1: Why do cats knead blankets?
Question 2: what makes cats knead soft things with their paws
-> {"reason": "Both ask for the reason cats knead.", "verdict": "same"}

Question 1: who played the mayor in grey harbour
Question 2: who played the doctor in grey harbour
-> {"reason": "Different roles.", "verdict": "different"}

Question 1: who has the most assists in the veltria league
Question 2: who has the most goals in the veltria league
-> {"reason": "Different records.", "verdict": "different"}

Question 1: Which films did Ana Ruiz direct?
Question 2: Which films did Ben Ortiz direct?
-> {"reason": "The same pattern with a different director.", "verdict": "different"}

Question 1: Who directed the films that Ana Ruiz wrote?
Question 2: Who are the cast members of the films that Ana Ruiz wrote?
-> {"reason": "The same films, but directors against cast.", "verdict": "different"}

Question 1: Why do cats knead blankets?
Question 2: Why do owls hoot at night?
-> {"reason": "Different animals and behaviours.", "verdict": "different"}

Return only JSON: {"reason": "<one short sentence>", "verdict": "<same | overlap | different>"}"""


def same_question_messages(first, second):
    return [
        {"role": "system", "content": SAME_QUESTION_SYSTEM},
        {"role": "user", "content": f"Question 1: {first}\nQuestion 2: {second}"},
    ]
