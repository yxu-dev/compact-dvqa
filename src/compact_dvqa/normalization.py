"""Whole-answer English cardinal folding; no units, fragments or repairs."""

import re

SMALL = dict(
    zip(
        (
            "one two three four five six seven eight nine ten eleven twelve "
            "thirteen fourteen fifteen sixteen seventeen eighteen nineteen"
        ).split(),
        range(1, 20),
    )
)
TENS = dict(
    zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10))
)
SCALES = {"thousand": 1000, "million": 10**6, "billion": 10**9, "trillion": 10**12}


def below_hundred(words):
    if len(words) == 1:
        return SMALL.get(words[0], TENS.get(words[0]))
    if len(words) == 2 and words[0] in TENS and words[1] in SMALL and SMALL[words[1]] < 10:
        return TENS[words[0]] + SMALL[words[1]]
    return None


def group_value(words):
    if "hundred" not in words:
        return below_hundred(words)
    if len(words) < 2 or words[1] != "hundred" or SMALL.get(words[0], 20) >= 10:
        return None
    head = SMALL[words[0]] * 100
    rest = words[2:]
    if not rest:
        return head
    if rest[0] == "and":
        rest = rest[1:]
    remainder = below_hundred(rest)
    return head + remainder if remainder is not None else None


def fold_cardinal(answer):
    original = str(answer)
    value = original.strip().lower()
    # Only standard English word forms. Punctuation, decimal strings and
    # scientific notation continue through the original scorer unchanged.
    if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+)*", value):
        return original
    words = value.replace("-", " ").split()
    sign = 1
    if words[0] in ("minus", "negative"):
        sign = -1
        words = words[1:]
    if words == ["zero"]:
        return "0"
    total, start, previous_scale = 0, 0, 10**15
    for index, word in enumerate(words):
        if word in SCALES:
            scale = SCALES[word]
            group = group_value(words[start:index])
            if group is None or scale >= previous_scale:
                return original
            total += group * scale
            start, previous_scale = index + 1, scale
    tail = words[start:]
    if start and tail and tail[0] == "and":
        tail = tail[1:]
        if not tail:
            return original
    if tail:
        group = group_value(tail)
        if group is None:
            return original
        total += group
    elif not start:
        return original
    return str(sign * total)


def score_numbers(answer, references):
    from .scoring import relaxed_correctness

    prediction = fold_cardinal(answer)
    refs = [fold_cardinal(reference) for reference in references]

    def normalize(text):
        return " ".join(str(text).lower().split())

    return {
        "normalized_answer": prediction,
        "normalized_references": refs,
        "prediction_converted": prediction != str(answer),
        "references_converted": sum(a != str(b) for a, b in zip(refs, references)),
        "ra_num": int(any(relaxed_correctness(prediction, target) for target in refs)),
        "em_num": int(any(normalize(prediction) == normalize(target) for target in refs)),
    }
