"""Answer extraction, DocVQA ANLS, and ChartQA relaxed accuracy."""
import re

LINE_PROMPT = 'Return only the complete answer on a single line. Do not add explanations or an "Answer:" prefix.'


def prompt_for(question, dataset):
    prompt = question.strip()
    if dataset == 'docvqa':
        prompt += '\nAnswer using a single word or phrase.'
    return prompt + '\n' + LINE_PROMPT


def normalize(text):
    return ' '.join(str(text).lower().split())


def clean_answer(text):
    text = re.sub(r'^\s*(?:answer|final answer)\s*(?:is|:)\s*', '', text.strip(), flags=re.I)
    return normalize(text.strip(" \t\r\n\"'`*。．.，,；;：:)").strip('([{'))


def extract_answer(text):
    matches = re.findall(r'(?:final answer|answer)\s*(?:is|:)\s*([^\n\r]+)', text, flags=re.I)
    for match in reversed(matches):
        if clean_answer(match):
            return clean_answer(match)
    lines = [clean_answer(line) for line in text.splitlines() if line.strip()]
    short = [line for line in lines if line and len(line) <= 160]
    if short:
        return short[-1]
    sentences = [clean_answer(s) for s in re.split(r'[.!?。！？]\s+|\n+', text) if s.strip()]
    short = [s for s in sentences if s and len(s) <= 160]
    return short[-1] if short else normalize(text)


def levenshtein(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def anls(prediction, references):
    prediction = normalize(prediction)
    scores = []
    for reference in references:
        reference = normalize(reference)
        similarity = 1 - levenshtein(prediction, reference) / max(len(prediction), len(reference), 1)
        scores.append(similarity if similarity >= 0.5 else 0.0)
    return max(scores, default=0.0)


def relaxed_correctness(prediction, target):
    # Preserve the benchmark's percentage and zero-target conventions.
    def to_float(text):
        try:
            return float(text.rstrip('%')) / 100 if text.endswith('%') else float(text)
        except ValueError:
            return None
    predicted, reference = to_float(prediction), to_float(target)
    if predicted is not None and reference:
        return abs(predicted - reference) / abs(reference) <= .05
    return prediction.lower() == target.lower()


def score(text, references, dataset):
    from .normalization import score_numbers

    answer = extract_answer(text)
    result = {'answer': answer, 'em': int(any(normalize(answer) == normalize(ref) for ref in references))}
    if dataset == 'docvqa':
        result['anls'] = anls(answer, references)
    else:
        result['ra'] = int(any(relaxed_correctness(answer, str(ref)) for ref in references))
        result.update(score_numbers(answer, references))
    return result
