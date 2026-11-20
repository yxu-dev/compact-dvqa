"""Legacy OCR, BM25 line retrieval, and extractive rules for document questions."""
import math
import os
import re
import subprocess
from collections import Counter


STOP = set("a an the what which who how is are was were of on at in as and or by to for "
           "does do did it this that document page image shown written mentioned according".split())
WORD = re.compile(r"[a-z0-9]+")
YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")
MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
         r"Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?")
DATE = re.compile(rf"\b(?:{MONTH}\s+\d{{1,2}},?\s+\d{{2,4}}|\d{{1,2}}\s+{MONTH}\s+\d{{2,4}}|"
                  r"\d{1,4}[-/]\d{1,2}[-/]\d{2,4})\b", re.I)
TIME = re.compile(r"\b\d{1,2}:\d{2}(?:\s*[ap]\.?m\.?)?", re.I)
NUMBER = re.compile(r"(?<!\w)(?:[$£€]\s*)?\d[\d,]*(?:\.\d+)?%?(?!\w)")


def recognize(image, tessdata_dir):
    import cv2

    grey = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
    if grey is None:
        raise ValueError(f"Could not read document image: {image}")
    binary = cv2.adaptiveThreshold(grey, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 15)
    encoded, png = cv2.imencode(".png", binary)
    if not encoded:
        raise ValueError("Could not encode the preprocessed image")
    command = ["tesseract", "stdin", "stdout", "--tessdata-dir", str(tessdata_dir),
               "-l", "eng", "--oem", "0", "--psm", "3"]
    result = subprocess.run(command, input=png.tobytes(), capture_output=True,
                            env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace").strip())
    return [line.strip() for line in result.stdout.decode("utf-8").splitlines() if line.strip()]


def words(text):
    return [word for word in WORD.findall(text.lower()) if word not in STOP]


def ranked_lines(question, lines):
    counts = [Counter(words(line)) for line in lines]
    lengths = [sum(freq.values()) for freq in counts]
    mean_length = sum(lengths) / len(lines) or 1
    scores = [0.0] * len(lines)
    for word in sorted(set(words(question))):
        df = sum(word in freq for freq in counts)
        idf = math.log1p((len(lines) - df + 0.5) / (df + 0.5))
        for i, freq in enumerate(counts):
            tf = freq[word]
            scores[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths[i] / mean_length))
    # Ties follow reading order, or reverse reading order for a bottom-of-page question.
    bottom = bool(re.search(r"\b(bottom|last)\b", question, re.I))
    return sorted(range(len(lines)), key=lambda i: (-scores[i], -i if bottom else i))


def answer_question(question, lines):
    if not lines:
        return "", ""
    order = ranked_lines(question, lines)
    question_terms = set(words(question))
    query = question.lower()
    patterns = [(r"\byear\b", YEAR), (r"\b(date|when)\b", DATE), (r"\btime\b", TIME),
                (r"\b(how many|how much|amount|price|total|percentage|number)\b", NUMBER)]
    for cue, pattern in patterns:
        if re.search(cue, query):
            for i in order:
                for match in pattern.finditer(lines[i]):
                    if match.group().lower() not in query:
                        return match.group(), lines[i]
            break
    i = order[0]
    line = lines[i]
    label, separator, value = line.partition(":")
    if separator and set(words(label)) & question_terms and value.strip():
        return value.strip(), line
    if words(line) and set(words(line)) <= question_terms and i + 1 < len(lines):
        return " ".join(lines[i + 1].split()[:12]), line + " | " + lines[i + 1]
    return " ".join(line.split()[:12]), line
