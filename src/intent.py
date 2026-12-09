import re

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "a": 1, "an": 1, "half": 0.5,
}
DIGIT_WORDS = {str(v): k for k, v in NUMBER_WORDS.items() if isinstance(v, int) and k not in ("a", "an")}

COMMAND_PATTERNS = [
    ("add-five-minutes", r"(add|at|plus|extend|give me) (another )?(five|5) (more )?min(ute)?s?|(five|5) more min(ute)?s?"),
    ("take-a-break", r"take (a )?(short |quick )?break|have a break"),
    ("end-session", r"(end|and) (the |my |this )?session|finish (the |my |this )?session|close (the |my )?session"),
    ("how-much-time", r"how much (time|longer)|how many minutes|time left|time remaining"),
    ("status", r"status"),
    ("continue", r"continue|resume|keep going"),
    ("start", r"start|begin"),
    ("pause", r"pause|hold on"),
    ("break", r"break"),
    ("stop", r"stop"),
]
WAKE_PATTERN = r"focuss?|fokus|focuss?ed"
NEGATION = re.compile(r"\b(don'?t|do not|not|never)\s+(\w+\s+)?$")

STUDY_PATTERN = re.compile(
    r"\b(?:i\s+)?(?:studied|study|learned|learnt|learn|worked on|work on|reviewed|review|practiced|practised|practice|practise|read)\s+(?P<subject>.+?)\s+"
    r"for\s+(?:about\s+|around\s+)?(?P<amount>an?|half an?|[\w\-]+(?:\s+(?:one|two|three|four|five|six|seven|eight|nine))?(?:\s+and\s+a\s+half)?)\s+"
    r"(?P<unit>hours?|hrs?|minutes?|mins?)\b(?P<half>\s+and\s+a\s+half\b)?"
)


def normalize(text):
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9'\- ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _matches(text):
    found = []
    for command, pattern in COMMAND_PATTERNS:
        for m in re.finditer(r"\b(?:%s)\b" % pattern, text):
            if NEGATION.search(text[:m.start()]):
                continue
            found.append((m.start(), m.end(), command))
    found.sort(key=lambda f: (f[0], -(f[1] - f[0])))
    kept, last_end = [], -1
    for start, end, command in found:
        if start >= last_end:
            kept.append((start, end, command))
            last_end = end
    return kept


def parse_all(text):
    return [c for _, _, c in _matches(normalize(text))]


def parse(text):
    found = parse_all(text)
    return found[-1] if found else None


def has_wake_word(text):
    return re.search(r"\b(?:%s)\b" % WAKE_PATTERN, normalize(text)) is not None


def after_wake_word(text):
    norm = normalize(text)
    found = list(re.finditer(r"\b(?:%s)\b" % WAKE_PATTERN, norm))
    if not found:
        return None
    return norm[found[-1].end():].strip()


def _amount(word):
    word = word.strip()
    if word in DIGIT_WORDS:
        word = DIGIT_WORDS[word]
    if word.endswith(" and a half"):
        base = _amount(word[: -len(" and a half")])
        return None if base is None else base + 0.5
    if word.startswith("half"):
        return 0.5
    if word.isdigit():
        return float(word)
    parts = re.split(r"[\s\-]+", word)
    if len(parts) == 2 and parts[0] in NUMBER_WORDS and parts[1] in NUMBER_WORDS:
        tens, ones = NUMBER_WORDS[parts[0]], NUMBER_WORDS[parts[1]]
        if tens >= 20 and tens % 10 == 0 and 1 <= ones <= 9:
            return float(tens + ones)
    return float(NUMBER_WORDS[word]) if word in NUMBER_WORDS else None


def parse_study_log(text):
    m = STUDY_PATTERN.search(normalize(text))
    if not m:
        return None
    amount = _amount(m.group("amount"))
    if amount is None:
        return None
    if m.group("half"):
        amount += 0.5
    minutes = amount * 60 if m.group("unit").startswith("h") else amount
    subject = re.sub(r"^(the|my|some)\s+", "", m.group("subject")).strip()
    return {"subject": subject, "minutes": int(round(minutes))}
