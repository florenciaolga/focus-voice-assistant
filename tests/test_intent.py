import pytest

from src import intent


@pytest.mark.parametrize("text,expected", [
    ("Start.", "start"),
    ("Pause", "pause"),
    ("continue", "continue"),
    ("Break!", "break"),
    ("Stop.", "stop"),
    ("Status?", "status"),
    ("Take a break.", "take-a-break"),
    ("End session", "end-session"),
    ("How much time?", "how-much-time"),
    ("Add five minutes.", "add-five-minutes"),
    ("add 5 minutes", "add-five-minutes"),
    ("okay I think I need to take a break now", "take-a-break"),
    ("can you tell me how much time is left", "how-much-time"),
    ("let's end the session for today", "end-session"),
    ("please resume", "continue"),
    ("give me five more minutes", "add-five-minutes"),
    ("hello there", None),
    ("I love databases", None),
    ("", None),
])
def test_parse(text, expected):
    assert intent.parse(text) == expected


def test_longer_phrase_wins_over_substring():
    assert intent.parse_all("take a break") == ["take-a-break"]
    assert intent.parse_all("how much time") == ["how-much-time"]


def test_last_command_wins():
    assert intent.parse("start, no wait, pause") == "pause"


def test_negation_is_ignored():
    assert intent.parse("don't stop") is None
    assert intent.parse("do not pause the timer") is None


def test_word_boundaries():
    assert intent.parse("I was starting to code") is None
    assert intent.parse("breakfast time") is None


@pytest.mark.parametrize("text", ["Focus.", "focus, start", "Hey fokus"])
def test_wake_word(text):
    assert intent.has_wake_word(text)


def test_no_wake_word():
    assert not intent.has_wake_word("folks")


@pytest.mark.parametrize("text,subject,minutes", [
    ("I studied database for one hour", "database", 60),
    ("I studied linear algebra for 45 minutes", "linear algebra", 45),
    ("learned python for two and a half hours", "python", 150),
    ("I worked on my thesis for half an hour", "thesis", 30),
])
def test_study_log(text, subject, minutes):
    assert intent.parse_study_log(text) == {"subject": subject, "minutes": minutes}


def test_study_log_none():
    assert intent.parse_study_log("take a break") is None
