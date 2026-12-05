"""Normalizing, comparing and reading aloud for each semantic type."""

import pytest

from corpus_prep import registry


def t(name):
    return registry.get("semantic_type", name)()


@pytest.mark.parametrize(
    "name, a, b",
    [
        ("time", "5 pm", "5:00 PM"),
        ("time", "5pm", "17:00"),
        ("time", "12 am", "0:00"),
        ("time", "12:30 p.m.", "12:30"),
        ("money", "$54", "54 dollars"),
        ("money", "$1,200.50", "1200.5 dollars"),
        ("phone", "(977) 625-2661", "977-625-2661"),
        ("date", "November 6, 2019", "2019-11-06"),
        ("date", "11/06/2019", "6th of November 2019"),
        ("date", "Mar 20th", "March 20"),
        ("duration", "90 days", "ninety days"),
        ("duration", "an hour", "1 hour"),
        ("email", "CMinh730@Email.com", "cminh730@email.com"),
        ("bool", "Yes", "true"),
    ],
)
def test_same_value_in_two_forms_is_equal(name, a, b):
    assert t(name).equal(a, b)


@pytest.mark.parametrize(
    "name, a, b",
    [
        ("time", "5 am", "5 pm"),
        ("money", "$54", "$54.50"),
        ("date", "March 20", "March 20, 2019"),
        ("duration", "90 days", "90 minutes"),
    ],
)
def test_different_values_are_not_equal(name, a, b):
    assert not t(name).equal(a, b)


@pytest.mark.parametrize(
    "name, raw, spoken",
    [
        ("money", "$54", "fifty-four dollars"),
        ("money", "$1.01", "one dollar and one cent"),
        ("time", "5:05 pm", "five oh five p m"),
        ("time", "5 PM", "five p m"),
        ("phone", "(977) 625-2661", "nine seven seven, six two five, two six six one"),
        ("id", "cminh730", "c m i n h seven three zero"),
        ("date", "2019-11-06", "November sixth, twenty nineteen"),
        ("duration", "90 days", "ninety days"),
        ("number", "15%", "fifteen percent"),
        ("email", "bob7@x.com", "bob seven at x dot com"),
        ("address", "6821 1st ave", "six eight two one 1st ave"),
    ],
)
def test_speak(name, raw, spoken):
    assert t(name).speak(raw) == spoken
