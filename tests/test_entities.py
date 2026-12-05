"""Entity extraction across types, mainly which type wins on overlapping text."""

import pytest

from corpus_prep import entities
from corpus_prep.schema import Conversation, Turn

TYPES = entities.default_types()


def found(text):
    return [(e.type, e.raw) for e in entities.extract(text, TYPES)]


@pytest.mark.parametrize(
    "text, expected",
    [
        # a 10-digit order id has the digit count of a phone number
        ("Order ID: 3348917502", [("id", "3348917502")]),
        ("call (977) 625-2661 now", [("phone", "(977) 625-2661")]),
        ("it has been more than 90 days", [("duration", "90 days")]),
        ("that is $1,200.50 in total", [("money", "$1,200.50")]),
        # the local part of an email looks like an id
        ("cminh730@email.com", [("email", "cminh730@email.com")]),
        ("leaving at 5:30 pm on March 20th", [("time", "5:30 pm"), ("date", "March 20th")]),
        ("I live at 6821 1st Ave", [("address", "6821 1st Ave")]),
        ("a 15% discount on 2 items", [("number", "15%"), ("number", "2")]),
        ("Crystal Minh", [("person_name", "Crystal Minh")]),
        ("Hi, my name is Crystal Minh", [("person_name", "Crystal Minh")]),
        ("Hello. A flight from San Francisco to Denver", [("text", "San Francisco"), ("text", "Denver")]),
        ("Thanks, how can I help you?", []),
        # two chat messages joined by the merge cleaner
        ("Joseph Banter. Order ID: 9596115130", [("person_name", "Joseph Banter"), ("id", "9596115130")]),
        ("flying out tomorrow morning", [("date", "tomorrow"), ("time", "morning")]),
        ("I bought it in November", [("date", "November")]),
        ("may I have your order id?", []),
        ("yes chloe zhang", [("person_name", "chloe zhang")]),
        # a field label after the name is not part of it
        (
            "Name: Chloe Zhang Phone Number: (772) 457-8093",
            [("person_name", "Chloe Zhang"), ("phone", "(772) 457-8093")],
        ),
        # an id with no digit is found only after its label
        ("Username: cminh. Order ID: 3348917502", [("id", "cminh"), ("id", "3348917502")]),
        ("my username is jwu1", [("id", "jwu1")]),
        ("on the 22nd", []),
    ],
)
def test_extract(text, expected):
    assert found(text) == expected


@pytest.mark.parametrize(
    "question, reply, expected",
    [
        ("Can I get your full name?", "yes crystal minh", [("person_name", "crystal minh")]),
        ("Can I get your full name?", "one moment", []),
        ("What is your user name?", "crystal minh", []),
        ("How can I help?", "crystal minh", []),
    ],
)
def test_question_types_the_reply(question, reply, expected):
    """spaCy misses the lowercase "crystal minh", so only a name question finds it."""
    got = [(e.type, e.raw) for e in entities.extract(reply, TYPES, question=question)]
    assert got == expected


def test_tag_uses_only_the_agent_turn_before():
    conv = Conversation(
        "c",
        "test",
        "text",
        [
            Turn("agent", "A", "may I have your name?"),
            Turn("user", "C", "crystal minh"),
            Turn("agent", "A", "thanks, and the reason for the return?"),
            Turn("user", "C", "wrong size"),
        ],
    )
    entities.tag(conv, TYPES)
    assert [[e.type for e in t.entities] for t in conv.turns] == [[], ["person_name"], [], []]


def test_entities_come_in_text_order():
    text = "Username: cminh730 cminh730@email.com Order ID: 3348917502"
    assert found(text) == [
        ("id", "cminh730"),
        ("email", "cminh730@email.com"),
        ("id", "3348917502"),
    ]


def test_tag_replaces_old_entities():
    """Tagging twice must not stack a second copy of each entity on the turn."""
    conv = Conversation("c", "test", "text", [Turn("user", "C", "it costs $5")])
    entities.tag(conv, TYPES)
    entities.tag(conv, TYPES)
    assert [(e.type, e.raw) for e in conv.turns[0].entities] == [("money", "$5")]
