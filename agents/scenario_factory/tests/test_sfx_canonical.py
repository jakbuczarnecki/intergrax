# © Artur Czarnecki. All rights reserved.

"""RFC 8785 test vectors and canonical-form rules."""

from __future__ import annotations

import json
import struct
from hashlib import sha256

import pytest

from agents.scenario_factory.canonical import (
    CanonicalizationError,
    canonical_digest,
    canonical_json_bytes,
    parse_json_strict,
)

pytestmark = pytest.mark.unit

# RFC 8785 Appendix B: IEEE-754 bits and the required serialization.
_NUMBER_VECTORS = [
    ("0000000000000000", "0"),
    ("8000000000000000", "0"),
    ("0000000000000001", "5e-324"),
    ("8000000000000001", "-5e-324"),
    ("7fefffffffffffff", "1.7976931348623157e+308"),
    ("ffefffffffffffff", "-1.7976931348623157e+308"),
    ("4340000000000000", "9007199254740992"),
    ("c340000000000000", "-9007199254740992"),
    ("4430000000000000", "295147905179352830000"),
    ("44b52d02c7e14af5", "9.999999999999997e+22"),
    ("44b52d02c7e14af6", "1e+23"),
    ("44b52d02c7e14af7", "1.0000000000000001e+23"),
    ("444b1ae4d6e2ef4e", "999999999999999700000"),
    ("444b1ae4d6e2ef4f", "999999999999999900000"),
    ("444b1ae4d6e2ef50", "1e+21"),
    ("3eb0c6f7a0b5ed8c", "9.999999999999997e-7"),
    ("3eb0c6f7a0b5ed8d", "0.000001"),
    ("41b3de4355555553", "333333333.3333332"),
    ("41b3de4355555554", "333333333.33333325"),
    ("41b3de4355555555", "333333333.3333333"),
    ("41b3de4355555556", "333333333.3333334"),
    ("41b3de4355555557", "333333333.33333343"),
    ("becbf647612f3696", "-0.0000033333333333333333"),
    ("43143ff3c1cb0959", "1424953923781206.2"),
]


@pytest.mark.parametrize(("bits", "expected"), _NUMBER_VECTORS)
def test_rfc8785_number_vectors(bits: str, expected: str) -> None:
    value = struct.unpack(">d", bytes.fromhex(bits))[0]

    assert canonical_json_bytes(value) == expected.encode()


def test_rfc8785_serialization_example() -> None:
    source = (
        r'{"numbers":[333333333.33333329,1E30,4.50,2e-3,0.000000000000000000000000001],'
        r'"string":"\u20ac$\u000F\u000aA' + "'" + r'\u0042\u0022\u005c\\\"\/",'
        r'"literals":[null,true,false]}'
    )
    expected = (
        r'{"literals":[null,true,false],"numbers":[333333333.3333333,1e+30,4.5,0.002,1e-27],'
        '"string":"\u20ac$' + r"\u000f\nA'B\"\\\\\"/" + '"}'
    )

    assert canonical_json_bytes(parse_json_strict(source)) == expected.encode("utf-8")


def test_rfc8785_member_order_uses_utf16_code_units() -> None:
    value = {
        "\u20ac": "Euro Sign",
        "\r": "Carriage Return",
        "\ufb33": "Hebrew Letter Dalet With Dagesh",
        "1": "One",
        "\U0001f600": "Emoji: Grinning Face",
        "\u0080": "Control",
        "\u00f6": "Latin Small Letter O With Diaeresis",
    }

    ordered = list(json.loads(canonical_json_bytes(value)))

    assert ordered == ["\r", "1", "\u0080", "\u00f6", "\u20ac", "\U0001f600", "\ufb33"]


def test_escapes_are_minimal_and_utf8_is_raw() -> None:
    value = {"s": "\b\t\n\f\r\x1f\x7f/\u017c\U0001f9fe"}

    assert canonical_json_bytes(value) == (r'{"s":"\b\t\n\f\r\u001f' + '\x7f/\u017c\U0001f9fe"}').encode("utf-8")


def test_digest_text_form_and_top_level_digest_exclusion() -> None:
    value = {"b": None, "a": 1, "canonical_digest": "ignored", "n": {"canonical_digest": "x"}}
    body = b'{"a":1,"b":null,"n":{"canonical_digest":"x"}}'

    assert canonical_json_bytes(value) == body
    assert canonical_digest(value) == "sha256:" + sha256(body).hexdigest()
    assert canonical_digest({"a": None}) != canonical_digest({})


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        2**53,
        -(2**53),
        "\ud800",
        {1: "non-string key"},
        {1, 2},
        b"bytes",
        object(),
    ],
)
def test_values_without_canonical_form_are_rejected(value: object) -> None:
    with pytest.raises(CanonicalizationError):
        canonical_json_bytes({"v": value})


@pytest.mark.parametrize("text", ["[" * 200_000 + "]" * 200_000, '{"a":' + "1" * 5000 + "}"], ids=["nested", "digits"])
def test_the_strict_parser_refuses_what_the_interpreter_cannot_read(text: str) -> None:
    with pytest.raises(CanonicalizationError) as refused:
        parse_json_strict(text)
    assert refused.value.code == "sfx.canonical.invalid_json"


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}', '{"a":-Infinity}', "{"])
def test_strict_parser_rejects(text: str) -> None:
    with pytest.raises(CanonicalizationError):
        parse_json_strict(text)
