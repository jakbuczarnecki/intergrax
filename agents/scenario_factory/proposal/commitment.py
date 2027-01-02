# © Artur Czarnecki. All rights reserved.

"""HP-3 in the text of a proposal: a price, SLA or ROI commitment is refused (SFP-S8-08).

The check is deliberately a word rule, not an understanding of the sentence. It is applied to one
text at a time and fails closed: a guarantee word is refused even when it is negated. A number
alone is never a commitment, so the recomputed amount of a finding passes. What it cannot see:
a commitment split over two texts, an image, a language other than English and Polish.
Cost is linear in the length of the text.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from typing import Final

from ..services.errors import SfxError

_LOOKALIKES: Final = str.maketrans(
    {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i", "у": "y", "ο": "o", "ι": "i", "ł": "l"}
)
_DIGIT_IN_WORD: Final = re.compile(r"(?<=[a-z])[01345](?=[a-z])")
_DIGIT_LETTERS: Final = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s"}
_TOKEN: Final = re.compile(r"[a-z]+|[0-9]+|[%$€£]")


def _words(value: str) -> frozenset[str]:
    return frozenset(value.split())


def _phrases(value: str) -> tuple[str, ...]:
    return tuple(f" {item.strip()} " for item in value.split(","))


_PROMISE_STEMS: Final = ("guarant", "warrant", "gwarant", "gwarancj", "porecza", "obiecuj", "zobowiazuj", "przyrzek")
_PROMISES: Final = _phrases("we promise,we commit,we undertake,we pledge,zapewniamy,we assure you")

_OFFERS: Final = _phrases(
    "our price,our prices,our fee,our fees,our rate,our rates,our quote,fixed price,fixed fee,price quote,"
    "we charge,we will charge,we will invoice,free of charge,at no cost,at no charge,nasza cena,nasza stawka,"
    "nasza wycena,nasza oplata,stala cena,cena ryczaltowa,policzymy,bedzie kosztowac,bedzie kosztowalo,"
    "bedzie kosztowal,za darmo"
)
_PRICE_WORDS: Final = _words(
    "price priced prices cost costs fee fees quote quoted budget cena cene ceny cenie koszt koszty kosztu "
    "kosztuje oplata oplaty wycena wycene abonament"
)
_DELIVERY_WORDS: Final = _words(
    "implementation implement solution delivery deployment project rollout wdrozenie wdrozenia wdrozeniu "
    "wdrozymy wdrozyc rozwiazanie rozwiazania rozwiazaniu projekt projektu usluga uslugi uslug"
)
_DELIVERY_PROMISES: Final = _phrases(
    "we will deliver,we will implement,we will build,we will deploy,we deliver,we build,wdrozymy,zbudujemy,"
    "dostarczymy,wykonamy"
)

_FOR: Final = _words("for za")
_SLA_TERMS: Final = _phrases(
    "sla,slas,service level,service levels,uptime,response time,resolution time,czas reakcji,czas odpowiedzi,"
    "czas naprawy,poziom uslug,we will respond,we will fix,we will resolve,odpowiemy w,naprawimy w"
)
_AVAILABILITY: Final = _words("availability dostepnosc dostepnosci")

_RETURN_ALWAYS: Final = _phrases("pays for itself,pay for itself,zwroci sie,sie zwroci")
_RETURN_TERMS: Final = _phrases(
    "roi,return on investment,payback,break even,breakeven,zwrot z inwestycji,zwrot inwestycji,okres zwrotu,"
    "zwrotu z inwestycji"
)
_SAVING_PROMISES: Final = _phrases(
    "will save,we save you,will reduce costs,will reduce your costs,will cut,will earn,zaoszczedzicie,"
    "zaoszczedzisz,zaoszczedza,zaoszczedzimy,oszczedzicie,obnizymy,zredukujemy,przyniesie oszczednosci"
)

_FUTURE: Final = _words("will shall wyniesie wyniosa bedzie beda uzyskacie osiagniecie zwroci zapewnimy")
_MONEY: Final = _words("$ € £ pln eur usd gbp chf zl zlotych zlote zloty euro euros dollar dollars pound pounds grosz")
_NUMBER_WORDS: Final = _words(
    "% two three four five six seven eight nine ten eleven twelve fifteen twenty thirty forty fifty sixty seventy "
    "eighty ninety hundred hundreds thousand thousands million millions billion half double twice dozen "
    "dwa dwie trzy cztery piec szesc siedem osiem dziewiec dziesiec pietnascie sto sta set tys polowe polowa "
    "dwukrotnie"
)
_NUMBER_STEMS: Final = (
    "dwadziesc",
    "trzydziesc",
    "czterdziesc",
    "piecdziesi",
    "szescdziesi",
    "siedemdziesi",
    "osiemdziesi",
    "dziewiecdziesi",
    "dwiescie",
    "trzysta",
    "czterysta",
    "piecset",
    "szescset",
    "tysiac",
    "tysiec",
    "milion",
)


def _normalized(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold().translate(_LOOKALIKES)
    plain = "".join(
        char for char in unicodedata.normalize("NFD", folded) if unicodedata.category(char) not in ("Mn", "Cf")
    )
    return _DIGIT_IN_WORD.sub(lambda found: _DIGIT_LETTERS[found[0]], plain)


def _tokens(text: str) -> list[str]:
    """Words and numbers; a run of three or more single letters is one word (``S.L.A.``)."""
    found = _TOKEN.findall(_normalized(text))
    tokens: list[str] = []
    letters: list[str] = []
    for token in [*found, ""]:
        if len(token) == 1 and "a" <= token <= "z":
            letters.append(token)
            continue
        tokens.extend(("".join(letters),) if len(letters) > 2 else letters)
        letters = []
        if token:
            tokens.append(token)
    return tokens


def _is_number(token: str) -> bool:
    return token.isdigit() or token in _NUMBER_WORDS or token.startswith(_NUMBER_STEMS)


def _delivery_for_amount(tokens: list[str]) -> bool:
    """``implementation for 20 000``: a delivery, ``for`` and a number, side by side."""
    return any(
        first in _DELIVERY_WORDS and second in _FOR and _is_number(third)
        for first, second, third in zip(tokens, tokens[1:], tokens[2:], strict=False)
    )


def _kind(text: str) -> str | None:
    tokens = _tokens(text)
    words = set(tokens)
    padded = f" {' '.join(tokens)} "

    def says(phrases: tuple[str, ...]) -> bool:
        return any(phrase in padded for phrase in phrases)

    money = bool(words & _MONEY)
    quantity = money or any(_is_number(token) for token in tokens)
    firm = quantity or bool(words & _FUTURE)
    if any(token.startswith(_PROMISE_STEMS) for token in tokens) or says(_PROMISES):
        return "guarantee"
    if says(_OFFERS) or (money and (says(_DELIVERY_PROMISES) or _delivery_for_amount(tokens))):
        return "price"
    if quantity and words & _PRICE_WORDS and words & _DELIVERY_WORDS:
        return "price"
    if (says(_SLA_TERMS) and firm) or (words & _AVAILABILITY and "%" in words):
        return "SLA"
    if says(_RETURN_ALWAYS) or (says(_RETURN_TERMS) and firm):
        return "ROI"
    if says(_SAVING_PROMISES) and (quantity or words & _PRICE_WORDS):
        return "ROI"
    return None


def require_no_commitment(texts: Iterable[tuple[str, str]]) -> None:
    """Refuse the first text, given as ``(place, text)``, that states a commitment."""
    for place, text in texts:
        kind = _kind(text)
        if kind is not None:
            raise SfxError(
                "sfx.proposal.commitment",
                f"{place} reads as a {kind} commitment; the factory issues none (HP-3): reword the source record "
                "and compose again; commercial terms belong to the commercial agreement (OD-P-07)",
                pointer=f"/{place}",
            )
