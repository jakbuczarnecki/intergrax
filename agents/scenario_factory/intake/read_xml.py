# © Artur Czarnecki. All rights reserved.

"""XML without document type declarations: no external entities and no entity expansion."""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from xml.parsers import expat

from .errors import ExportRefused, IntakeRefusalCode
from .tabular import ExportLimits, limit_refusal, malformed


def parse_xml(content: bytes, *, place: str, limits: ExportLimits) -> ElementTree.Element:
    """The element tree of ``content``; names are written ``{namespace}local``."""
    builder = ElementTree.TreeBuilder()
    parser = expat.ParserCreate(namespace_separator="}")
    depth = elements = 0

    def _name(name: str) -> str:
        return "{" + name if "}" in name else name

    def _refuse_doctype(*_: object) -> None:
        raise ExportRefused(
            IntakeRefusalCode.EXPORT_UNSUPPORTED,
            what="a document type declaration",
            place=place,
            action="remove the DOCTYPE; entities are not accepted",
        )

    def _start(name: str, attributes: dict[str, str]) -> None:
        nonlocal depth, elements
        depth, elements = depth + 1, elements + 1
        if depth > limits.max_xml_depth or elements > limits.max_xml_elements:
            raise limit_refusal("the XML structure is too large or too deep", place)
        builder.start(_name(name), {_name(key): value for key, value in attributes.items()})

    def _end(name: str) -> None:
        nonlocal depth
        depth -= 1
        builder.end(_name(name))

    parser.StartDoctypeDeclHandler = _refuse_doctype
    parser.StartElementHandler = _start
    parser.EndElementHandler = _end
    parser.CharacterDataHandler = builder.data
    try:
        parser.Parse(content, True)
    except expat.ExpatError as exc:
        raise malformed("the XML is not well formed", f"{place}, line {exc.lineno}") from exc
    return builder.close()
