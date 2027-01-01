# © Artur Czarnecki. All rights reserved.

"""Secret refusal for intake, on the platform detector ``intergrax.core.security.secret_safety``.

Content is also read the way a consumer would read it: backslash escapes (JSON, YAML, source
code, PDF literal strings), HTML/XML references, percent encoding, decoded JSON strings and
member names, and two-byte text with its zero bytes removed.

The formats an exported package may not hold are refused here too, so nothing is accepted that
a later export has to refuse. The search is a bounded help, not a proof that no secret is there: it
knows the credential formats listed in the code and a value written beside one of the credential names
listed there (``=``, ``:``, an XML element), given to a command or in a ``.netrc`` line. Another vendor's
format, another name, a password in plain words ("the password is blue", "password: blue"), a table column
of passwords and a value whose name stands elsewhere are not recognised; the author stays responsible for them.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Iterator
from urllib.parse import parse_qsl, unquote

from intergrax.core.security.secret_safety import (
    SecretSafetyValidationError,
    SecretSafeValidationPolicy,
    is_secret_like_key,
    is_secret_shaped_string,
    validate_secret_safe_url,
)

_URL_POLICY = SecretSafeValidationPolicy(
    forbidden_key_names=frozenset(
        {
            "access_key",
            "access_token",
            "api_key",
            "apikey",
            "auth",
            "bearer",
            "client_secret",
            "key",
            "password",
            "secret",
            "sig",
            "signature",
            "signing_key",
            "token",
        }
    ),
)
_CHUNK_CHARS = 64 * 1024
_OVERLAP_CHARS = 4 * 1024
#: Text that still changes after so many rounds hides something and counts as a secret.
_DECODE_ROUNDS = 8
# "password = hunter2", "api_key: a1b2c3". After a colon a plain word is a type or a description, not a value.
# A word starts after a separator or where the case changes, as in "dbPwd".
_WORD_START = r"(?:(?<![A-Za-z0-9])|(?-i:(?<=[a-z0-9])(?=[A-Z])))"
#: A variable, a template or a call stands for a value that is kept elsewhere.
_PLACEHOLDER = (
    r"(?![=<{(]|\$[{(]|\$[A-Za-z_]\w{0,63}[.)\]]?(?:[\s\"',;}]|\Z)|[A-Za-z_]\w{0,63}\([0-9, ]{0,16}\)"
    r"|(?:true|false|none|null)\b|\*+(?:[\s\"',;}]|\Z))"
)
#: Quotes, and the marks of bold or code text.
_MARKS = r"[\"'`*]{0,3}+"
#: "password2", "db_password_prod".
_SUFFIX = (
    r"(?:_?[0-9]{1,3}|_(?:prod|production|dev|test|uat|qa|stage|staging|live|old|new|backup|primary|secondary))?\b"
)
#: What a key or a token is, not its value: "AES-256", "RSA-2048", "OAuth2", "32-character string".
_DESCRIPTION = (
    r"(?!(?:(?:(?:AES|RSA|DSA|EC|ECDSA|ECDH|SHA|HMAC|3?DES|ChaCha|PKCS|OAuth|OpenID|SAML|JWT|PEM|UTF)(?:[-_/]?[0-9]{1,5})?"
    r"|[HREP]S(?:256|384|512)|P-?(?:256|384|521)|(?:Ed|X|Curve)(?:25519|448)|X\.?509|base(?:16|32|58|64|85))"
    r"(?:[-_/](?:P?[0-9]{1,5}|[A-Za-z]{2,12})){0,4}"
    r"|[0-9]{1,5}[-_ ]?(?:bit|byte|char|character|digit|letter|symbol)s?)[.)]?(?:[\s\"',;}]|\Z))"
)
_CHAR = r"[^\s\"',;}<{(]"
_MIXED = r"(?=[^\s\"',;}<]{0,256}[0-9$])(?=[^\s\"',;}<]{0,256}[A-Za-z])"
_NAME = (
    r"(?P<name>password|passwd|passphrase|passcode|client[ _-]?secret"
    # Polish, German, Spanish and French; a letter outside ASCII is one or two characters here.
    r"|has(?:l|[^\x00-\x7f]{1,2})o|passwort|kennwort|contrase(?:n|[^\x00-\x7f]{1,2})a|mot de passe"
    r"|(?:api|access|secret|signing|private|encryption|master)[ _-]?key"
    # In running text these are ordinary words ("account key: K-10234"), so only the written name counts.
    r"|(?-i:(?:account|shared|subscription|session|ssh)_key|(?:Account|Shared|Subscription|Session|Ssh)Key"
    r"|(?:ACCOUNT|SHARED|SUBSCRIPTION|SESSION|SSH)_KEY)"
    r"|(?:access|auth|refresh|bearer)[ _-]?token|" + _WORD_START + r"pwd|(?-i:(?<=[A-Z0-9]_)PASS))" + _SUFFIX
)
_EQUALS_VALUE = r"=[ \t]*" + _MARKS + _PLACEHOLDER + _CHAR + r"{4,}"
#: password: str = "hunter2x"
_TYPED_VALUE = r":[ \t]*[A-Za-z_][\w.\[\]| ]{0,64}=[ \t]*[\"']" + _PLACEHOLDER + _CHAR + r"{4,}"
_MIXED_VALUE = _PLACEHOLDER + _DESCRIPTION + r"(?:[0-9]{6,}|" + _MIXED + _CHAR + r"{6,})"
_COLON_VALUE = r"(?::=?|[=-]>)" + _MARKS + r"[ \t]*" + _MARKS + _MIXED_VALUE
#: <password>changeme</password>, <entry key="password">hunter2x</entry>, <password><![CDATA[hunter2x]]></password>
_ELEMENT_END = r"(?:\]\]>)?[ \t]*</"
_ELEMENT_VALUE = (
    r"[^<>]{0,64}>[ \t]*(?:<!\[CDATA\[)?" + _PLACEHOLDER + r"(?:[^\s<>]{4,256}" + _ELEMENT_END
    + r"[\w:.-]{0,64}(?P=name)|" + _MIXED + _CHAR + r"{6,256}" + _ELEMENT_END + ")"
)  # fmt: skip
_NAMED_VALUE = re.compile(
    f"{_NAME}(?:{_MARKS}[ \\t]*(?:{_EQUALS_VALUE}|{_TYPED_VALUE}|{_COLON_VALUE})|{_ELEMENT_VALUE})", re.IGNORECASE
)
# "token = a1b2c3d4": these words also name ordinary things, so the value has to look like a credential.
# Words joined by a separator, as in "base64-encoded", do not.
_WORD = r"(?:[A-Za-z]{3,32}[0-9]{0,3}|v[0-9]{1,3})"
_LOOSE_NAME = _WORD_START + r"(?:token|secret|auth|bearer|pass)" + _SUFFIX
_ORDINARY = (
    r"(?!secretref:|oauth|openid|kerberos|[A-Za-z_][\w.]{0,128}[(\[]"
    r"|" + _WORD + r"(?:[-_./]" + _WORD + r"){1,16}[.)]?(?:[\s\"',;}]|\Z))"
)
_LOOSELY_NAMED_VALUE = re.compile(
    f"{_LOOSE_NAME}{_MARKS}[ \\t]*[=:]{_MARKS}[ \\t]*{_MARKS}"
    f"{_DESCRIPTION}{_ORDINARY}{_PLACEHOLDER}{_MIXED}{_CHAR}{{8,}}",
    re.IGNORECASE,
)
#: "--password hunter2x", "curl -u admin:hunter2x", "machine host login name password hunter2x"
_COMMAND_VALUE = re.compile(
    r"(?<![\w-])--(?:password|passwd|passphrase|token|secret|client-secret|api-key|access-key|secret-key|auth-token)"
    r"[ \t]+" + _MARKS + _PLACEHOLDER + _MIXED + _CHAR + r"{6,}"
    r"|\bcurl\b[^\r\n]{0,256}?[ \t](?:-u|--user)[ \t=]*" + _MARKS + r"[^\s:\"'$<{]{1,64}:"
    + _PLACEHOLDER + _CHAR + r"{4,}"
    r"|\blogin[ \t\r\n]{1,8}[^\s]{1,128}[ \t\r\n]{1,8}password[ \t]{1,8}" + _PLACEHOLDER + _MIXED + _CHAR + r"{6,}",
    re.IGNORECASE,
)  # fmt: skip
#: No pattern above matches a text without one of these; looking for them first is many times faster.
_HINTS = ("pass", "pwd", "key", "secret", "token", "auth", "bearer", "kennwort", "contrase", "haslo", "curl")
_LOCAL_LETTER_HINT = re.compile(r"has[^\x00-\x7f]")
_ESCAPE = re.compile(
    r"\\(?:u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|x([0-9a-fA-F]{2})|([0-7]{3})|(\r?\n[ \t]*)|([nrtbf])|([^0-9A-Za-z\r\n]))"
)


def holds_secret_value(value: str, *, field_name: str) -> bool:
    """True when a manifest field carries a secret value; an unparsable value counts as one."""
    try:
        if _holds_credential(value, key=field_name):
            return True
        if "://" in value:
            validate_secret_safe_url(value, field_name=field_name, policy=_URL_POLICY)
    except (SecretSafetyValidationError, ValueError):
        return True
    return False


#: Where a secret is kept, not the secret itself.
_SECRET_REFERENCE = re.compile(r"secretref:[a-z0-9_-]+(?:/[A-Za-z0-9_-]{1,64})+")
#: Letters, capitals and digits that alternate inside one word; a chosen name does this rarely.
_ALTERNATION = re.compile(r"(?<=[a-z])[A-Z0-9]|(?<=[A-Z])[0-9]|(?<=[0-9])[A-Za-z]")
_MIN_RANDOM_CHARS = 20
_MIN_ALTERNATIONS = 4
_UUID = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")


def is_secret_reference(value: str) -> bool:
    """True for ``secretref:<scope>/<name>`` whose parts are names; a pasted credential is no name."""
    return _SECRET_REFERENCE.fullmatch(value) is not None and not any(
        is_secret_shaped_string(part)
        or (len(part) >= _MIN_RANDOM_CHARS and len(_ALTERNATION.findall(part)) >= _MIN_ALTERNATIONS)
        for part in value.partition(":")[2].split("/")
        if _UUID.fullmatch(part) is None
    )


def _written_secret(text: str) -> bool:
    """A credential inside running text: a named value, a setting, or a URL that carries one."""
    # Imported here: the reporting package reads its inputs through this module.
    from ..reporting.verify_bundle import credential_format, url_targets

    if credential_format(text):
        return True
    folded = text.casefold()
    if (any(hint in folded for hint in _HINTS) or _LOCAL_LETTER_HINT.search(folded)) and any(
        pattern.search(text) for pattern in (_NAMED_VALUE, _LOOSELY_NAMED_VALUE, _COMMAND_VALUE)
    ):
        return True
    for authority, rest in url_targets(text):
        if "@" in authority:
            return True
        query = rest.partition("?")[2].partition("#")[0]
        for name, value in parse_qsl(query):
            if value and is_secret_like_key(name, policy=_URL_POLICY):
                return True
    return False


def _holds_credential(text: str, *, key: str | None = None) -> bool:
    if _written_secret(text):
        return True
    # No JSON web token is left here. The platform rule for one takes quadratic time on "eyJ-eyJ-...",
    # so its start mark is taken away; every other rule reads the same kinds of characters.
    return is_secret_shaped_string(text.replace("eyJ", "eyK"), key=key)


class ContentSecretScan:
    """Looks for credential formats in content fed in pieces, keeping only a bounded tail."""

    def __init__(self) -> None:
        self._tail = ""
        self.found = False

    def feed(self, data: bytes) -> None:
        for start in range(0, len(data), _CHUNK_CHARS):
            if self.found:
                return
            # Credential formats are ASCII; latin-1 maps every byte and never fails.
            window = self._tail + data[start : start + _CHUNK_CHARS].decode("latin-1")
            try:
                self.found = _holds_credential(window)
            except ValueError:
                self.found = True
            self._tail = window[-_OVERLAP_CHARS:]


def content_holds_secret(data: bytes) -> bool:
    """True when the bytes, or any decoded reading of them, hold a credential."""
    if _bytes_hold_secret(data):
        return True
    if b"\x00" in data:
        data = data.replace(b"\x00", b"")
        if _bytes_hold_secret(data):
            return True
    text = data.decode("utf-8", errors="replace").removeprefix("\ufeff")
    return _text_holds_secret(text, scanned=data) or any(_text_holds_secret(value) for value in _json_strings(text))


def _bytes_hold_secret(data: bytes) -> bool:
    scan = ContentSecretScan()
    scan.feed(data)
    return scan.found


def _text_holds_secret(text: str, *, scanned: bytes = b"") -> bool:
    for _ in range(_DECODE_ROUNDS + 1):
        data = text.encode("utf-8", errors="replace")
        if data != scanned and _bytes_hold_secret(data):
            return True
        decoded = unquote(html.unescape(_ESCAPE.sub(_unescaped, text)))
        if decoded == text:
            return False
        text = decoded
    return True


def _unescaped(match: re.Match[str]) -> str:
    short, long, byte, octal, continuation, control, literal = match.groups()
    if continuation is not None:
        return ""
    if control is not None:
        return " "
    if literal is not None:
        return literal
    code = int(octal, 8) if octal is not None else int(short or long or byte, 16)
    return chr(code) if code <= 0x10FFFF else match.group(0)


def _json_strings(text: str) -> Iterator[str]:
    """Every member name and string value of a JSON document; duplicate members are all kept."""
    if not text.lstrip().startswith(("{", "[", '"')):
        return
    try:
        document = json.loads(text, object_pairs_hook=lambda pairs: [item for pair in pairs for item in pair])
    except (ValueError, RecursionError):
        return
    pending: list[object] = [document]
    while pending:
        node = pending.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, list):
            pending.extend(node)
