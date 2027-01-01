# © Artur Czarnecki. All rights reserved.

"""Secret refusal for intake, on the platform detector ``intergrax.core.security.secret_safety``.

Content is also read the way a consumer would read it: backslash escapes (JSON, YAML, source
code, PDF literal strings), HTML/XML references, percent encoding, decoded JSON strings and
member names, and two-byte text with its zero bytes removed.

The credential formats an exported package may not hold are refused here too. A package refuses more: any
value of four characters beside five of the names, also in a data model or on the line below a comment.

The search is a bounded help, not a proof that no secret is there. It knows the credential formats listed in the
code and a value written beside one of the credential names listed there (``=``, ``:``, a call with a quoted value,
an XML element), given to a command or in a ``.netrc`` line. A quoted value is read to its closing quote or the
first blank, any other to the next blank, quote or semicolon. The value may also stand in a list, or below its name
after at most two empty lines and a comment of at most 512 characters: quoted, in an element, alone on an indented
line, or as the first item of a list with dashes, also of up to three nested ones. An address with a user name and a
password is found too. Not recognised, so that the author stays responsible for them: another vendor's format,
another name, a password in plain words ("the password is blue", "password: blue"), a value cut by a blank before it
looks like a credential, a value of digits that is shorter than six, is cut by other marks (``8462-9173``) or stands
beside a loose name such as ``token``, a value that is written like a placeholder (``<value>``, ``{value}``) or like
a name in code, a table column of passwords, a later item of a list with dashes, a value whose name stands elsewhere
(``name: password, value: ...``) and the password of an address that starts like a port (``user:8080/...@host``).
Some harmless texts are refused, for instance "bearer" before one long joined word, ``f(password=value2)``, or an
address with an ``@`` mention at the start of the next line.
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
    r"|%[A-Za-z_]\w{0,63}%(?:[\s\"',;}]|\Z)|(?:true|false|none|null)\b|\*+(?:[\s\"',;}]|\Z)"
    # "config.password", ":db_password": a name that only leads to the value.
    r"|(?:[:@]|(?:[A-Za-z_]{1,64}\.){1,8})[A-Za-z_]{0,40}(?:pass|pwd|secret|token|key|credential)[A-Za-z_]{0,40}"
    r"(?:[\s\"',;)}\]]|\Z))"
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
#: A value without quotes goes on over brackets and commas, but not over the tag that ends a table cell.
_OPEN_CHAR = r"(?:[^\s\"'`;<]|<(?![/!]|[A-Za-z][A-Za-z0-9]{0,15}[\s/>]))"
_OPEN_MIXED = rf"(?={_OPEN_CHAR}{{0,256}}?[0-9$])(?={_OPEN_CHAR}{{0,256}}?[A-Za-z])"
#: A call or an index in code: os.environ["DB_PASSWORD"], load(name).
_CODE = r"(?![A-Za-z_][\w.]{0,128}[(\[<](?:[^\s\"'`;]{0,256}[)\]>,](?![\w@#$!])|[\s\"'`;]|\Z))"
#: What else code and lists write there: the end of an argument list, the next argument, "8-12(...)".
_EXPRESSION = _CODE + r"(?!\w{1,64}\)+(?:[\s,;:.)\]}{]|\Z)|[\w.]{0,64},[A-Za-z_]\w{0,63}[=:]|[0-9.-]{1,16}\()"
#: A quoted text that is only a template: "{name}", "${A}-${B}", "<your value>", "%NAME%", "(none)", "****".
_TEMPLATE = (
    r"(?:(?:\$?\{\{?[ \t]*[A-Za-z_][^{}\"'`]{0,128}\}\}?|\$\([^()]{0,128}\)|<[^<>\"'`]{0,128}>"
    r"|%[A-Za-z_]\w{0,63}%|%?\([A-Za-z_ ]{0,64}\)s?|\$[A-Za-z_]\w{0,63}|[A-Za-z_]\w{0,63}\([0-9, ]{0,16}\))"
    r"[-_./:@]?){1,8}|\*+|true|false|none|null"
)


#: "config.password" in quotes.
_PLACEHOLDER_NAME = r"(?!(?:[A-Za-z_]{1,64}\.){1,8}[A-Za-z_]{0,40}(?:pass|pwd|secret|token|key)[A-Za-z_]{0,40}[\"'`])"


def _quoted(group: str, least: int, *, mixed: str = "", rules: str = "", digits: bool = False) -> str:
    """A quoted value, whatever characters it holds.

    ``mixed`` names what has to stand in it besides a letter; with ``digits`` six digits alone are enough too.
    """
    char = rf"(?:\\[^\s]|(?!(?P={group}))[^\s\\])"
    looks = rf"(?={char}{{0,256}}?{mixed})(?={char}{{0,256}}?[A-Za-z])" if mixed else ""
    if digits:
        looks = rf"(?:[0-9]{{6,256}}(?P={group})|{looks}{char}{{{least},}})"
        return rf"[A-Za-z]{{0,2}}(?P<{group}>[\"'`])(?!(?:{_TEMPLATE})(?P={group})){_PLACEHOLDER_NAME}{rules}{looks}"
    # r"...", b"..." and the like belong to the quote.
    return (
        rf"[A-Za-z]{{0,2}}(?P<{group}>[\"'`])(?!(?:{_TEMPLATE})(?P={group})){_PLACEHOLDER_NAME}"
        rf"{rules}{looks}{char}{{{least},}}"
    )


_DIGIT = r"[0-9$]"
#: A digit, or a sign inside a word: "P@sswordX".
_DIGIT_OR_SIGN = r"(?:[0-9$]|[A-Za-z][@!#%^*+~?][A-Za-z])"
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
#: A value on the next line, in brackets or in a list: password = ("hunter2x"), "password": ["", "hunter2x"].
#: A longer list is read from the parsed JSON document.
#: The line may end with a comment, and empty lines may follow it. A run of blanks is never given back: it is read
#: again by what follows it, which would take quadratic time.
_LINE_BREAK = r"(?:[ \t]*+(?:#[^\r\n]{0,512}+)?\r?\n){1,3}"
_LIST_MARK = r"(?:-[ \t]{1,8}){1,3}"
_OPENED = (
    rf"[ \t]*+(?:{_LINE_BREAK}[ \t]{{0,64}}(?:{_LIST_MARK})?)?"
    r"(?:(?:[(\[][ \t\r\n]{0,64}){1,3}(?:[\"'][^\"'\r\n]{0,32}[\"'][ \t]{0,8},[ \t\r\n]{0,64}){0,4})?"
)
_EQUALS_VALUE = (
    r"=[ \t]*+(?:" + _MARKS + _PLACEHOLDER + _CODE + _CHAR + r"{4,}|={0,2}" + _OPENED + _quoted("equals", 4)
    + "|" + _PLACEHOLDER + _EXPRESSION + _OPEN_MIXED + _OPEN_CHAR + "{6,})"
)  # fmt: skip
#: password: str = "hunter2x"
_TYPED_VALUE = r":[ \t]*+[A-Za-z_][\w.\[\]| ]{0,64}=" + _OPENED + _quoted("typed", 4)
#: setPassword("hunter2x")
_CALL_VALUE = r"\(" + _OPENED + _quoted("call", 6, mixed=_DIGIT, digits=True)
_MIXED_VALUE = _PLACEHOLDER + _DESCRIPTION + r"(?:[0-9]{6,}|" + _MIXED + _CHAR + r"{6,})"
#: YAML: the value alone on the line below its name, also as a block or a list item. A list may stand unindented.
_NEXT_LINE = rf"[ \t]*+(?:[|>][-+0-9]{{0,2}})?{_LINE_BREAK}(?:[ \t]{{1,64}}(?:{_LIST_MARK})?|{_LIST_MARK})"
_LINE_END = r"(?<!:)[ \t]*+(?:#[^\r\n]{0,512}+)?(?:[\r\n]|\Z)"
_NEXT_LINE_VALUE = (
    _NEXT_LINE
    + _PLACEHOLDER
    + _DESCRIPTION
    + _EXPRESSION
    + "(?:[0-9]{6}"
    + _OPEN_CHAR
    + "{0,250}|"
    + _OPEN_MIXED
    + _OPEN_CHAR
    + "{6,256})"
    + _LINE_END
)
_COLON_VALUE = (
    r"(?::=?|[=-]>)(?:" + _MARKS + r"[ \t]*+" + _MARKS + _MIXED_VALUE
    + "|" + _OPENED + _quoted("colon", 6, mixed=_DIGIT_OR_SIGN, rules=_DESCRIPTION, digits=True)
    + r"|[ \t]*+" + _PLACEHOLDER + _DESCRIPTION + _EXPRESSION + _OPEN_MIXED + _OPEN_CHAR + "{6,}"
    + "|" + _NEXT_LINE_VALUE + ")"
)  # fmt: skip
#: <password>changeme</password>, <entry key="password">hunter2x</entry>, <password><![CDATA[hunter2x]]></password>
_ELEMENT_END = r"[ \t\r\n]{0,64}(?:\]\]>)?[ \t\r\n]{0,64}</"
_ELEMENT_VALUE = (
    r"[^<>]{0,64}>[ \t\r\n]{0,64}(?:<!\[CDATA\[[ \t\r\n]{0,64})?" + _PLACEHOLDER + r"(?:[^\s<>]{4,256}" + _ELEMENT_END
    + r"[\w:.-]{0,64}(?P=name)|(?=[^\s<>]{0,256}?[0-9$])(?=[^\s<>]{0,256}?[A-Za-z])[^\s<>]{6,256}" + _ELEMENT_END
    + "|[0-9]{6,256}" + _ELEMENT_END + ")"
)  # fmt: skip
#: A bracket closes the name in settings["password"] = "hunter2x".
_NAMED_VALUE = re.compile(
    f"{_NAME}(?:{_MARKS}\\]?[ \\t]*(?:{_EQUALS_VALUE}|{_TYPED_VALUE}|{_COLON_VALUE}|{_CALL_VALUE})|{_ELEMENT_VALUE})",
    re.IGNORECASE,
)
# "token = a1b2c3d4": these words also name ordinary things, so the value has to look like a credential.
# Words joined by a separator, as in "base64-encoded", do not, when a digit stands only in a technical term.
_WORD = (
    r"(?:base(?:16|32|58|64|85)|saml[12]|oauth[12]|sha(?:1|2|3|224|256|384|512)|md5|aes(?:128|192|256)|utf(?:8|16|32)"
    r"|x509|[hrep]s(?:256|384|512)|[me]2[me]|2fa|s3|v[0-9]{1,3}|[A-Za-z]{2,32})"
)
_LOOSE_NAME = _WORD_START + r"(?:token|secret|auth|bearer|pass)" + _SUFFIX
_JOINED_WORDS = (
    r"(?!secretref:|oauth|openid|kerberos|" + _WORD + r"(?:[-_./]" + _WORD + r"){1,16}[.)]?(?:[\s\"',;}]|\Z))"
)
_ORDINARY = r"(?![A-Za-z_][\w.]{0,128}[(\[])" + _JOINED_WORDS
_LOOSELY_NAMED_VALUE = re.compile(
    f"{_LOOSE_NAME}{_MARKS}\\]?[ \\t]*[=:](?:{_MARKS}[ \\t]*{_MARKS}"
    f"{_DESCRIPTION}{_ORDINARY}{_PLACEHOLDER}{_MIXED}{_CHAR}{{8,}}"
    f"|={{0,2}}{_OPENED}{_quoted('loose', 8, mixed=_DIGIT, rules=_DESCRIPTION + _JOINED_WORDS)}"
    f"|[ \\t]*{_DESCRIPTION}{_JOINED_WORDS}{_PLACEHOLDER}{_EXPRESSION}{_OPEN_MIXED}{_OPEN_CHAR}{{8,}}"
    f"|{_NEXT_LINE}{_DESCRIPTION}{_JOINED_WORDS}{_PLACEHOLDER}{_EXPRESSION}{_OPEN_MIXED}{_OPEN_CHAR}{{8,256}}"
    f"{_LINE_END})",
    re.IGNORECASE,
)
#: "--password hunter2x", "curl -u admin:hunter2x", "machine host login name password hunter2x"
_COMMAND_VALUE = re.compile(
    r"(?<![\w-])--(?:password|passwd|passphrase|token|secret|client-secret|api-key|access-key|secret-key|auth-token)"
    r"[ \t]+" + _MARKS + _PLACEHOLDER + r"(?:[0-9]{6}|" + _OPEN_MIXED + _OPEN_CHAR + r"{6,})"
    r"|\bcurl\b[^\r\n]{0,256}?[ \t](?:-u|--user)[ \t=]*" + _MARKS + r"[^\s:\"'$<{]{1,64}:"
    + _PLACEHOLDER + _OPEN_CHAR + r"{4,}"
    r"|\blogin[ \t\r\n]{1,8}[^\s]{1,128}[ \t\r\n]{1,8}password[ \t]{1,8}" + _PLACEHOLDER
    + "(?:[0-9]{6}|" + _OPEN_MIXED + _OPEN_CHAR + r"{6,})",
    re.IGNORECASE,
)  # fmt: skip
#: No pattern above matches a text without one of these; looking for them first is many times faster.
_HINTS = ("pass", "pwd", "key", "secret", "token", "auth", "bearer", "kennwort", "contrase", "haslo", "curl")
_LOCAL_LETTER_HINT = re.compile(r"has[^\x00-\x7f]")


def _has_hint(text: str) -> bool:
    folded = text.casefold()
    return any(hint in folded for hint in _HINTS) or _LOCAL_LETTER_HINT.search(folded) is not None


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
    if _has_hint(text) and any(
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
    """Every member name and string value of a JSON document; duplicate members are all kept.

    A string that belongs to a credential name, also through a list, is given together with that name.
    """
    if not text.lstrip().startswith(("{", "[", '"')):
        return
    try:
        document = json.loads(text, object_pairs_hook=tuple)
    except (ValueError, RecursionError):
        return
    # A list is a JSON array; a tuple holds the members of an object as pairs.
    pending: list[tuple[str, object]] = [("", document)]
    while pending:
        name, node = pending.pop()
        if isinstance(node, str):
            yield f'"{name}": {json.dumps(node, ensure_ascii=False)}' if name else node
        elif isinstance(node, list):
            pending.extend((name, item) for item in node)
        elif isinstance(node, tuple):
            for member, value in node:
                yield member
                pending.append((member if _has_hint(member) else "", value))
