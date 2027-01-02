# © Artur Czarnecki. All rights reserved.

"""T-R2-07: hostile uploads are quarantined or failed and never released."""

from __future__ import annotations

import base64
import bz2
import gzip
import io
import json
import lzma
import zipfile
import zlib

import pytest

from agents.scenario_factory.intake import (
    MalwareVerdict,
    ScreeningLimits,
    ScreeningReason,
    screen_upload,
)

from .support import (
    FailingScannerDouble,
    FixedScannerDouble,
    eicar_marker,
    run_intake,
    upload,
    zip_bytes,
)

_LIMITS = ScreeningLimits()


class _RecordingStore:
    """Test double: fails the test if quarantined bytes reach storage."""

    def put(self, request: object) -> None:
        raise AssertionError("content that did not pass screening was stored")


def _reasons(content: bytes, *, kind: str = "OTHER", limits: ScreeningLimits = _LIMITS) -> tuple[str, str]:
    result = screen_upload(content, kind=kind, limits=limits)  # type: ignore[arg-type]
    return result.status, ",".join(result.reasons)


def test_clean_synthetic_archive_passes() -> None:
    assert _reasons(zip_bytes({"invoices/1.csv": b"id,amount\n1,10\n"})) == ("SCAN_PASS", "")


def test_zip_bomb_is_quarantined_by_ratio() -> None:
    bomb = zip_bytes({"zeros.txt": b"a" * (2 * 1024 * 1024)})
    assert _reasons(bomb) == ("QUARANTINED", ScreeningReason.COMPRESSION_RATIO)


def test_total_expanded_size_is_bounded() -> None:
    limits = ScreeningLimits(max_total_uncompressed_bytes=1024)
    archive = zip_bytes({"a.txt": b"a" * 800, "b.txt": b"b" * 800})
    assert _reasons(archive, limits=limits) == ("QUARANTINED", ScreeningReason.TOTAL_SIZE)


def test_entry_count_is_bounded() -> None:
    archive = zip_bytes({f"{index}.txt": b"x" for index in range(4)})
    assert _reasons(archive, limits=ScreeningLimits(max_entries=3)) == ("QUARANTINED", ScreeningReason.ENTRY_COUNT)


@pytest.mark.parametrize("inner_name", ["inner.zip", "innocent.txt"])
def test_nested_archive_is_quarantined_whatever_its_name(inner_name: str) -> None:
    archive = zip_bytes({inner_name: zip_bytes({"a.txt": b"a"})})
    assert _reasons(archive) == ("QUARANTINED", ScreeningReason.NESTED_ARCHIVE)


@pytest.mark.parametrize("name", ["../escape.txt", "a/../../b.txt", "/etc/passwd", "C:/windows/x.txt", "a\\..\\b.txt"])
def test_path_traversal_is_quarantined(name: str) -> None:
    info = zipfile.ZipInfo("placeholder")
    info.filename = name  # keep the hostile raw name: the constructor would rewrite separators
    info.orig_filename = name
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(info, b"x")

    assert _reasons(buffer.getvalue()) == ("QUARANTINED", ScreeningReason.PATH_TRAVERSAL)


def test_symbolic_link_entry_is_quarantined() -> None:
    info = zipfile.ZipInfo("link")
    info.external_attr = 0o120777 << 16
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(info, b"target")

    assert _reasons(buffer.getvalue()) == ("QUARANTINED", ScreeningReason.PATH_TRAVERSAL)


def test_corrupt_archive_is_quarantined() -> None:
    archive = zip_bytes({"a.txt": b"abc" * 100})
    assert _reasons(archive[:40]) == ("QUARANTINED", ScreeningReason.ARCHIVE_UNREADABLE)


def test_unsupported_archive_format_is_quarantined() -> None:
    assert _reasons(b"\x1f\x8b\x08\x00rest") == ("QUARANTINED", ScreeningReason.ARCHIVE_UNSUPPORTED)


@pytest.mark.parametrize(
    ("kind", "content"),
    [
        ("PDF", b"plain text"),
        ("CSV", b"%PDF-1.7 body"),
        ("TEXT", b"MZ\x90\x00\x03\x00"),
        ("JSON", b"{not json"),
        ("TEXT", zip_bytes({"a.txt": b"a"})),
    ],
)
def test_type_mismatch_fails(kind: str, content: bytes) -> None:
    assert _reasons(content, kind=kind) == ("SCAN_FAIL", ScreeningReason.TYPE_MISMATCH)


def test_executable_inside_archive_fails() -> None:
    archive = zip_bytes({"tool.txt": b"MZ\x90\x00\x03\x00"})
    assert _reasons(archive) == ("SCAN_FAIL", ScreeningReason.TYPE_MISMATCH)


def test_credential_inside_content_fails() -> None:
    secret = ("gh" + "p_" + "a1B2" * 10).encode()
    for content in (b"token " + secret, zip_bytes({"a.txt": secret})):
        assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize(
    "text",
    [
        "DB_PASS" + "WORD=changeme",
        "Our DB is postgres://admin:" + "S3cret@db/x",
        "pass" + "word = hunter22",
        "api_" + "key: a1b2c3d4",
        "Use DB_PASS" + "WORD=changeme in the test system.",
        "see https://example.test/export?api_" + "key=abc",
        "API " + "key: q8Zr2Lx0",
        "pass" + "word = Pa$$w0rd",
        "pass" + "word: Pa$$w0rd",
        "DB_PA" + "SS=changeme",
        "db_pa" + "ss=hunter2x",
        "pass" + "word2 = hunter2x",
        "pass" + "word => 'hunter2x'",
        "<pass" + "word>changeme</pass" + "word>",
        "<db:Pass" + "word>hunter2x</db:Pass" + "word>",
        '<entry key="pass' + 'word">hunter2x</entry>',
        "token: hunter2x",
        "AccountName=x;Account" + "Key=" + "a1B2c3D4" * 10 + "==",
        "**Pass" + "word:** hunter2x",
        "**Pass" + "word**: `hunter2x`",
        '{"pass' + 'word": "84629173"}',
        "<pass" + "word><![CDATA[hunter2x]]></pass" + "word>",
        "db_pass" + "word_prod = changeme",
        "pass" + 'word: str = "hunter2x"',
        "pass" + "code: 846291",
        "**Token:** q8Zr2Lx0",
        "github" + "_pat_" + "a1B2" * 8,
        "gl" + "pat-" + "a1B2" * 5,
        "AI" + "za" + "a1B2c" * 7,
        "sk" + "_live_" + "a1B2" * 5,
        "Authorization: Ba" + "sic dXNlcjpwYXNzd29yZA==",
        "-----BEGIN PGP PRIVATE " + "KEY BLOCK-----",
        "AS" + "IA" + "ABCDEFGH23456789",
        "xa" + "pp-1-A012-123-" + "a1B2" * 8,
        "ya" + "29." + "a1B2" * 8,
        "GOC" + "SPX-" + "a1B2" * 7,
        "wh" + "sec_" + "a1B2" * 8,
        "S" + "G." + "a1B2" * 5 + "." + "a1B2" * 10,
        "np" + "m_" + "a1B2" * 9,
        "py" + "pi-AgEI" + "a1B2" * 10,
        "h" + "f_" + "a1B2" * 9,
        "do" + "p_v1_" + "a1b2" * 16,
        "hv" + "s." + "a1B2" * 8,
        "da" + "pi" + "a1b2" * 8,
        "sh" + "pat_" + "a1b2" * 8,
        "AT" + "ATT3xFf" + "a1B2" * 8,
        "1234567890:" + "AA" + "a1B2" * 8 + "c",
        "abc8" + "Q~" + "a1B2" * 8 + "cd",
        "https://hooks.slack." + "com/services/T00000000/B00000000/" + "a1B2" * 6,
        "https://discord." + "com/api/webhooks/123456789012345678/" + "a1B2" * 17,
        "https://x.webhook.office." + "com/webhookb2/" + "a1b2-" * 8,
        "mysql --pass" + "word hunter2x",
        "curl -s -u admin:" + "hunter2x https://example.test",
        "machine host login reader pass" + "word hunter2x",
        "has" + "ło: Hunter2xyz",
        "has" + "lo = Hunter2xyz",
        "Pass" + "wort: Hunter2xyz",
        "contra" + "seña: Hunter2xyz",
        "pass" + 'word = "P@(9xkL2"',
        "pass" + 'word = "a,B9xkL2"',
        "pass" + "word = '{x9(kk'",
        "pass" + 'word: "P@(9xkL2"',
        '{"pass' + 'word":"a,B9xkL2"}',
        "pass" + 'word: "P@sswordX"',
        "pass" + 'word = r"ab(9xkL2"',
        "pass" + 'word = ("hunter2x")',
        "pass" + "word = P@(9xkL2",
        "pass" + "word: a,B9xkL2",
        "(pass" + "word=hunter2)",
        'settings["pass' + 'word"] = "hunter2x"',
        "setPass" + 'word("hunter2x")',
        "mysql --pass" + "word a,B9xkL2",
        "curl -u admin:" + "a,(B9xk https://example.test",
        "<pass" + "word>a,(B9xk</pass" + "word>",
        "token: hunter2-blue42",
        '{"pass' + 'word": ["hunter2x"]}',
        '{"pass' + 'word": [\n    "hunter2x"\n  ]}',
        '{"pass' + "word\": [['hunter2x']]}",
        "pass" + 'word = [\n    "changeme"\n]',
        "pass" + 'word: list[str] = ["hunter2x"]',
        '"token": ["q8Zr2Lx0"]',
        "see postgres://admin:" + "S3cret,x9@db.internal/app",
        "see postgres://admin:" + "S3)c]r}t@db.internal/app",
        "see postgres://admin:" + "p/ss1@db.internal/app",
        '{"pass' + 'word":\n  "hunter2x"}',
        "pass" + 'word =\n  "changeme"',
        "pass" + "word:\n  hunter2x",
        "db:\r\n  pass" + "word:\r\n    hunter2x\r\n  port: 1",
        "pass" + "word: |-\n  hunter2x",
        "pass" + "words: 2\npass" + "word:\n  - hunter2x",
        "pass" + 'word:\n  - "hunter2x"',
        "pass" + "word:\n- hunter2x",
        "pass" + 'word:\n- "hunter2x"',
        "pass" + "word: # of the test base\n  hunter2x",
        "pass" + 'word:\n\n  - "hunter2x"',
        "pass" + "word:\n  hunter2x  # changed in May",
        "<pass" + "word>\n  changeme\n</pass" + "word>",
        '<entry key="pass' + 'word"><![CDATA[\nhunter2x\n]]></entry>',
        '{"pass' + 'word": ["", "hunter2x"]}',
        "pass" + 'word = ["", "hunter2x"]',
        "pass" + "word:\n  84629173",
        "pass" + "word:\n  - 84629173\n",
        "pass" + "word: # " + "set by the owner of the test base " * 8 + "\n  hunter2x",
        "pass" + "word:\n  hunter2x  # " + "changed by the owner of the test base " * 8,
        "pass" + "word:\n  - - hunter2x",
        "pass" + 'word:\n- - - "hunter2x"',
        "pass" + "word:" + " " * 300 + "hunter2x",
        "pass" + "word =" + "\t" * 300 + '"hunter2x"',
    ],
)
def test_a_credential_written_in_running_text_fails(text: str) -> None:
    assert _reasons(f"first line\n{text}\n".encode()) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


def test_a_credential_behind_other_values_of_a_json_list_fails() -> None:
    values = ["an ordinary value with more than thirty-two characters"] * 9 + ["hunter2x"]
    for document in ({"db": {"pass" + "word": values}}, {"pass" + "word": [[["x"], values]]}):
        assert _reasons(json.dumps(document).encode()) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)
    assert _reasons(json.dumps({"codes": values, "pass" + "word": {"note": values}}).encode())[0] == "SCAN_PASS"


@pytest.mark.parametrize(
    "text",
    [
        "Password: minimum 12 characters, changed every 90 days.",
        "password:\n  min_length8: 4\n  type: string\napi_key:\nitem10 is next\n",
        "password:\n  - string\n  - at least 8 characters\n",
        "password:\n  100000 requests of a user\n",
        "Password:\n  8 to 64 characters\nEncryption key:\n  AES-256\n",
        "password:\n  varchar(64)\npassword: |\n  ${DB_PASSWORD}\n",
        "See http://localhost:8080/a@b, https://{host}:{port}/a@b, https://shop.example.test\nreader@example.test",
        '{"links": "https://shop.example.test\\nreader please look"}',
        "properties:\n  password:\n    type: string\n  api_key: string\n",
        "Set DB_PASSWORD=${DB_PASSWORD} or DB_PASSWORD=<your value>.",
        "if password == expected: accept",
        "def connect(password=None, show_password=True): ...",
        "The host is https://[your-host]/api?page=2&sort=name, write to it@example.test.",
        "Every invoice token is counted; tokens: 1200.",
        "The first pass: 95% of rows; pass = 1200 rows; bypass: manual2step.",
        'Set DB_PASSWORD=$DB_PASSWORD, password: "$DB_PASS2" or password => $env.',
        "password varchar(64), password: varchar(64)",
        '<label for="password">Password</label><password></password>',
        "A PDF file starts with %PDF-1.7 and is refused when it is encrypted.",
        "Encryption key: AES-256",
        "Encryption key: AES-256-GCM, rotated every year.",
        "Private key: RSA-2048",
        "Access token: OAuth2",
        "API key: 32-character string",
        "Secret: 32-character string; token: RS256-signed",
        "Account key: K-10234 is the number of the customer.",
        "Password: ********, password=********",
        "Curve: P-256; access key: Ed25519; private key: EC-P256.",
        "password: str = Field(min_length=12)",
        "Authorization: Basic authentication is switched off.",
        "Hasło: co najmniej 12 znaków, zmiana co 90 dni.",
        "Run the tool with --password <value> or --token $TOKEN, never --password in a script.",
        "docker run --user 1000:1000 image; curl --user $USER:$PASS https://example.test",
        "The login page asks for a password twice; key-figures-2026, npm_config_cache, hf_transfer.",
        "password = config.password\npassword = self.settings.db_password",
        "SELECT id FROM users WHERE password = :password OR password = @password",
        'password = os.environ["DB_PASS2"]; password = os.getenv("DB_PASS2"); password = load(name)',
        'password = "{password}"; password = "<your value>"; token = "${TOKEN2}"; "token": "%TOKEN2%"',
        "<td>password:</td><td>x1</td>",
        '{"password": ["string", "null"], "token": []}',
        "See http://localhost:8080, or write to reader@example.test.",
    ],
)
def test_prose_and_data_models_that_only_name_a_password_pass(text: str) -> None:
    assert _reasons(text.encode())[0] == "SCAN_PASS"


@pytest.mark.parametrize(
    "text",
    [
        "aws_access_key = q8Zr2Lx0",
        "signing_key: q8Zr2Lx0",
        "dbPassword=hunter2x",
        "dbPwd=hunter2x",
        "authToken = q8Zr2Lx0",
        "token: q8Zr2Lx0",
        "client secret = q8Zr2Lx0",
        '"auth": "q8Zr2Lx0"',
        "bearer=q8Zr2Lx0",
        # A password of digits only.
        'password:\n  "84629173"',
        'password: ["84629173"]',
        'setPassword("84629173")',
        "--password 84629173",
        '<entry key="password">84629173</entry>',
    ],
)
def test_a_value_beside_a_credential_name_fails(text: str) -> None:
    assert _reasons(text.encode()) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize(
    "text",
    [
        "auth: oauth2_client",
        "token = sha256sum(body)",
        "secret: secretref:lab/erp2/reader",
        "Token: 1200 per page.",
        "token: base64-encoded",
        "auth: saml2-assertion.",
        "secret: secretref:lab/7d3f2a10-9b4c-4e21-8f5a-0c1d2e3f4a5b",
    ],
)
def test_a_setting_that_only_names_a_credential_passes(text: str) -> None:
    assert _reasons(text.encode())[0] == "SCAN_PASS"


@pytest.mark.parametrize(
    "unit",
    [
        "SECRET=",
        "A_SECRET",
        "a.a.a.",
        "eyJ-",
        "eyJaaaaaaaaa.",
        "password=",
        "a://",
        "x@",
        "PASSWORD =\t",
        "token=a.",
        "xToken",
        "<password>",
        "api key ",
        "pass=",
        "password2",
        "password:$a",
        "token=abc-",
        "password>abcd</",
        "password*",
        "password:*",
        "password: a",
        "password: a=",
        "password><![CDATA[",
        "password: AES-",
        "password: 1",
        "token: AES-12",
        "authorization: basic ",
        "authorization: basic aaaaaaaa",
        "curl ",
        "curl -u a",
        "--password ",
        "login password ",
        "login a ",
        "abc8Q~",
        "123456789:AA",
        "SG.aaaaaaaaaaaaaaaa.",
        "hasło: a",
        "password = (",
        "password: [ ",
        "password: [\n",
        "token: [[",
        "a://b,",
        "a://b:c/",
        "password:\n ",
        "password:\n - a1",
        'password:["',
        'password:["",',
        "password>\n",
        'password="',
        'password: "a',
        "password=x(",
        "password=x,",
        "password = {",
        'pass="\\',
        "token: ab1-",
        "token = a.a",
        "\\/",
    ],
)
def test_the_search_for_credentials_stays_linear(unit: str) -> None:
    from time import perf_counter

    from agents.scenario_factory.intake.secrets import content_holds_secret

    def seconds(size: int) -> float:
        content = (unit * (size // len(unit) + 1))[:size].encode()
        started = perf_counter()
        content_holds_secret(content)
        return perf_counter() - started

    # Four times the text takes four times as long; a quadratic search would take sixteen times.
    small = seconds(256 * 1024)
    assert min(seconds(1024 * 1024) for _ in range(2)) < 8 * small + 0.5


@pytest.mark.parametrize(
    "filler", [" ", "\t", "\n", "\r\n", " \n", "#", "# \n", "-", "- ", "\n- ", "[", "(", '"', "'", "0", "<"]
)
def test_a_long_run_behind_a_name_is_read_once(filler: str) -> None:
    """What stands behind a name is given back to no other rule; a run of blanks took quadratic time once."""
    from time import perf_counter

    from agents.scenario_factory.intake.secrets import content_holds_secret
    from agents.scenario_factory.reporting.verify_bundle import leak_findings

    names = (
        "password:",
        "password =",
        "password: str =",
        "setPassword(",
        "password=>",
        "DB_TOKEN=",
        "password:\n  a1b2c3",
    )

    def seconds(size: int) -> float:
        run = filler * (size // len(filler))
        started = perf_counter()
        for name in names:
            content = (name + run + "x").encode()
            content_holds_secret(content)
            leak_findings(content)
        return perf_counter() - started

    small = seconds(16 * 1024)
    assert min(seconds(96 * 1024) for _ in range(2)) < 12 * small + 0.5


def _pdf(filters: bytes, body: bytes) -> bytes:
    return b"%PDF-1.7\n1 0 obj\n<< " + filters + b" >>\nstream\n" + body + b"\nendstream\nendobj\n"


def test_encoded_credential_fails() -> None:
    secret = ("gh" + "p_" + "a1B2" * 10).encode()
    flate = _pdf(b"/Filter /FlateDecode", zlib.compress(b"(" + secret + b") Tj"))
    for content in (
        flate,
        _pdf(b"/Filter /Fl#61teDecode", zlib.compress(secret)),
        _pdf(b"/Filter [/ASCII85Decode /FlateDecode]", base64.a85encode(zlib.compress(secret)) + b"~>"),
        _pdf(b"", b"<" + secret.hex().encode() + b"> Tj"),
        b"note: " + base64.b64encode(secret),
        b"note: " + base64.encodebytes(b"an ordinary beginning of a text " * 4 + secret),
        json.dumps({"note": base64.encodebytes(b"an ordinary beginning of a text " * 4 + secret).decode()}).encode(),
        json.dumps({"note": base64.b64encode(b"???>>>" + secret).decode()}).replace("/", "\\/").encode(),
        base64.b64encode(base64.b64encode(secret)),
        zip_bytes({"a.pdf": flate}),
    ):
        assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize(
    "outside",
    [
        b"<< /Contents (pass\\167ord = hunter2x) >>",
        b"<< /T (pass\\\nword = hunter2x) >>",
        b"<< /V (\xfe\xff" + "".join(f"\\000{char}" for char in "pass" + "word = hunter2x").encode() + b") >>",
        b"<< /T (note) /V (to\\153en: q8Zr2Lx0) >>",
    ],
)
def test_a_credential_in_an_escaped_string_outside_the_page_text_fails(outside: bytes) -> None:
    plain = _pdf(b"/Length 1", b"\x80(") + b"2 0 obj\n" + outside + b"\nendobj\n"
    packed = _pdf(b"/Type /ObjStm /Filter /FlateDecode", zlib.compress(b"2 0 " + outside))
    for content in (plain, packed):
        assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize("unit", [b"QUJD", b"A\\/", b"QUJDQUJDQUJDQUJD\n", b"QUJDQUJDQUJDQUJD\\n", b"Q\n"])
def test_looking_for_encoded_text_keeps_no_state_for_every_character(unit: bytes) -> None:
    """A run of several megabytes took hundreds of bytes of memory for each of its characters."""
    import tracemalloc

    from agents.scenario_factory.intake.decoding import DecodeBudget, _base64

    size = 2 * 1024 * 1024
    content = b"Q" * 16 + unit * (size // len(unit))
    tracemalloc.start()
    try:
        for offset in range(4):
            assert len(_base64(content, DecodeBudget(size), offset)) >= size // 4 - 64
        assert tracemalloc.get_traced_memory()[1] < 16 * 1024 * 1024
    finally:
        tracemalloc.stop()


def test_a_document_inside_a_document_is_quarantined() -> None:
    archive = zip_bytes({"a.txt": b"a"})
    for inner in (
        archive,
        b"note " + archive,
        _pdf(b"/Length 1", b"x"),
        b"\n" + _pdf(b"/Length 1", b"x"),
        b"\x1f\x8b\x08\0",
        b"note " * 40 + gzip.compress(b"a"),
        b"note " * 40 + bz2.compress(b"a"),
        b"note " * 40 + lzma.compress(b"a"),
        b"note " * 40 + b"7z\xbc\xaf\x27\x1c\x00\x04",
        b"note " * 40 + b"Rar!\x1a\x07\x01\x00",
        b"note " * 40 + b"\x28\xb5\x2f\xfd\x04\x00",
    ):
        for content in (
            _pdf(b"/Type /EmbeddedFile /Filter /FlateDecode", zlib.compress(inner)),
            _pdf(b"/Type /EmbeddedFile /Filter /ASCIIHexDecode", inner.hex().encode() + b">"),
            # A string outside and inside a stream.
            _pdf(b"/Length 1", b"x") + b"2 0 obj\n<" + inner.hex().encode() + b">\nendobj\n",
            _pdf(b"/Length 1", b"<" + inner.hex().encode() + b"> Tj"),
        ):
            assert _reasons(content) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT), inner[:8]
    for inner in (archive, _pdf(b"/Length 1", b"x")):
        for glued in (b"", b"x", b"xyz"):
            content = b'{"attachment": "' + glued + base64.b64encode(inner) + b'"}'
            assert _reasons(content) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT), (glued, inner[:8])
    assert _reasons(zip_bytes({"a.txt": _pdf(b"/Length 1", b"x") + archive})) == (
        "QUARANTINED",
        ScreeningReason.NESTED_ARCHIVE,
    )


def test_a_document_hidden_among_strings_is_quarantined() -> None:
    hidden = _pdf(b"/Filter /FlateDecode", zlib.compress(b"password=hunter2x"))
    packed = gzip.compress(b"password=hunter2x").hex().encode()
    outside = b"2 0 obj\n<" + b"41" * 1100 + b">\n<" + hidden.hex().encode() + b">\nendobj\n"
    for content in (
        # Behind more text than the start that is looked at.
        _pdf(b"/Length 1", b"x") + outside,
        _pdf(b"/Length 1", b"<" + b"41" * 1100 + b"> Tj <" + hidden.hex().encode() + b"> Tj"),
        # Encoded lines that are read as one run.
        base64.b64encode(b"ABC" * 400) + b"\n" + base64.b64encode(hidden) + b"\n",
        _pdf(b"/Length 1", b"<" + b"51554a44" * 400 + b"> Tj <" + base64.b64encode(hidden).hex().encode() + b"> Tj"),
        # In two pieces, neither of which is an archive.
        _pdf(b"/Length 1", b"<" + packed[:4] + b"> Tj <" + packed[4:] + b"> Tj"),
    ):
        assert _reasons(content) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT)


def test_text_before_an_image_filter_is_read() -> None:
    secret = b"(" + ("pass" + "word = hunter2x").encode() + b") Tj"
    content = _pdf(b"/Filter [/FlateDecode /DCTDecode]", zlib.compress(secret))
    assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize("prefix", [b"\n", b"note\n", b"x" * 1000])
def test_a_pdf_whose_header_stands_further_on_is_refused(prefix: bytes) -> None:
    content = prefix + _pdf(b"/Filter /ASCIIHexDecode", b"41>")
    assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.TYPE_MISMATCH)
    assert _reasons(zip_bytes({"a.txt": content})) == ("SCAN_FAIL", ScreeningReason.TYPE_MISMATCH)


def _rows(tag: int, data: bytes, columns: int) -> bytes:
    """PNG prediction of one-byte pixels, written out from its definition."""
    data += b" " * (-len(data) % columns)
    out = bytearray()
    above = bytes(columns)
    for start in range(0, len(data), columns):
        row = data[start : start + columns]
        out.append(tag)
        for index, value in enumerate(row):
            left = row[index - 1] if index else 0
            corner = above[index - 1] if index else 0
            up = above[index]
            distance = {near: abs(left + up - corner - near) for near in (corner, up, left)}
            paeth = next(near for near in (left, up, corner) if distance[near] == min(distance.values()))
            out.append((value - (0, left, up, (left + up) // 2, paeth)[tag]) & 255)
        above = row
    return bytes(out)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "shown",
    [
        b"[(pass) -10 (word = hunter2x)] TJ",
        b"[(our) -250 (pass) 5 (word) -300 (=) -300 (hunter2x)] TJ",
        b"[<70617373> -10 <776f7264203d2068756e7465723278>] TJ",
        b"(pass) Tj (word = hunter2x) Tj",
        b"% (\n[(pass)(w\\157rd = hun\\\nter2x)] TJ % )",
        b"BI /W 1 ID ( EI [(pass)(word = hunter2x)] TJ (end) Tj",
        b"[(pass)(word = hunt(er)2x)] TJ",
        b"[((((deep)))) (pass)(word = hunter2x ((())))] TJ",
        b"BI /W 1 ID % ( EI [(pass)(word = hunter2x)] TJ",
        b"(BI ID ) EI [(pass)(word = hunter2x)] TJ (a) Tj )",
        b"(never closed [(pass)(word = hunter2x)] TJ",
        b"[<7061\x007373> -10 <77\x006f\x007264203d2068756e7465723278>] TJ",
        b"[<7061z7373> -10 <776f7264203d2068756e7465723278>] TJ",
        b"BI /W 1 ID\x00( EI [(pass)(word = hunter2x)] TJ (end) Tj",
    ],
)
def test_a_credential_shown_in_pieces_fails(shown: bytes, packed: bool) -> None:
    content = _pdf(b"/Filter /FlateDecode", zlib.compress(shown)) if packed else _pdf(b"/Length 1", shown)
    assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


@pytest.mark.parametrize("tag", range(5))
def test_a_credential_behind_row_prediction_fails(tag: int) -> None:
    body = b"(synthetic invoice) Tj (" + ("pass" + "word = hunter2x").encode() + b") Tj"
    parameters = b"/Filter /FlateDecode /DecodeParms << /Predictor 1%d /Columns 7 >>" % tag
    content = _pdf(parameters, zlib.compress(_rows(tag, body, 7)))
    assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


def test_a_credential_behind_row_prediction_of_uneven_pixels_fails() -> None:
    """Three samples of four bits: a pixel of one and a half bytes counts as two."""
    body = ("(pass" + "word = hunter2x) Tj  ").encode()
    columns, width = 4, 6
    body += b" " * (-len(body) % width)
    predicted = b"".join(
        b"\x01" + bytes((row[i] - (row[i - 2] if i >= 2 else 0)) & 255 for i in range(width))
        for row in (body[start : start + width] for start in range(0, len(body), width))
    )
    parameters = b"<< /Predictor 11 /Colors 3 /BitsPerComponent 4 /Columns %d >>" % columns
    content = _pdf(b"/Filter /FlateDecode /DecodeParms " + parameters, zlib.compress(predicted))
    assert _reasons(content) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)


def test_a_stream_whose_dictionary_can_be_read_two_ways_is_quarantined() -> None:
    packed = zlib.compress(b"x")
    for dictionary in (
        b"/Filter /ASCIIHexDecode /Filter /FlateDecode",
        b"/Filter /FlateDecode /X << /Filter /FlateDecode >>",
        b"/Filter /FlateDecode /X 5 0 obj",
        b"/Filter /FlateDecode /X 5 0 obj << /Y 1",
        b"/Filter /FlateDecode /X (((a) ((b))) 5 0 obj << /Y 1",
        b"/Filter /FlateDecode /X 5 0 obj << /Y 1 >>",
        b"/Filter /FlateDecode >> 5 0 obj << /Y << >> >> << /Y 1",
        b"/Filter /FlateDecode /DecodeParms 5 0 R",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 2 /Columns 4 >>",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 5 0 R >>",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 1 /Columns 2 >>",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 1 >>",
        b"/Filter /FlateDecode /DecodeParms [5\x000\x00R]",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Colors 999999 /BitsPerComponent 8000 >>",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Colors 0 >>",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 12 /BitsPerComponent 3 >>",
        b"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 999999 >>",
        b"/Filter [/ASCIIHexDecode % ]\n /FlateDecode]",
        b"/Filter /FlateDecode /DecodeParms << %>>\n /Predictor 12 >>",
        b"/Filter [5 0 R]",
        b"/Filter [/FlateDecode 5 0 R]",
        b"/F /FlateDecode",
        b"/F[/FlateDecode]",
        b"/Filter /FlateDecode /DP << /Predictor 12 >>",
        b"/#46 /FlateDecode",
    ):
        assert _reasons(_pdf(dictionary, packed)) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT), dictionary
    # The keyword inside a string is text; what stands before it still counts.
    hidden = _pdf(
        b"/Filter /FlateDecode /X (5 0 obj)", zlib.compress(b"(" + ("gh" + "p_" + "a1B2" * 10).encode() + b") Tj")
    )
    assert _reasons(hidden) == ("SCAN_FAIL", ScreeningReason.SECRET_IN_CONTENT)
    early_end = _pdf(b"/Length 99", b"(endstream) Tj [(pass)(word = hunter2x)] TJ")
    assert _reasons(early_end) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT)


def test_text_escaped_more_often_than_it_is_decoded_fails() -> None:
    from agents.scenario_factory.intake.secrets import content_holds_secret

    deep = "synthetic"
    for _ in range(12):
        deep = deep.replace("%", "%25").replace("s", "%73")
    assert content_holds_secret(deep.encode())
    for ordinary in (r"C:\\\\server\\share", "\\" * 80, "100%25 of 5%2525", "&amp;amp;amp; done"):
        assert not content_holds_secret(ordinary.encode())


@pytest.mark.parametrize(
    "unit",
    [
        b"(\\",
        b"((a)",
        b"BI ",
        b"ID ",
        b"ID x EI ",
        b"<aa ",
        b"% (",
        b"/DecodeParms[",
        b"/Filter[",
        b"obj <<",
        b"/Encrypt%",
        b"/Filter[",
        b"/FilterX[",
        b"/DecodeParms[",
    ],
)
def test_reading_a_pdf_stays_linear(unit: bytes) -> None:
    from time import process_time

    body = unit * (512 * 1024 // len(unit))
    # Processor time: the other processes of the machine do not count.
    started = process_time()
    _reasons(_pdf(b"/Length 1", body))
    _reasons(_pdf(body, b"x"))
    _reasons(_pdf(b"/Filter /FlateDecode " + body, zlib.compress(b"x")))
    _reasons(b"%PDF-1.7\n" + body)
    assert process_time() - started < 20


def test_content_that_cannot_be_decoded_is_quarantined() -> None:
    for content in (
        _pdf(b"/Filter /LZWDecode", b"x"),
        _pdf(b"/Filter /FlateDecode", b"not compressed"),
        _pdf(b"/Filter 5 0 R", b"x"),
        b"%PDF-1.7\ntrailer\n<< /Encrypt 3 0 R >>\n",
        b"%PDF-1.7\ntrailer\n<< /Encr#79pt 3 0 R >>\n",
        b"%PDF-1.7\ntrailer\n<< /Encrypt % note\n 3 0 R >>\n",
        b"%PDF-1.7\ntrailer\n<< /Encrypt\x003 % note\n 0 R >>\n",
        b"%PDF-1.7\ntrailer\n<< /Encrypt%\r<< /V 1 >> >>\n",
        # A reader skips the comment and finds the stream; here its dictionary would be missed.
        b"%PDF-1.7\n1 0 obj\n<< /Filter /FlateDecode >>\n% note\nstream\n" + zlib.compress(b"x") + b"\nendstream\n",
    ):
        assert _reasons(content) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT)
    bomb = _pdf(b"/Filter /FlateDecode", zlib.compress(b"a" * 4096))
    limits = ScreeningLimits(max_total_uncompressed_bytes=1024)
    assert _reasons(bomb, limits=limits) == ("QUARANTINED", ScreeningReason.UNDECODABLE_CONTENT)


def test_clean_encoded_documents_pass() -> None:
    for content in (
        _pdf(b"/Filter /FlateDecode", zlib.compress(b"(Invoice 1) Tj <48656c6c6f> Tj")),
        _pdf(b"/Subtype /Image /Filter /DCTDecode", b"\xff\xd8\xff\xe0 pixels"),
        _pdf(b"", b"(a data stream of invoices) Tj"),
        _pdf(b"/Length 1", b"BT (See https://example.test) Tj 0 -12 Td (info@example.test) Tj ET"),
        _pdf(b"/Length 1", b"[(The pass) -10 (word is sent by post)] TJ"),
        _pdf(
            b"/Filter /FlateDecode /DecodeParms [<< /Predictor 12 /Columns 5 >>]", zlib.compress(_rows(2, b"plain", 5))
        ),
        _pdf(b"/Filter /FlateDecode /DecodeParms null", zlib.compress(b"(Invoice 1) Tj")),
        _pdf(b"/Subtype /Form /Resources << /Font << /F1 5 0 R >> >>", b"(Invoice 1) Tj"),
        _pdf(b"/Title (100% /F of it) /EncryptMetadata true", b"(Invoice 1) Tj"),
        _pdf(b"/Length 1", b"x") + b"% a comment between two objects\n" + _pdf(b"", b"y")[9:],
        _pdf(b"/Length 1", b"x") + b"2 0 obj\n<< /Type /Sig /Filter /Adobe.PPKLite >>\nendobj\n" + _pdf(b"", b"y")[9:],
        b"id;hash\n1;" + base64.b64encode(b"an ordinary value of a column"),
    ):
        assert _reasons(content) == ("SCAN_PASS", "")


def test_malware_verdict_quarantines_and_stores_nothing() -> None:
    outcome = run_intake(upload(eicar_marker()), store=_RecordingStore())

    (source,) = outcome.manifest.sources
    assert source.validation_status == "QUARANTINED"
    assert source.artifact_ref is None
    assert outcome.findings["src-1"] == (ScreeningReason.MALWARE_DETECTED,)


@pytest.mark.parametrize(
    ("scanner", "reason"),
    [
        (None, ScreeningReason.SCANNER_ABSENT),
        (FailingScannerDouble(), ScreeningReason.SCANNER_FAILED),
        (FixedScannerDouble(MalwareVerdict.UNCERTAIN), ScreeningReason.SCANNER_UNCERTAIN),
        (FixedScannerDouble(MalwareVerdict.CLEAN, digest="sha256:" + "0" * 64), ScreeningReason.SCANNER_UNCERTAIN),
    ],
)
def test_missing_failing_or_uncertain_scanner_quarantines(scanner: object, reason: ScreeningReason) -> None:
    outcome = run_intake(upload(), scanner=scanner, store=_RecordingStore())

    assert outcome.manifest.sources[0].validation_status == "QUARANTINED"
    assert outcome.findings["src-1"] == (reason,)
