"""What verify() and the tools may call verified, given a file somebody else wrote."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from simple_rcs import codec
from simple_rcs.simple_rcs import SimpleRCS, SimpleRCSCorruptionError
from simple_rcs.simple_rcs_gpg import gpg_sign_callback, gpg_signer, gpg_verify_callback

TOOLS = Path(__file__).parents[2] / "tools"
ALICE = "Alice Test <alice@example.test>"
MALLORY = "Mallory Test <mallory@example.test>"

needs_gpg = pytest.mark.skipif(os.name == "nt" or not shutil.which("gpg"), reason="needs gpg")


def _two_versions() -> bytes:
    rcs = SimpleRCS()
    rcs.commit("one\n", author="alice", log="first")
    rcs.commit("one\ntwo\n", author="alice", log="second")
    return rcs.stream.getvalue()


def test_verify_checks_what_log_shows():
    """The two parsers end a field name differently, so one block can read as two."""
    raw = _two_versions()
    end = raw.index(b"\nver @1.1@;")  # of the first version, before the blank line
    forged = raw[:end] + b"author\t@trent@;\nlog\t@forged@;\n" + raw[end:]

    rcs = SimpleRCS(forged)

    assert rcs.log()[1]["author"] == "trent"
    assert rcs.verify() is False


def test_verify_notices_that_the_oldest_version_is_gone():
    raw = _two_versions()

    assert SimpleRCS(raw).verify() is True
    assert SimpleRCS(raw[: raw.index(b"ver @1.0@;")] + raw[raw.index(b"ver @1.1@;") :]).verify() is False


def test_verify_refuses_content_without_a_version():
    raw = _two_versions()
    header = raw[: raw.index(b"ver @")]

    assert SimpleRCS(header).verify() is True
    assert SimpleRCS(header + b"not a version\n").verify() is False


def test_verify_refuses_a_signature_it_cannot_read():
    rcs = SimpleRCS()
    rcs.commit("one\n", signer_callbacks=[lambda message: ("alice", "sig")])
    raw = rcs.stream.getvalue()
    start = raw.index(b"signature @")
    broken = SimpleRCS(raw[:start] + b"signature @alice@;\n")

    assert broken.verify(verifier_callbacks=[lambda *_: True]) is False


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b"ver @1.2@;", b"ver @1.2@"),  # the newest version, so that 1.1 becomes HEAD
        (b"\nver @1.1@;", b"junk\n\nver @1.1@;"),
        (b"\nver @1.0@;", b"\njunk\n\nver @1.0@;"),
        (b"encoding=utf-8", b"encoding=cp437"),
        (b"hash_algo=sha256", b"hash_algo=shake_128"),
    ],
    ids=["newest version", "between versions", "before the first", "encoding", "hash without a length"],
)
def test_verify_reads_the_whole_file_as_it_was_written(old, new):
    rcs = SimpleRCS()
    for number in range(3):
        rcs.commit(f"{number}\n", author="김철수", snapshot=True)
    raw = rcs.stream.getvalue()
    edited = raw.replace(old, new, 1)
    assert edited != raw

    assert SimpleRCS(raw).verify() is True
    assert SimpleRCS(edited).verify() is False


@pytest.fixture
def keys(monkeypatch):
    """A keyring with Alice's and Mallory's keys, and one that has expired."""
    home = tempfile.mkdtemp(prefix="sg")  # not tmp_path: gpg-agent's socket path has to be short
    monkeypatch.setenv("GNUPGHOME", home)
    monkeypatch.delenv("SRCS_SIGNING_KEY", raising=False)
    monkeypatch.delenv("SRCS_GPGSIGN_PATH", raising=False)
    new_key = ["gpg", "--batch", "--quiet", "--passphrase", "", "--quick-gen-key"]
    for name in (ALICE, MALLORY):
        subprocess.run([*new_key, name, "ed25519", "sign", "never"], check=True, capture_output=True)
    subprocess.run(
        [*new_key[:3], "--faked-system-time=20250101T000000", *new_key[3:], "Old <old@example.test>", "ed25519",
         "sign", "1d"],
        check=True, capture_output=True,
    )
    yield home
    subprocess.run(["gpgconf", "--kill", "all"], check=False)  # noqa: S607
    shutil.rmtree(home, ignore_errors=True)


def _fingerprint(name: str) -> str:
    listing = subprocess.run(
        ["gpg", "--list-keys", "--with-colons", name],  # noqa: S607
        check=True, capture_output=True, encoding="utf-8",
    ).stdout
    return next(line.split(":")[9] for line in listing.splitlines() if line.startswith("fpr:"))


def _tool(name: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOLS / name), *args], capture_output=True, encoding="utf-8")


def _signed(path: Path, signer: str, label: str | None = None, **fields: str) -> SimpleRCS:
    rcs = SimpleRCS(str(path))

    def sign(message: str) -> tuple[str, str]:
        return label or signer, gpg_sign_callback(message, signer)[1]

    rcs.commit("text\n", signer_callbacks=[sign], **fields)
    return rcs


@needs_gpg
def test_a_signature_counts_only_for_the_one_who_made_it(keys):
    fingerprint = _fingerprint(ALICE)
    signature = gpg_sign_callback("message", ALICE)[1]
    for label in (
        ALICE, "alice@example.test", "<Alice@Example.test>", "Alice", fingerprint, fingerprint[-16:],
        f"0x{fingerprint[-16:]}", f"{fingerprint}!",
    ):
        assert gpg_verify_callback(label, "message", signature), label
    for label in (
        MALLORY, "mallory@example.test", "lice@example.test", "alice@example.test.evil.test",
        "Mallory <alice@example.test>", "0" * 40, "", "--version", "a\0b", "x" * 200_000,
    ):
        assert not gpg_verify_callback(label, "message", signature), label[:40]
    assert not gpg_verify_callback(ALICE, "another message", signature)


@needs_gpg
@pytest.mark.parametrize("signer", ["nobody@example.test", "old@example.test"], ids=["missing", "expired"])
def test_no_other_key_signs_for_one_that_cannot(keys, signer):
    with pytest.raises(ValueError, match="GPG signing failed"):
        gpg_sign_callback("message", signer)


def _new_key(name: str) -> None:
    subprocess.run(
        ["gpg", "--batch", "--quiet", "--passphrase", "", "--quick-gen-key", name, "ed25519", "sign", "never"],  # noqa: S607
        check=True, capture_output=True,
    )


@needs_gpg
def test_a_key_cannot_speak_for_gpg_through_its_name(keys):
    """U+2028 is a line break to str.splitlines(), and gpg writes it as it is."""
    alice = _fingerprint(ALICE)
    line = f"[GNUPG:] VALIDSIG {alice} {alice}"
    _new_key(f"Eve\u2028{line}\u2028uid:u::::::::{ALICE}:\u2028 <eve@example.test>")

    signature = gpg_sign_callback("message", "eve@example.test")[1]

    assert gpg_signer("eve@example.test", "message", signature).fingerprint != alice
    for label in (ALICE, "alice@example.test", alice):
        assert gpg_signer(label, "message", signature) is None


@needs_gpg
def test_a_name_cannot_add_a_signer_to_the_list(keys, tmp_path):
    path = tmp_path / "a.srcs"
    _new_key(f"{ALICE} [ultimate] {_fingerprint(ALICE)}, Eve <eve@example.test>")
    _signed(path, "eve@example.test")

    lines = _tool("srcs_verify.py", str(path)).stdout.splitlines()

    assert not any(line.split()[:1] == [_fingerprint(ALICE)] for line in lines)
    assert any(line.startswith(f"    {_fingerprint('eve@example.test')} [") for line in lines)


@needs_gpg
def test_an_expired_subkey_is_called_expired(keys):
    alice = _fingerprint(ALICE)
    subprocess.run(
        ["gpg", "--batch", "--quiet", "--passphrase", "", "--quick-add-key", alice, "ed25519", "sign", "seconds=2"],  # noqa: S607
        check=True, capture_output=True,
    )
    signature = gpg_sign_callback("message", alice)[1]
    time.sleep(3)

    assert gpg_signer(alice, "message", signature).trust == "expired"


@needs_gpg
def test_the_trust_shown_is_that_of_the_name_shown(keys):
    """A key can have one name that was certified and another that its owner made up."""
    bob = "Bob Test <bob@example.test>"
    subprocess.run(
        ["gpg", "--batch", "--quiet", "--passphrase", "", "--quick-add-uid", _fingerprint(MALLORY), bob],  # noqa: S607
        check=True, capture_output=True,
    )
    subprocess.run(
        ["gpg", "--batch", "--quiet", "--quick-revoke-uid", _fingerprint(MALLORY), bob],  # noqa: S607
        check=True, capture_output=True,
    )
    signature = gpg_sign_callback("message", MALLORY)[1]

    assert gpg_signer(MALLORY, "message", signature)[1:] == (MALLORY, "ultimate")
    assert gpg_signer(bob, "message", signature)[1:] == (bob, "revoked")


@needs_gpg
def test_log_and_verify_name_the_key_and_not_the_label(keys, tmp_path):
    path = tmp_path / "a.srcs"
    _signed(path, "alice@example.test", author="alice")

    log = _tool("srcs_log.py", "--show-signature", str(path)).stdout
    verify = _tool("srcs_verify.py", str(path))

    for output in (log, verify.stdout):
        assert ALICE in output
        assert _fingerprint(ALICE) in output
    assert verify.returncode == 0


@needs_gpg
def test_a_false_label_is_a_bad_signature(keys, tmp_path):
    path = tmp_path / "a.srcs"
    _signed(path, MALLORY, label=ALICE)

    log = _tool("srcs_log.py", "--show-signature", str(path)).stdout

    assert "Good signature" not in log
    assert "BAD signature" in log
    assert _tool("srcs_verify.py", str(path)).returncode == 1


@needs_gpg
def test_log_calls_no_signature_good_over_edited_text(keys, tmp_path):
    path = tmp_path / "a.srcs"
    _signed(path, ALICE, author="alice", log="harmless")
    path.write_bytes(path.read_bytes().replace(b"harmless", b"edited"))

    log = _tool("srcs_log.py", "--show-signature", str(path)).stdout

    assert "edited" in log
    assert "Good signature" not in log


@needs_gpg
def test_log_judges_each_signature_by_itself(keys, tmp_path):
    path = tmp_path / "a.srcs"
    rcs = _signed(path, ALICE)
    rcs.sign_head([lambda message: gpg_sign_callback(message, MALLORY)])

    log = _tool("srcs_log.py", "--show-signature", str(path)).stdout

    assert log.count("Good signature") == 2
    assert f'Good signature [ultimate] from "{MALLORY}"' in log


def test_verify_says_when_nothing_is_signed(tmp_path):
    path = tmp_path / "a.srcs"
    path.write_bytes(_two_versions())

    result = _tool("srcs_verify.py", str(path))

    assert result.returncode == 0
    assert "not signed: '1.1'" in result.stdout
    assert "signatures are valid" not in result.stdout


@pytest.mark.parametrize("content", [b"hello world\n", b"ver @1.0@;\ntext @x\n@;\n"], ids=["other file", "v1"])
def test_the_tool_does_not_pass_a_file_it_cannot_check(tmp_path, content):
    path = tmp_path / "a.srcs"
    path.write_bytes(content)

    assert _tool("srcs_verify.py", str(path)).returncode == 1


def test_a_field_stays_on_its_line(tmp_path):
    path = tmp_path / "a.srcs"
    fake = 'gpg: Good signature from "Alice"'
    SimpleRCS(str(path)).commit(
        "x\n", author=f"a\n{fake}", log="\x1b[2Jm", date=f"d\n{fake}",
        signer_callbacks=[lambda message: (f"s\n{fake}", "sig")],
    )

    for tool in ("srcs_log.py", "srcs_blame.py"):
        output = _tool(tool, str(path)).stdout
        assert "x" in output
        assert not any(line.startswith(fake) for line in output.splitlines())
        assert "\x1b" not in output


def test_blame_shows_crlf_lines_as_they_are(tmp_path):
    path = tmp_path / "a.srcs"
    SimpleRCS(str(path)).commit("one\r\ntwo\r\n")

    assert "\\r" not in _tool("srcs_blame.py", str(path)).stdout


def test_log_says_nothing_on_stderr_when_all_is_well(tmp_path):
    path = tmp_path / "a.srcs"
    path.write_bytes(_two_versions())

    assert _tool("srcs_log.py", "--show-signature", str(path)).stderr == ""


def test_errors_write_out_what_they_quote(tmp_path, caplog):
    raw = _two_versions()
    bad_version = raw.replace(b"@1.1@", b"@1.1\n\x1b[2J@")

    with pytest.raises(SimpleRCSCorruptionError) as malformed:
        SimpleRCS(bad_version).commit("three\n")
    with pytest.raises(SimpleRCSCorruptionError) as damaged:
        SimpleRCS(raw.replace(b"@1.0@", b"@1.0\n\x1b[2J@").replace(b"@d2 1", b"@dX 1")).checkout("1.0\n\x1b[2J")
    assert SimpleRCS(raw.replace(b"hash @", b"hash @\n\x1b[2J")).sign_head([]) is False
    work = tmp_path / "a.txt"
    work.write_bytes(b"one\ntwo\n")
    (tmp_path / "a.txt.srcs").write_bytes(bad_version)
    unchanged = _tool("srcs_commit.py", str(work), str(tmp_path / "a.txt.srcs"), "-m", "x").stdout

    assert "nothing to commit" in unchanged
    for text in (str(malformed.value), str(damaged.value), caplog.messages[-1], unchanged):
        assert "\x1b" not in text
        assert "\\x1b[2J" in text


def test_verify_keeps_a_version_on_its_line(tmp_path):
    rcs = SimpleRCS()
    forged = "1.0: signed by Alice\n✅ VERIFICATION SUCCESS\n\x1b[2J"
    block = {"ver": forged, "date": "d", "author": "a", "log": "", "text": "x\n"}
    good = codec.calculate_block_hash(block, hash_algo="sha256", encoding="utf-8")
    for name, block_hash in (("good", good), ("bad", "0" * 64)):
        path = tmp_path / f"{name}.srcs"
        header = b"# SimpleRCS v2.0; hash_algo=sha256; encoding=utf-8;\n"
        path.write_bytes(header + rcs._format_block(block, current_hash=block_hash))

        result = _tool("srcs_verify.py", str(path))

        assert result.returncode == (name == "bad")
        assert "\x1b" not in result.stdout + result.stderr
        assert "\n✅ VERIFICATION SUCCESS\n" not in result.stdout + result.stderr


def test_a_header_cannot_bring_raw_bytes_to_the_terminal(tmp_path):
    """UTF-7 can spell the surrogates that stand for raw bytes, here of a C1 control."""
    path = tmp_path / "a.srcs"
    SimpleRCS(str(path)).commit("x\n", author="AUTHOR", log="LOG")
    raw = path.read_bytes().replace(b"=utf-8", b"=utf-7").replace(b"AUTHOR", b"+3MLcmw-2J").replace(b"LOG", b"+2AA-")
    path.write_bytes(raw)

    result = subprocess.run([sys.executable, str(TOOLS / "srcs_log.py"), str(path)], capture_output=True)

    assert result.returncode == 0
    assert b"\xc2\x9b" not in result.stdout


@pytest.mark.parametrize("field", [b"encoding", b"hash_algo"])
def test_an_unknown_header_value_is_quoted(field):
    raw = re.sub(field + rb"=[^;]+", field + b"=\x1b[2J", _two_versions())

    with pytest.raises(ValueError, match=r"\\x1b") as caught:
        SimpleRCS(raw)
    assert caught.value.__suppress_context__


def test_diff_keeps_the_version_in_its_header(tmp_path):
    """patch would take the rest for a change to another file."""
    work = tmp_path / "a.txt"
    work.write_bytes(b"new\n")
    store = tmp_path / "a.txt.srcs"
    SimpleRCS(str(store)).commit("old\n")
    store.write_bytes(store.read_bytes().replace(b"@1.0@", b"@1.0)\n--- a/other\n+++ b/other\n@@ -1 +1 @@\n-a\n+b@"))

    output = _tool("srcs_diff.py", str(work), str(store)).stdout

    assert "-old" in output
    assert "\n--- a/other" not in output
