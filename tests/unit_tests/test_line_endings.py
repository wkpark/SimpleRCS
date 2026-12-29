"""Older versions of text whose lines do not all end in a plain "\\n"."""

import importlib
import io
import re

import pytest

from simple_rcs import matchers
from simple_rcs.simple_rcs import SimpleRCS


@pytest.fixture(params=matchers.available_backends())
def backend(request, monkeypatch):
    monkeypatch.setenv(matchers.ENV_VAR, request.param)
    importlib.reload(matchers)
    yield request.param
    monkeypatch.undo()
    importlib.reload(matchers)


# What str.splitlines() breaks at and bytes.splitlines() does not.
ONLY_STR_BREAKS = ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]


@pytest.mark.parametrize(
    "versions",
    [
        *(
            [f"a{char}b\nc\nd\n", f"a{char}B\nc\nd\n", f"a{char}B\nc\nD\n", "c\n", f"x{char}\n"]
            for char in ONLY_STR_BREAKS
        ),
        ["a\r\nb\r\nc\r\n", "a\r\nB\r\nc\r\n", "a\r\n\r\nc\r\n", "c\r\n"],
        ["a\nb\n", "a\r\nb\r\n", "a\nb\r\n", "a\nb\n"],  # only the endings change
        ["a\rb\nc\nd\n", "a\rb\nc\nD\n", "A\rb\nc\nD\n", "c\n"],
        ["a\rb\rc\r\n", "a\rB\rc\r\n", "a\r\r\n", "\n"],
        ["a\rb\n", "b\n", "a\r\rb\n", "c\n"],  # a delta whose last line ends in a lone "\r"
    ],
    ids=ascii,
)
def test_every_version_comes_back(backend, versions):
    rcs = SimpleRCS()
    for text in versions:
        rcs.commit(text, author="u", log="m")

    assert [rcs.checkout(f"1.{i}") for i in range(len(versions))] == versions
    assert rcs.verify()


def test_blame_counts_lines_as_the_delta_does(backend):
    rcs = SimpleRCS()
    rcs.commit("a\u2028b\nc\nd\n", author="u", log="m")
    rcs.commit("a\u2028b\nc\nD\n", author="u", log="m")

    assert [(line["line"], line["ver"]) for line in rcs.blame()] == [("a\u2028b", "1.0"), ("c", "1.0"), ("D", "1.1")]


@pytest.mark.parametrize(
    ("head", "delta", "older"),
    [
        ("a\r\nB\r\n", "d2 1\na2 1\nb\r\n", "a\r\nb\r\n"),
        ("a\u2028b\nC\n", "d2 1\na2 1\nc\n", "a\u2028b\nc\n"),
        ("a\rb\nC\n", "d3 1\na3 1\nc\n", "a\rb\nc\n"),  # a lone "\r" has always counted as a line
    ],
    ids=["CRLF", "U+2028", "lone CR"],
)
def test_a_history_written_before_the_fix_reads_right(head, delta, older):
    """The deltas 0.2.6 wrote were good; reading them was not."""
    rcs = SimpleRCS(
        f"ver @1.0@;\ndate @2026-01-01T00:00:00@;\nauthor @u@;\nlog @a@;\ndelta @{delta}@;\n\n"
        f"ver @1.1@;\ndate @2026-01-01T00:00:01@;\nauthor @u@;\nlog @b@;\ntext @{head}@;\n\n"
    )
    assert rcs.checkout("1.0") == older


@pytest.mark.parametrize(("old", "new"), [("a\r\nb\r\nc\r\n", "a\r\nB\r\nc\r\n"), ("a\r\nb\r\n", "a\r\nB\r\n")])
def test_a_crlf_delta_without_its_final_newline_reads_right(old, new):
    """0.1.0 and 0.2.0 left out the last "\\n" of a delta, so "b\\r\\n" is on disk as "b\\r"."""
    rcs = SimpleRCS()
    rcs.commit(old, author="u", log="m")
    rcs.commit(new, author="u", log="m")
    data = rcs.get_bytes()
    assert data.count(b"b\r\n@;") == 1

    early = SimpleRCS(data.replace(b"b\r\n@;", b"b\r@;"))

    assert early.checkout("1.0") == old
    assert early.verify()


def test_a_commit_on_top_of_an_early_history_keeps_the_last_newline():
    meta = "date @d@;\nauthor @u@;\nlog @m@;\n"
    # What 0.2.6 stored for "a\r\nb\r\n", then "a\r\nb\r\r\n".
    rcs = SimpleRCS(f"ver @1.0@;\n{meta}delta @d3 1\n@;\n\nver @1.1@;\n{meta}text @a\r\nb\r\r\n@;\n\n")
    rcs.commit("a\r\nb\r\n", author="u", log="m")

    assert rcs.checkout("1.0") == "a\r\nb\r\n"


@pytest.mark.parametrize(
    ("versions", "deltas"),
    [
        (["a\nb\n", "a\r\nb\r\n", "a\nB\n"], [b"", b"d2 1\na2 1\nb\r\n"]),
        (["a\r\nb\r\n", "a\nb\n", "a\r\nB\r\n"], [b"", b"d2 1\na2 1\nb\n"]),
        (["a\r\nb\n", "a\r\nb\r\nc\n"], [b"d3 1\n"]),  # commit() ended "a\r\nb" with "\n"
    ],
    ids=["LF saved as CRLF once", "CRLF saved as LF once", "CRLF without a final newline"],
)
def test_the_hash_tells_endings_that_a_delta_left_out(versions, deltas):
    """0.2.6 took lines for equal when only their endings differed."""
    rcs = SimpleRCS()
    for text in versions:
        rcs.commit(text, author="u", log="m")
    stored = iter(deltas)
    released = SimpleRCS(re.sub(rb"delta @[^@]*@;", lambda _: b"delta @" + next(stored) + b"@;", rcs.get_bytes()))

    assert [released.checkout(f"1.{i}") for i in range(len(versions))] == versions
    assert released.verify()


@pytest.mark.parametrize("snapshot", [False, True])
def test_verify_reports_a_full_text_whose_endings_were_changed(snapshot):
    """As git does to a history file under `text=auto`. A full text has nothing left out to look for."""
    rcs = SimpleRCS()
    rcs.commit("a\r\nb\r\n", author="u", log="m")
    rcs.commit("a\r\nB\r\n", author="u", log="m", snapshot=snapshot)
    data = rcs.get_bytes()
    full = b"text @a\r\nb\r\n@;" if snapshot else b"text @a\r\nB\r\n@;"
    assert data.count(full) == 1

    changed = SimpleRCS(data.replace(full, full.replace(b"\r\n", b"\n")))

    assert not changed.verify()


def test_lines_that_differ_only_in_their_ending_are_replaced(backend):
    lines = [b"line %d\n" % i for i in range(3000)]
    text = b"".join(lines)

    opcodes = list(matchers.new_matcher(io.BytesIO(text), io.BytesIO(text.replace(b"\n", b"\r\n"))).get_opcodes())
    mixed = b"".join(lines[:10] + [lines[10].replace(b"\n", b"\r\n")] + lines[11:])
    one = list(matchers.new_matcher(io.BytesIO(text), io.BytesIO(mixed)).get_opcodes())

    assert opcodes == [("replace", 0, 3000, 0, 3000)]
    assert one == [("equal", 0, 10, 0, 10), ("replace", 10, 11, 10, 11), ("equal", 11, 3000, 11, 3000)]
