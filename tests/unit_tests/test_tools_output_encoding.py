"""The tools write UTF-8 whatever the system encoding is.

Redirected output on Windows uses the ANSI code page before Python 3.15.
PYTHONIOENCODING stands in for it here, so this is checked on any platform.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from simple_rcs.simple_rcs import SimpleRCS
from simple_rcs.simple_rcs_gpg import get_gpg_uid, gpg_sign_callback

TOOLS = Path(__file__).parents[2] / "tools"
NAME = "한글.txt"
STORE = f"{NAME}.srcs"


@pytest.fixture
def history(tmp_path):
    rcs = SimpleRCS(str(tmp_path / STORE))
    rcs.commit("첫 줄\n", author="홍길동", log="처음 저장")
    rcs.commit("첫 줄\n둘째 줄\n", author="홍길동", log="줄 추가")
    del rcs
    (tmp_path / NAME).write_bytes("첫 줄\n둘째 줄\n셋째 줄\n".encode())
    return tmp_path


@pytest.mark.parametrize("system_encoding", ["cp1252", "cp949"])
@pytest.mark.parametrize(
    ("args", "status", "expected"),
    [
        (["srcs_diff.py", NAME], 0, "+셋째 줄"),
        (["srcs_log.py", STORE], 0, "    줄 추가"),
        (["srcs_blame.py", NAME], 0, "둘째 줄"),
        (["srcs_commit.py", NAME, "-m", "또 저장", "--no-sign"], 0, f"Successfully committed '{NAME}'"),
        (["srcs_verify.py", STORE], 0, "VERIFICATION SUCCESS"),
        (["srcs_sign_head.py", "없음.srcs"], 1, "Error: File '없음.srcs' not found."),
    ],
    ids=lambda value: value[0] if isinstance(value, list) else "",
)
def test_output_is_utf8(history, args, status, expected, system_encoding):
    result = subprocess.run(
        [sys.executable, str(TOOLS / args[0]), *args[1:]],
        cwd=history, capture_output=True, env={**os.environ, "PYTHONIOENCODING": system_encoding},
    )

    assert result.returncode == status, result.stderr.decode(errors="replace")
    assert expected in result.stdout.decode("utf-8")


@pytest.mark.skipif(os.name == "nt", reason="a file name is not bytes on Windows")
@pytest.mark.parametrize("tool", ["blame", "commit", "diff", "log", "sign_head", "verify"])
def test_a_name_that_is_not_utf8_comes_out_as_it_is(tmp_path, tool):
    options = ["-m", "x"] if tool == "commit" else []
    result = subprocess.run(
        [sys.executable, str(TOOLS / f"srcs_{tool}.py"), b"\xff.txt", *options],
        cwd=tmp_path, capture_output=True, env={**os.environ, "PYTHONIOENCODING": "utf-8:strict"},
    )

    assert b"\xff.txt" in result.stdout, result.stderr.decode()


def _fake_gpg(directory: Path) -> Path:
    """A gpg that lists four keys, warns in cp949, and logs its arguments in gpg.log."""
    keys = [
        ("u", "0123456789ABCDEF", "scSC", "First <a@example.com>"),
        ("u", "123456789ABCDEF0", "scSC", "홍길동 José <a@example.com>"),
        ("u", "3456789ABCDEF012", "caCA", "Login only <a@example.com>"),
        ("e", "23456789ABCDEF01", "sc", "만료 José <a@example.com>"),
    ]
    listing = "".join(
        f"sec:{v}:255:22:{key}{':' * 7}{can}:\nuid:{v}{':' * 8}{name}:\n" for v, key, can, name in keys
    ).encode()
    script = directory / "gpg.py"
    script.write_text(
        "import sys\n"
        f"open({str(directory / 'gpg.log')!r}, 'a').write(ascii(sys.argv[1:]) + '\\n')\n"
        f"sys.stdout.buffer.write({listing!r})\n"
        f"sys.stderr.buffer.write({'경고'.encode('cp949')!r})\n"
    )
    gpg = directory / ("gpg.cmd" if os.name == "nt" else "gpg.sh")
    head, arguments = ("@", "%*") if os.name == "nt" else ("#!/bin/sh\n", '"$@"')
    gpg.write_text(f'{head}"{sys.executable}" "{script}" {arguments}\n')
    gpg.chmod(0o755)
    return gpg


def test_a_signer_name_is_read_as_utf8(history):
    """gpg lists keys in UTF-8 but warns in the system encoding."""
    SimpleRCS(str(history / STORE)).sign_head([lambda message: ("KEYID", "sig")])
    # Off Windows, an ASCII system encoding: the C locale without Python's UTF-8 overrides.
    ascii_locale = {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}

    result = subprocess.run(
        [sys.executable, str(TOOLS / "srcs_log.py"), STORE],
        cwd=history, capture_output=True,
        env={**os.environ, **ascii_locale, "SRCS_GPGSIGN_PATH": str(_fake_gpg(history))},
    )

    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert 'Signer: "만료 José <a@example.com>"' in result.stdout.decode("utf-8")


@pytest.mark.parametrize(
    ("given", "signing_key", "key", "name"),
    [
        ("me@example.com", "other@example.com", "me@example.com", "me@example.com"),
        (None, "a@example.com", "123456789ABCDEF0", "홍길동 José <a@example.com>"),
        (None, "123456789ABCDEF0!", "123456789ABCDEF0!", "홍길동 José <a@example.com>"),
        (None, "", "0123456789ABCDEF", "First <a@example.com>"),
    ],
    ids=["argument", "last usable match", "chosen subkey", "first secret key"],
)
def test_gpg_signs_with_the_key_whose_name_is_recorded(tmp_path, monkeypatch, given, signing_key, key, name):
    """Told by name or address, gpg may sign with another key and say nothing."""
    monkeypatch.setenv("SRCS_GPGSIGN_PATH", str(_fake_gpg(tmp_path)))
    monkeypatch.setenv("SRCS_SIGNING_KEY", signing_key)

    signer_id, _ = gpg_sign_callback("message", given)

    assert signer_id == name
    assert f"'--local-user={key}'" in (tmp_path / "gpg.log").read_text().splitlines()[-1]


def test_signing_works_at_a_windows_console(tmp_path, monkeypatch):
    """Windows has terminals but no os.ttyname()."""
    monkeypatch.setenv("SRCS_GPGSIGN_PATH", str(_fake_gpg(tmp_path)))
    monkeypatch.delattr(os, "ttyname", raising=False)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: True))

    assert gpg_sign_callback("message", "me@example.com")[0] == "me@example.com"


def test_why_gpg_did_not_sign_is_told_in_any_encoding(monkeypatch):
    def fail(*_args, **_kwargs):
        raise subprocess.CalledProcessError(2, "gpg", stderr="gpg: 키가 없음".encode("cp949"))

    monkeypatch.setattr(subprocess, "run", fail)

    with pytest.raises(ValueError, match="GPG signing failed: gpg: "):
        gpg_sign_callback("message", "me@example.com")


def test_a_signer_is_looked_up_as_a_name_and_nothing_else(tmp_path, monkeypatch):
    """As the key to sign with is."""
    monkeypatch.setenv("SRCS_GPGSIGN_PATH", str(_fake_gpg(tmp_path)))

    get_gpg_uid("--version")

    assert "'--', '--version']" in (tmp_path / "gpg.log").read_text().splitlines()[-1]
