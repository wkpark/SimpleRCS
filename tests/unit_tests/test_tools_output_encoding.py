"""The tools write UTF-8 whatever the system encoding is.

Redirected output on Windows uses the ANSI code page before Python 3.15.
PYTHONIOENCODING stands in for it here, so this is checked on any platform.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from simple_rcs.simple_rcs import SimpleRCS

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


def test_a_signer_name_is_read_as_utf8(history):
    """gpg lists keys in UTF-8 but warns in the system encoding."""
    SimpleRCS(str(history / STORE)).sign_head([lambda message: ("KEYID", "sig")])
    listing = f"pub:u:\nuid:u{':' * 8}홍길동 José <a@example.com>:\n".encode()
    (history / "gpg.py").write_text(
        f"import sys; sys.stdout.buffer.write({listing!r}); sys.stderr.buffer.write({'경고'.encode('cp949')!r})"
    )
    launcher, prefix = ("gpg.cmd", "@") if os.name == "nt" else ("gpg.sh", "#!/bin/sh\n")
    gpg = history / launcher
    gpg.write_text(f'{prefix}"{sys.executable}" gpg.py\n')
    gpg.chmod(0o755)
    # Off Windows, an ASCII system encoding: the C locale without Python's UTF-8 overrides.
    ascii_locale = {"LC_ALL": "C", "PYTHONUTF8": "0", "PYTHONCOERCECLOCALE": "0"}

    result = subprocess.run(
        [sys.executable, str(TOOLS / "srcs_log.py"), STORE],
        cwd=history, capture_output=True, env={**os.environ, **ascii_locale, "SRCS_GPGSIGN_PATH": str(gpg)},
    )

    assert result.returncode == 0, result.stderr.decode(errors="replace")
    assert 'Signer: "홍길동 José <a@example.com>"' in result.stdout.decode("utf-8")
