import logging
import os
import re
import subprocess
import sys
import tempfile
from typing import NamedTuple

logger = logging.getLogger(__name__)
# Basic logging config if not already configured by application
if not logging.root.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def _get_gpg_command() -> str:
    """Determines the GPG command to use based on SRCS_GPGSIGN_PATH or system PATH."""
    return os.environ.get("SRCS_GPGSIGN_PATH", "gpg")


def get_gpg_uid(key_id: str) -> tuple[str, str]:  # noqa: C901
    """
    Retrieves the User ID (Name <email>) and trust level string associated with a GPG key ID.
    Returns a tuple (uid_string, trust_level_string) or (key_id, "unknown") if lookup fails.
    Trust level is 'u' (ultimate), 'f' (fully), 'm' (marginal), 'q' (undefined), 'n' (never), 'e' (expired).
    """
    gpg_cmd = _get_gpg_command()
    try:
        # Check if key_id is valid to avoid "No public key" error output being misinterpreted or raising exception
        res = subprocess.run(
            [gpg_cmd, "--list-keys", "--with-colons", "--", key_id],
            capture_output=True,
            encoding="utf-8",  # of --with-colons, always
            errors="replace",  # for stderr, which is in the system encoding
            check=True,
        )

        uid_string = key_id
        trust_level = "unknown"

        for line in res.stdout.split("\n"):
            parts = line.split(":")

            # pub:u:4096:1:KEYID:...
            # Index 1 is trust (validity)
            if line.startswith("pub:"):
                if len(parts) > 1 and parts[1]:
                    owner_trust_char = parts[1]
                    if owner_trust_char == "u":
                        trust_level = "ultimate"
                    elif owner_trust_char == "f":
                        trust_level = "fully"
                    elif owner_trust_char == "m":
                        trust_level = "marginal"
                    elif owner_trust_char == "q":
                        trust_level = "undefined"
                    elif owner_trust_char == "n":
                        trust_level = "never"
                    elif owner_trust_char == "e":
                        trust_level = "expired"
                    elif owner_trust_char == "-":
                        trust_level = "unknown"

            if line.startswith("uid:"):
                if len(parts) > 9:
                    uid_string = parts[9].strip()
                    # Also try to get trust level from UID line if pub line wasn't parsed
                    # or if UID specific trust is available.
                    if len(parts) > 1 and parts[1]:
                        uid_trust_char = parts[1]
                        if trust_level == "unknown" and uid_trust_char in "ufmqne":
                            if uid_trust_char == "u":
                                trust_level = "ultimate"
                            elif uid_trust_char == "f":
                                trust_level = "fully"
                            elif uid_trust_char == "m":
                                trust_level = "marginal"

        return uid_string, trust_level
    except (subprocess.CalledProcessError, OSError, ValueError) as e:  # the last two: too long, or a NUL
        logger.warning(f"GPG key lookup for {key_id[:100]!r} failed: {e}")

    return key_id, "unknown"


def _default_signer() -> tuple[str, str]:
    """
    Returns the key to sign with, as gpg should be told, and the name to record for it.

    Both come from one listing entry. Looked up apart, they can be two different keys.
    """
    wanted = os.environ.get("SRCS_SIGNING_KEY", "")
    gpg_cmd = _get_gpg_command()
    signers = []
    try:
        res = subprocess.run(
            [gpg_cmd, "--list-secret-keys", "--with-colons", *(["--", wanted] if wanted else [])],
            capture_output=True,
            encoding="utf-8",  # of --with-colons, always
            errors="replace",  # for stderr, which is in the system encoding
            check=True,
        )
        key = ""
        for line in res.stdout.splitlines():
            parts = line.split(":")
            if line.startswith("sec:"):
                # A capital S: the key can sign now, so it is not expired or revoked.
                key = parts[4] if len(parts) > 11 and "S" in parts[11] else ""
            elif line.startswith("uid:") and len(parts) > 9 and key and parts[1] != "r":  # a revoked name
                # Extract UID string, e.g., "Won-Kyu Park <wkpark@gmail.com>"
                signers.append((key, parts[9].strip()))
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logger.warning(f"GPG --list-secret-keys failed: {e}.")

    if not signers:
        return wanted, wanted or "unknown_gpg_user"
    key, name = signers[-1 if wanted else 0]
    # "KEYID!" picks a subkey, which the listing's key ID would undo.
    return (wanted if wanted.endswith("!") else key), name


def get_default_signer_id() -> str:
    """
    Determines the GPG signer ID. Prioritizes SRCS_SIGNING_KEY env var,
    then attempts to find the default secret key from GPG.
    Returns the UID string (e.g., "Name <email>") or key_id if lookup fails.
    """
    return _default_signer()[1]


def gpg_sign_callback(message: str, signer_id: str | None = None) -> tuple[str, str]:
    """
    Signs the message using GPG. The GPG key can be specified via the signer_id argument
    or SRCS_SIGNING_KEY env var, then falls back to default system key.
    Invokes pinentry (tty-based) for passphrase if needed.

    Returns:
        (signer_id, signature_value)
    """
    gpg_cmd = _get_gpg_command()

    key, actual_signer_id = (signer_id, signer_id) if signer_id else _default_signer()

    sign_mode = os.environ.get("SRCS_SIGN_MODE", "detach-sign")

    cmd = [gpg_cmd, "--armor"]
    if key:
        # Not --default-key, which signs with another key when this one cannot.
        cmd.append(f"--local-user={key}")

    if sign_mode == "clearsign":
        cmd.append("--clearsign")
    else:  # Default to detach-sign
        cmd.append("--detach-sign")

    # Environment for pinentry-tty.
    env = os.environ.copy()
    if hasattr(os, "ttyname") and sys.stdin.isatty():  # Windows has no ttyname
        env["GPG_TTY"] = os.ttyname(0)

    try:
        process = subprocess.run(
            cmd,
            input=message.encode("utf-8"),
            capture_output=True,  # Signature is on stdout
            check=True,
            env=env,
        )
        signature = process.stdout.decode("utf-8").strip()

        if sign_mode == "clearsign":
            logger.warning("SRCS_SIGN_MODE=clearsign used, but SimpleRCS expects detached signature.")
            raise ValueError("SRCS_SIGN_MODE=clearsign is not supported for detached signatures.")

        return actual_signer_id, signature
    except subprocess.CalledProcessError as e:
        reason = e.stderr.decode(errors="replace").strip()  # in the system encoding
        logger.error(f"GPG Signing Failed for {actual_signer_id}: {reason}")
        raise ValueError(f"GPG signing failed: {reason}") from e
    except FileNotFoundError as e:
        logger.error(f"GPG cmd not found at '{gpg_cmd}'.")
        raise ValueError(f"GPG cmd not found at '{gpg_cmd}'. Ensure GPG is installed or SRCS_GPGSIGN_PATH.") from e


# The validity of a name, as the second field of a "uid" line has it.
_TRUST = {"u": "ultimate", "f": "fully", "m": "marginal", "n": "never", "r": "revoked", "e": "expired"}


class GpgSigner(NamedTuple):
    """The key that made a signature, as gpg tells it."""

    fingerprint: str  # of the primary key
    name: str
    trust: str  # in this name, which the key's owner chose: one of _TRUST, or "undefined"


def _is_named(label: str, fingerprints: list[str], names: list[str]) -> bool:
    """Whether ``label``, which anybody can write into a file, names the key with these fingerprints and names."""
    key_id = label.replace(" ", "").removeprefix("0x").removesuffix("!").upper()
    if re.fullmatch(r"[0-9A-F]{8,}", key_id):
        return any(f.endswith(key_id) for f in fingerprints)  # and not in a name, which can quote another key's
    label = label.removeprefix("=").strip()
    if label in names:
        return True
    if "@" in label:
        # The whole address: gpg would find a@b.test in a@b.test.evil.test as well.
        address = f"<{label.strip('<>')}>".lower()
        return any(name.lower().endswith(address) or f"<{name.lower()}>" == address for name in names)
    return bool(label) and any(label.lower() in name.lower() for name in names)


def gpg_signer(signer_id: str, message: str, signature: str) -> GpgSigner | None:
    """
    Returns the key that signed ``message``, or None unless the signature is good and ``signer_id`` names that key.

    Show what this returns rather than ``signer_id``: two keys can carry the same name, and only the
    fingerprint and the trust tell them apart.
    """
    gpg_cmd = _get_gpg_command()

    with tempfile.NamedTemporaryFile(mode="w", delete=False, encoding="utf-8") as sig_file:
        sig_file.write(signature)
        sig_path = sig_file.name

    try:
        status = subprocess.run(
            [gpg_cmd, "--batch", "--status-fd=1", "--verify", sig_path, "-"],
            input=message.encode("utf-8"),
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8", errors="replace")
        # Not splitlines(): it also breaks at characters that a key's name can hold, so a name could add a line.
        lines = [line.split()[1:] for line in status.split("\n") if line.startswith("[GNUPG:] ")]
        # gpg exits with 0 for these two as well.
        if any(line[0] in ("REVKEYSIG", "EXPSIG") for line in lines):
            return None
        expired = any(line[0] == "EXPKEYSIG" for line in lines)  # a subkey, which the listing does not tell

        for line in lines:
            if line[0] != "VALIDSIG":
                continue
            fingerprint, primary = line[1], line[-1]
            listing = subprocess.run(
                [gpg_cmd, "--list-keys", "--with-colons", "--", primary],
                capture_output=True,
                check=True,
            ).stdout.decode("utf-8", errors="replace")
            rows = [row.split(":") for row in listing.split("\n") if row.startswith("uid:")]
            for row in rows or [["uid", "-"] + [""] * 7 + [primary]]:
                name = row[9].strip()
                # A listing writes ":" as \x3a. Files hold names as listed; a person may have typed them.
                typed = re.sub(r"\\x([0-9a-f]{2})", lambda m: chr(int(m[1], 16)), name)
                if _is_named(signer_id, [fingerprint, primary], [name, typed]):
                    return GpgSigner(primary, name, "expired" if expired else _TRUST.get(row[1], "undefined"))
    except subprocess.CalledProcessError:
        return None
    except OSError as e:
        logger.error(f"GPG command '{gpg_cmd}' cannot be run: {e}")
    finally:
        if os.path.exists(sig_path):
            os.remove(sig_path)
    return None


def gpg_verify_callback(signer_id: str, message: str, signature: str) -> bool:
    """
    Verifies the signature against the message using GPG.

    Args:
        signer_id: The ID of the signer (as provided during signing).
        message: The original message that was signed (timestamp|hash).
        signature: The detached GPG ASCII Armor signature block.

    Returns:
        True if the signature is valid and made by the signer, False otherwise.
    """
    return gpg_signer(signer_id, message, signature) is not None
