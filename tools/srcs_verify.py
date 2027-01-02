#!/usr/bin/env python3
# ruff: noqa: T201, ANN201
import argparse
import os
import sys

from simple_rcs.color import one_line
from simple_rcs.simple_rcs import SimpleRCS
from simple_rcs.simple_rcs_gpg import gpg_signer


def main():
    # Not the system encoding, which on Windows may have no way to write the text.
    sys.stdout.reconfigure(encoding="utf-8", errors="surrogateescape")

    parser = argparse.ArgumentParser(description="Verify SimpleRCS file integrity and GPG signatures.")
    parser.add_argument("file_path", help="Path to the .srcs file")

    args = parser.parse_args()

    if not os.path.exists(args.file_path):
        print(f"Error: File '{args.file_path}' not found.")
        sys.exit(1)

    rcs = SimpleRCS(args.file_path)

    print(f"Verifying '{args.file_path}'...")
    if rcs._version < 2:
        print("❌ NOT VERIFIED: not a SimpleRCS v2 file, so it has no hashes to check.")
        sys.exit(1)

    signers = []

    def check(signer_id: str, message: str, signature: str) -> bool:
        signer = gpg_signer(signer_id, message, signature)
        signers.append(signer)
        return signer is not None

    if not rcs.verify(verifier_callbacks=[check]):
        print("❌ VERIFICATION FAILED: Integrity compromised or signature invalid.")
        sys.exit(1)

    print("✅ VERIFICATION SUCCESS: every version matches its hash.")
    for entry in rcs.log():
        signed = [signers.pop(0) for _ in entry["signatures"]]
        # What gpg says comes first: a version and a name are free text, and could go on to claim the rest.
        print(f"  {'signed' if signed else 'not signed'}: {entry['ver']!r}")
        for signer in signed:
            print(f"    {signer.fingerprint} [{signer.trust}] {one_line(signer.name)}")

if __name__ == "__main__":
    main()
