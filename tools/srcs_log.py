#!/usr/bin/env python3
# ruff: noqa: T201, ANN201
import argparse
import os
import sys
from datetime import datetime

from simple_rcs.color import one_line
from simple_rcs.simple_rcs import SimpleRCS
from simple_rcs.simple_rcs_gpg import get_gpg_uid, gpg_signer


def print_log_entry(entry: dict, intact: bool, show_signature: bool = False) -> None:
    ver = one_line(entry.get('ver', 'unknown'))
    print(f"commit {ver}")

    if entry.get('hash'):
        full_hash = one_line(entry['hash'])
        short_hash = full_hash[:8] # Shorten to first 8 characters
        print(f"Hash: {short_hash} ({full_hash[:16]}...{full_hash[-16:]})")

    print(f"Author: {one_line(entry.get('author'))}")
    print(f"Date:   {one_line(entry.get('date'))}")

    signatures = entry.get('signatures')
    if signatures:
        print("Signatures:")
        for sig_entry in signatures:
            # sig format: signer_id|timestamp|sig_val
            parts = sig_entry.split('|')
            if len(parts) >= 3:
                signer_id = parts[0]
                ts_str = parts[1]

                # Format timestamp
                try:
                    dt_object = datetime.fromisoformat(ts_str)
                    formatted_ts = dt_object.astimezone().strftime('%a %d %b %Y %I:%M:%S %p %Z')
                except ValueError:
                    formatted_ts = one_line(ts_str)

                print(f"gpg: Signature made {formatted_ts}")

                if show_signature:
                    message = f"{ts_str}|{entry.get('hash')}"
                    signer = gpg_signer(signer_id, message, '|'.join(parts[2:])) if intact else None
                    if signer:
                        print(f"gpg:                using key {signer.fingerprint}")
                        print(f"gpg: Good signature [{signer.trust}] from \"{one_line(signer.name)}\"")
                    else:
                        print(f"gpg: BAD signature from \"{one_line(signer_id)}\"")
                else:
                    # Neutral display
                    signer_uid, _ = get_gpg_uid(signer_id)
                    print(f"  gpg: Signer: \"{one_line(signer_uid)}\" (ID: {one_line(signer_id)})")
            else:
                print(f"  gpg: (Malformed signature entry: {one_line(sig_entry)})")

    print("") # Empty line before message

    log_msg = entry.get('log') or ''
    # Indent log message
    for line in log_msg.splitlines():
        print(f"    {one_line(line)}")

    print("") # Separator

def main():
    # Not the system encoding, which on Windows may have no way to write the text.
    sys.stdout.reconfigure(encoding="utf-8", errors="surrogateescape")

    parser = argparse.ArgumentParser(description="Show commit logs of a SimpleRCS file.")
    parser.add_argument("file_path", help="Path to the .srcs file")
    parser.add_argument("-n", "--limit", type=int, help="Limit number of commits to show")
    parser.add_argument("-r", "--reverse", action="store_true", help="Show oldest commits first")
    parser.add_argument("--show-signature", action="store_true", help="Validate GPG signatures")

    args = parser.parse_args()

    if not os.path.exists(args.file_path):
        print(f"Error: File '{args.file_path}' not found.")
        sys.exit(1)

    rcs = SimpleRCS(args.file_path)

    logs = rcs.log(limit=args.limit, reverse=args.reverse)

    if not logs:
        print("No history found.")
        return

    # A signature covers the stored hash, so it says nothing about text that no longer has that hash.
    intact = args.show_signature and rcs.verify()
    if args.show_signature and not intact:
        print("WARNING: this file does not match its own hashes, so no signature in it is good.\n")

    for entry in logs:
        print_log_entry(entry, intact, show_signature=args.show_signature)

if __name__ == "__main__":
    main()
