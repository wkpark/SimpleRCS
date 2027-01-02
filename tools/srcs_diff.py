#!/usr/bin/env python3
# ruff: noqa: T201, ANN201
import argparse
import difflib
import importlib
import io
import os
import re
import sys
import time
from pathlib import Path

from simple_rcs import color, funcname, gitpatch
from simple_rcs.myersdiff import MyersSequenceMatcher
from simple_rcs.pydifflib import StreamSequenceMatcher
from simple_rcs.simple_rcs import SimpleRCS


def resolve_rcs_path(target_path: Path, explicit_rcs_path: str = None, srcs_dir_name: str = ".srcs") -> Path:
    """Resolves the path to the .srcs file."""
    if explicit_rcs_path:
        return Path(explicit_rcs_path)

    rcs_filename = target_path.name + ".srcs"
    current_dir_rcs = Path(rcs_filename)

    if current_dir_rcs.exists():
        return current_dir_rcs

    srcs_dir = Path(srcs_dir_name)
    return srcs_dir / rcs_filename

def _context_width(value: str) -> int:
    """A width for -U. Negative widths make the ranges in @@ negative, which no
    patch tool accepts -- and the script would still exit 0."""
    width = int(value)
    if width < 0:
        raise argparse.ArgumentTypeError(f"context must not be negative: {value}")
    return width


def iter_matcher_unified_diff(matcher, lines_a: list[str], lines_b: list[str],
                              fromfile: str, tofile: str, context: int = 3,
                              annotator: "funcname.HunkAnnotator | None" = None):
    """
    Yields a unified diff using a given matcher with proper context.
    Works with any matcher providing get_opcodes().

    Lines are yielded rather than printed so that the same colouriser can wrap
    this and difflib's own generator; the terminators match difflib's, which
    means the last line of a file that ends without one is yielded without one.

    An annotator, if given, names the enclosing declaration on each hunk header.
    It is fed the hunk's start index directly rather than the printed line
    number, so the zero-length-range convention never enters into it.
    """
    fromdate = time.ctime(os.stat(fromfile).st_mtime) if os.path.exists(fromfile) else time.ctime()
    todate = time.ctime()

    yield f"--- {fromfile}\t{fromdate}\n"
    yield f"+++ {tofile}\t{todate}\n"

    opcodes = list(matcher.get_opcodes())

    # Check if there are any changes
    if all(tag == 'equal' for tag, _, _, _, _ in opcodes):
        return

    # Logic adapted from difflib.SequenceMatcher.get_grouped_opcodes
    grouped_opcodes = []
    group = []

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == 'equal' and i2 - i1 > 2 * context:
            # Large equal block: split it

            # End current group with context
            # Only apply if there is a current group (meaning preceding changes)
            if group:
                group.append((tag, i1, min(i2, i1 + context), j1, min(j2, j1 + context)))
                grouped_opcodes.append(group)
                group = []

            # Start next group with context
            i1 = max(i1, i2 - context)
            j1 = max(j1, j2 - context)

        group.append((tag, i1, i2, j1, j2))

    # Trim the trailing equal block of the last group if necessary
    if group:
        last_tag, li1, li2, lj1, lj2 = group[-1]
        if last_tag == 'equal':
            # Restrict to context lines
            new_li2 = min(li2, li1 + context)
            new_lj2 = min(lj2, lj1 + context)
            group[-1] = (last_tag, li1, new_li2, lj1, new_lj2)

    if group and not (len(group) == 1 and group[0][0] == 'equal'):
        grouped_opcodes.append(group)

    # Print hunks
    for group in grouped_opcodes:
        # Determine hunk range
        first, last = group[0], group[-1]
        i1, i2 = first[1], last[2]
        j1, j2 = first[3], last[4]

        # Adjust for printing (1-based, handle empty ranges)
        range_a = f"{i1+1},{i2-i1}" if i2-i1 != 1 else f"{i1+1}"
        range_b = f"{j1+1},{j2-j1}" if j2-j1 != 1 else f"{j1+1}"

        label = annotator.label(i1) if annotator else ""
        yield f"@@ -{range_a} +{range_b} @@ {label}".rstrip() + "\n"

        for tag, i1, i2, j1, j2 in group:
            if tag == 'equal':
                for line in lines_a[i1:i2]:
                    yield " " + line
            elif tag == 'delete':
                for line in lines_a[i1:i2]:
                    yield "-" + line
            elif tag == 'insert':
                for line in lines_b[j1:j2]:
                    yield "+" + line
            elif tag == 'replace':
                for line in lines_a[i1:i2]:
                    yield "-" + line
                for line in lines_b[j1:j2]:
                    yield "+" + line

def main() -> None:
    parser = argparse.ArgumentParser(description="Show diffs between revisions or working file.")
    parser.add_argument("content_file", help="Path to the file to diff")
    parser.add_argument("rcs_file", nargs='?', help="Optional explicit path to the .srcs file")

    parser.add_argument("-r", "--revision", help="Revision(s) to compare. Format: '1.1' (vs HEAD) or '1.1:1.2'")
    parser.add_argument("--srcs-dir", default=".srcs", help="Directory to store .srcs files (default: .srcs)")
    parser.add_argument("--binary", action="store_true",
        help="Emit a git-compatible binary patch (GIT binary patch / literal) that 'git apply' accepts. "
             "Text revisions still get the usual unified diff, as with 'git diff --binary'. "
             "Exits 0 once the patch is written, so redirecting it to a file does not read as failure; "
             "without this flag the exit status keeps diff(1) semantics (1 = the revisions differ).")
    parser.add_argument("-U", "--unified", type=_context_width, default=3, metavar="N",
        help="Lines of context around each change (default: 3). Smaller values split "
             "nearby changes into separate hunks, which is where -p earns its keep.")
    parser.add_argument("-p", "--show-function-line", action="store_true",
        help="Name the enclosing function on each hunk header, as 'git diff' does. "
             "The name is searched upwards from the hunk in the older revision, so a "
             "renamed function shows its old name.")
    parser.add_argument("--funcname-driver", default=None,
        choices=["auto", "default", *sorted(funcname.DRIVERS)],
        help="Which declaration patterns -p uses. 'auto' picks by file extension; "
             "'default' is the language-agnostic rule (a line starting an identifier "
             "in column 0). Implies -p (default: auto)")
    parser.add_argument("-F", "--funcname-regex",
        help="Match hunk headers against this regex instead of a driver. If it has a "
             "capturing group, only the group is shown. Implies -p.")
    parser.add_argument("--color", nargs="?", const="always", default="auto",
        choices=["auto", "always", "never"],
        help="Colour the diff the way 'git diff' does (default: auto, i.e. only "
             "when stdout is a terminal). NO_COLOR and TERM=dumb turn it off. "
             "--binary is never coloured: that output exists to be piped into "
             "'git apply'.")
    parser.add_argument("--no-color", dest="color", action="store_const", const="never",
        help="Same as --color=never.")
    parser.add_argument("--engine", default="difflib",
        choices=["difflib", "pydifflib", "myers", "ses", "dmp"],
        help="Diff engine to use (ses/dmp are the Cython Myers variants)")

    args = parser.parse_args()

    # Windows would write "\r\n", and git apply rejects a binary patch with those.
    # The system encoding there may have no way to write the text.
    sys.stdout.reconfigure(encoding="utf-8", errors="surrogateescape", newline="")

    # Naming a driver or a pattern is only ever meant as "label the hunks that
    # way", so it would be a trap to have it silently do nothing without -p.
    show_funcnames = (args.show_function_line or args.funcname_regex is not None
                      or args.funcname_driver is not None)

    target_path = Path(args.content_file)
    shown_path = target_path.as_posix()  # a patch separates with "/" on Windows too
    rcs_path = resolve_rcs_path(target_path, args.rcs_file, args.srcs_dir)

    if not rcs_path.exists():
        print(f"Error: RCS file '{rcs_path}' not found.")
        sys.exit(1)

    rcs = SimpleRCS(str(rcs_path))

    # ... (Revision logic same as before) ...
    ver_a_num = None
    ver_b_num = None

    if args.revision:
        if ':' in args.revision:
            ver_a_num, ver_b_num = args.revision.split(':', 1)
        else:
            ver_a_num = args.revision

    # 1. Fetch Content A (Base)
    try:
        if ver_a_num:
            content_a = rcs.checkout(ver_a_num)
            label_a = f"a/{shown_path} (v{ver_a_num})"
        else:
            content_a = rcs.checkout() # HEAD
            head_ver = rcs.head_info['ver'] if rcs.head_info else "NEW"
            label_a = f"a/{shown_path} (HEAD v{color.one_line(head_ver)})"
    except ValueError as e:
        print(f"Error fetching version A: {e}")
        sys.exit(1)

    # 2. Fetch Content B (Target)
    try:
        if ver_b_num:
            content_b = rcs.checkout(ver_b_num)
            label_b = f"b/{shown_path} (v{ver_b_num})"
        elif ver_a_num:
            if not target_path.exists():
                 print(f"Error: Working file '{target_path}' not found.")
                 sys.exit(1)
            content_b = target_path.read_bytes()
            label_b = f"b/{shown_path} (Working Copy)"
        else:
            if not target_path.exists():
                 print(f"Error: Working file '{target_path}' not found.")
                 sys.exit(1)
            content_b = target_path.read_bytes()
            label_b = f"b/{shown_path} (Working Copy)"
    except ValueError as e:
        print(f"Error fetching version B: {e}")
        sys.exit(1)

    # 3. Check for Binary
    if isinstance(content_a, bytes) or isinstance(content_b, bytes):
        def as_bytes(data):
            return data if isinstance(data, bytes) else data.encode("utf-8")

        def ensure_str(data):
            if isinstance(data, str):
                return data, False
            try:
                return data.decode('utf-8'), False
            except UnicodeDecodeError:
                return data, True

        content_a_str, is_bin_a = ensure_str(content_a)
        content_b_str, is_bin_b = ensure_str(content_b)

        if is_bin_a or is_bin_b:
            if args.binary:
                # Path as the caller wrote it, so `git apply` resolves it the
                # same way from the same directory; an absolute one cannot
                # appear in a patch, so fall back to the bare name.
                patch_path = shown_path if not target_path.is_absolute() else target_path.name
                # Line by line: a literal block restates the whole file, so
                # building the patch as one string would hold several copies of
                # it at once. stdout is buffered, so this is not more syscalls.
                for line in gitpatch.iter_binary_patch(
                    patch_path, as_bytes(content_a), as_bytes(content_b)
                ):
                    sys.stdout.write(line + "\n")
            else:
                print(f"Binary files {label_a} and {label_b} differ")
            # diff(1) semantics (1 = they differ) are wrong for --binary: the
            # patch goes to stdout to be redirected, and a non-zero status there
            # reads as "the patch was not produced" -- it aborts `set -e` scripts
            # and `srcs_diff ... > p.patch && git apply p.patch`. git itself
            # exits 0 unless asked for --exit-code.
            sys.exit(0 if (args.binary or content_a == content_b) else 1)
        else:
            content_a = content_a_str
            content_b = content_b_str

    # 4. Generate Diff
    print(f"Diffing using engine: {args.engine}", file=sys.stderr)
    start_time = time.perf_counter()

    lines_a = content_a.splitlines(keepends=True)
    lines_b = content_b.splitlines(keepends=True)

    annotator = None
    if show_funcnames:
        try:
            matcher = funcname.matcher_for(
                args.funcname_driver, target_path.name, args.funcname_regex
            )
        except (ValueError, re.error) as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(2)
        annotator = funcname.HunkAnnotator(lines_a, matcher)

    palette = color.DEFAULT_PALETTE if color.want_color(args.color, sys.stdout) else None

    def write(diff_lines) -> None:
        if palette is not None:
            diff_lines = color.colorize_unified_diff(diff_lines, palette)
        sys.stdout.writelines(diff_lines)

    if args.engine == "difflib":
        diff_lines = difflib.unified_diff(
            lines_a, lines_b, fromfile=label_a, tofile=label_b, n=args.unified,
        )
        if annotator is not None:
            diff_lines = funcname.annotate_unified_diff(diff_lines, annotator)
        write(diff_lines)

    elif args.engine == "pydifflib":
        # pydifflib uses streams
        stream_a = io.BytesIO(content_a.encode('utf-8'))
        stream_b = io.BytesIO(content_b.encode('utf-8'))
        matcher = StreamSequenceMatcher(stream_a, stream_b, chunk_size=None)
        write(iter_matcher_unified_diff(matcher, lines_a, lines_b, label_a, label_b,
                                        context=args.unified, annotator=annotator))

    elif args.engine == "myers":
        # Myers works on lists of lines
        matcher = MyersSequenceMatcher(None, lines_a, lines_b)
        write(iter_matcher_unified_diff(matcher, lines_a, lines_b, label_a, label_b,
                                        context=args.unified, annotator=annotator))

    elif args.engine in ("ses", "dmp"):
        module_name = f"simple_rcs._myersdiff_{args.engine}"
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            print(f"Error: Cython module '{module_name}' not available (build the extension first).", file=sys.stderr)
            sys.exit(1)
        matcher = module.MyersSequenceMatcher(None, lines_a, lines_b)
        write(iter_matcher_unified_diff(matcher, lines_a, lines_b, label_a, label_b,
                                        context=args.unified, annotator=annotator))
    end_time = time.perf_counter()
    print(f"\nTime taken: {end_time - start_time:.4f}s", file=sys.stderr)

if __name__ == "__main__":
    main()
