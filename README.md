# SimpleRCS

**SimpleRCS** is a custom-designed, stream-based version control system for
ultra-lightweight management of a single document. It borrows the reverse-delta
storage idea from classic RCS and rebuilds it around modern performance
considerations — stream-centric I/O, O(1) HEAD access, backward-scanning
history traversal — for cases where Git's object model is overkill, or where
direct file-system/database blob integration is preferred.

It operates on a file-like object (`BinaryIO`): an on-disk path, an in-memory
`BytesIO`, or an externally-owned handle all work the same way.

## Key Features

- **Reverse delta storage.** The latest version (HEAD) is always stored as
  full text at the end of the stream; every older version is a reverse delta
  (instructions to turn version *N+1* back into version *N*). HEAD reads are
  O(1); historical reads are O(k), where k is the distance from HEAD.
- **Append-dominant writes.** Committing overwrites only the previous HEAD
  block (full text → delta) and appends the new HEAD. No full-history
  rewrite, ever.
- **Backward-scanning, stream-centric I/O.** History is located by scanning
  from the end of the stream, without loading the whole file into memory —
  scalable to long histories.
- **Text and binary content, uniformly.** Text uses an RCS-style (`diff -n`)
  line delta; binary content uses a BSDIFF40-compatible patch format
  (interoperable with the native `bsdiff`/`bspatch` tools). `commit()` accepts
  `str`, `bytes`, or `BinaryIO` directly.
- **v2 hash chain & signatures.** Each block carries a hash of its logical
  content plus the previous block's hash, so damage or an edit to any one
  version shows. Anybody can recompute the hashes, though: only a GPG
  signature (`simple_rcs_gpg`, several signers possible) says who stands for
  a version. `tools/srcs_verify.py` lists who signed which; check the
  fingerprint. Newest versions that were cut off leave no trace in the file.
- **Intermediate snapshots.** `commit(..., snapshot=True)` stores the previous
  HEAD as full text instead of a delta, breaking the delta chain at that point
  for faster retrieval of that region of history.
- **`log()` metadata-only path.** History listing parses block metadata
  directly off the stream without decoding delta/binary payloads.

## Architecture

```
[V1 Delta] [V2 Delta] ... [Vn-1 Delta] [Vn Full Text]
                                         ^^^^^^^^^^^^^
                                         HEAD (always full text)
```

Committing a new version:

1. Read the current HEAD (full text).
2. Compute a reverse delta (New → Old HEAD).
3. Overwrite the on-disk HEAD block with that delta.
4. Append the new content as the new HEAD block (full text).

Checking out an old version walks backward from HEAD, applying each block's
reverse delta (or jumping directly to a snapshot's full text) until the
target version is reached.

## Comparison

Updated from the original design comparison (see [PR #2](https://github.com/wkpark/SimpleRCS/pull/2)) to reflect the current implementation:

| Feature | SimpleRCS | RCS (Original) | Git | DB (Simple Snapshot) |
| :--- | :--- | :--- | :--- | :--- |
| Storage unit | Single file (stream) | Single file (`*,v`) | Object DB (`.git`) + working tree | DB row |
| Delta direction | Reverse delta (HEAD = full text) | Reverse delta (HEAD = full text) | Snapshot (delta generated at pack time) | Full copy (no delta) |
| Storage pattern | Append-dominant (tail rewrite + append) | Header update + insert | Content-addressable storage | Insert new row |
| I/O pattern | Efficient tail write; single-pass backward scan (no re-read) for HEAD lookup | Random write (header/body) | Many small files / packfiles | DB transaction |
| Content types | Text (RCS diff) **and** binary (BSDIFF40-compatible), same file format | Text only (binary needs external encoding) | Any (blob-based) | Any (column type) |
| Integrity | v2: per-block hash chain + optional multi-signer GPG signatures | None | Content-addressable (SHA-1/256 of objects) | Depends on DB |
| Intermediate snapshots | Optional, per-commit (`snapshot=True`) | Not supported | N/A (every commit is already a full snapshot object) | N/A |
| HEAD lookup | **O(1)**, single-pass (read from end) | O(1) (read from start) | O(1) (ref → commit → tree) | O(1) (select by ID) |
| History lookup | **O(k)**, backward scan (k = distance from HEAD) | O(N) forward scan | O(log N) DAG traversal | O(1) (select with limit) |
| Diff engine | Greedy hash-matching (`StreamSequenceMatcher`, O(N)); Cython-accelerated Myers SES/DMP available for benchmarking | Standard `diff` | `xdiff` (Myers-based) | N/A |
| Complexity | Low (single class, no object graph) | Medium (custom grammar) | High (complex object model) | Low (SQL) |

**Note on the diff engine:** `commit()` picks its text-diff backend at import
time. The wheels on PyPI bring the Cython Myers matchers compiled, and an install
from source compiles them if a C toolchain is available. They are used when
present, giving a shortest edit script. Otherwise it falls back to `StreamSequenceMatcher`, a
greedy O(N) hash-matching algorithm that favors speed over minimal edit
distance. Either way the install succeeds and histories stay compatible: block
hashes cover logical content, not the stored delta bytes.

Set `SIMPLE_RCS_MATCHER` to force a specific backend — `dmp_cython`,
`ses_cython`, `stream`, `dmp_py`, `ses_py`. The names match the ids
`tools/bench_diff.py` prints, so you can benchmark and then pin the winner.
The `*_py` backends are first-cut reference implementations kept for
comparison; they hit an O(ND) worst case on dissimilar inputs and are never
chosen by fallback.

## Usage

```python
from simple_rcs.simple_rcs import SimpleRCS

# In-memory, or pass a file path to persist to disk
rcs = SimpleRCS("my_document.srcs")

v1 = rcs.commit("Hello\nWorld\n", author="alice", log="initial")
v2 = rcs.commit("Hello\nSimpleRCS\n", author="bob", log="tweak line 2")

rcs.checkout(v1)          # -> "Hello\nWorld\n"
rcs.checkout()            # HEAD, i.e. v2

rcs.log()                 # [{'ver': '1.1', 'author': 'bob', ...}, {'ver': '1.0', ...}]
rcs.diff(v1, v2)           # unified diff between two versions
rcs.blame()                 # per-line author/version attribution for HEAD
rcs.verify()               # walks the v2 hash chain, returns True/False

# Would committing this store a version identical to HEAD? Applies the same
# trailing-newline rule commit() does, so a file that lacks one still matches.
rcs.matches_head("Hello\nSimpleRCS")   # -> True

# Binary content works the same way
rcs.commit(open("image.png", "rb").read(), author="alice")
```

Command-line helpers live in `tools/`: `srcs_log.py` (history/signature
listing), `srcs_diff.py` (unified diff between versions or engines),
`srcs_sign_head.py` (GPG-sign the current HEAD), and `bench_diff.py`
(diff-engine benchmark harness).

`srcs_diff.py -p` names the enclosing declaration on each hunk header, the way
`git diff` does. The name is searched upwards from the hunk in the *older*
revision, so a renamed function shows its old name:

```
$ srcs_diff.py m.py -r 1.0:1.1 -U0 -p
@@ -5 +5 @@ def render(self):
@@ -10 +10 @@ def resize(self):
```

The patterns come from a driver chosen by file extension. `--funcname-driver`
overrides the choice (`default` is the language-agnostic rule: a line starting
an identifier in column 0), and `-F REGEX` replaces it outright.

Output is coloured when stdout is a terminal, using git's own scheme and its
own escape placement — red removals, green additions, cyan hunk headers, and a
red background on whitespace that should not be committed. `--color=always`
forces it through a pipe, `--no-color` turns it off, and `NO_COLOR` or
`TERM=dumb` is respected. `--binary` output is never coloured: it exists to be
piped into `git apply`.

`srcs_commit.py` refuses a file that is identical to HEAD, as `git commit`
does — "nothing to commit", exit 1 — because a repeat commit stores an empty
delta that every later checkout of an older version then walks back through.
`--allow-empty` commits it anyway, for the cases git keeps the flag for.
`SimpleRCS.commit()` itself stays permissive: re-signing, or correcting an
author or a log message, is a real reason to store the same bytes again.

## Testing

```
uv run pytest tests/unit_tests/ -q
```

61 tests covering text/binary round-trips, hash-chain verification, snapshot
handling, and `log()`'s metadata-only parsing path.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

---

# SimpleRCS (한글)

**SimpleRCS**는 단일 문서를 초경량으로 관리하기 위해 새로 설계한 스트림 기반
버전 관리 시스템이다. 전통적인 RCS의 역방향 델타 저장 방식을 차용하되, 스트림
중심 I/O, O(1) HEAD 접근, 백워드 스캔 기반 히스토리 순회 등 현대적인 성능
고려사항으로 다시 설계했다. Git의 객체 모델이 과할 때, 혹은 파일시스템/DB
블롭에 직접 통합하고 싶을 때 적합하다.

파일과 유사한 객체(`BinaryIO`) 위에서 동작한다 — 디스크 경로, 인메모리
`BytesIO`, 외부에서 넘겨받은 핸들 모두 동일하게 동작한다.

## 핵심 특징

- **역방향 델타 저장.** 최신 버전(HEAD)은 항상 스트림 끝에 전체 텍스트로
  저장되고, 이전 버전들은 역방향 델타(버전 N+1을 N으로 되돌리는 명령)로
  저장된다. HEAD 읽기는 O(1), 과거 버전 읽기는 O(k)(k = HEAD로부터의 거리).
- **Append 위주 쓰기.** 커밋 시 기존 HEAD 블록만 덮어쓰고(전체 텍스트→델타),
  새 HEAD는 끝에 추가(append)된다. 전체 히스토리를 다시 쓰는 일은 없다.
- **백워드 스캔, 스트림 중심 I/O.** 히스토리는 스트림 끝에서부터 스캔해서
  찾으며, 전체 파일을 메모리에 올리지 않는다 — 긴 히스토리에도 확장 가능.
- **텍스트/바이너리 콘텐츠를 동일한 인터페이스로.** 텍스트는 RCS 스타일
  (`diff -n`) 라인 델타, 바이너리는 BSDIFF40 호환 패치 포맷(네이티브
  `bsdiff`/`bspatch`와 상호운용 가능)을 사용한다. `commit()`은 `str`,
  `bytes`, `BinaryIO`를 그대로 받는다.
- **v2 해시 체인 & 서명.** 각 블록은 논리적 콘텐츠의 해시와 이전 블록의
  해시를 함께 가지므로, 어느 버전이든 깨지거나 일부만 고치면 드러난다. 다만
  해시는 누구나 다시 계산할 수 있어서, 누가 보증했는지는 GPG 서명
  (`simple_rcs_gpg`, 여러 명 가능)만 알려 준다. `tools/srcs_verify.py`가
  버전마다 서명한 사람을 보여 주니 지문을 확인할 것. 최신 버전을 잘라 낸
  것은 파일만으로 알 수 없다.
- **중간 스냅샷.** `commit(..., snapshot=True)`로 커밋하면 직전 HEAD를
  델타 대신 전체 텍스트로 저장해, 그 지점에서 델타 체인을 끊고 해당 구간의
  과거 버전 조회를 빠르게 만든다.
- **`log()` 메타데이터 전용 경로.** 히스토리 목록 조회 시 델타/바이너리
  본문을 디코딩하지 않고 스트림에서 메타데이터만 직접 파싱한다.

## 비교 분석

[PR #2](https://github.com/wkpark/SimpleRCS/pull/2)의 최초 비교표를 현재
구현 기준으로 갱신했다:

| 항목 | SimpleRCS | RCS (원본) | Git | DB (단순 스냅샷) |
| :--- | :--- | :--- | :--- | :--- |
| 저장 단위 | 단일 파일(스트림) | 단일 파일(`*,v`) | 객체 DB(`.git`) + 작업 트리 | DB 레코드(Row) |
| 델타 방향 | 역방향 델타(Head=전체 텍스트) | 역방향 델타(Head=전체 텍스트) | 스냅샷(패킹 시 델타 생성) | 전체 복사(델타 없음) |
| 저장 구조 | Append 위주(꼬리 덮어쓰기 + append) | 헤더 갱신 + 삽입 | 콘텐츠 주소 기반 저장소 | 새 행 삽입 |
| I/O 패턴 | 효율적인 꼬리 쓰기, HEAD 조회는 재읽기 없는 단일 패스 백워드 스캔 | 랜덤 쓰기(헤더/본문) | 많은 작은 파일 / packfile | DB 트랜잭션 |
| 콘텐츠 종류 | 텍스트(RCS diff)와 바이너리(BSDIFF40 호환)를 같은 파일 포맷으로 지원 | 텍스트 전용(바이너리는 별도 인코딩 필요) | 모든 타입(blob 기반) | 모든 타입(컬럼 타입) |
| 무결성 | v2: 블록별 해시 체인 + 선택적 다중 서명자 GPG 서명 | 없음 | 콘텐츠 주소 기반(객체 SHA-1/256) | DB에 따라 다름 |
| 중간 스냅샷 | 커밋별 선택 가능(`snapshot=True`) | 미지원 | 해당 없음(모든 커밋이 이미 완전한 스냅샷 객체) | 해당 없음 |
| HEAD 조회 | **O(1)**, 단일 패스(끝에서부터 읽기) | O(1)(처음부터 읽기) | O(1)(ref → commit → tree) | O(1)(ID로 select) |
| 히스토리 조회 | **O(k)**, 백워드 스캔(k = HEAD로부터의 거리) | O(N) 순방향 스캔 | O(log N) DAG 순회 | O(1)(limit으로 select) |
| Diff 엔진 | 그리디 해시 매칭(`StreamSequenceMatcher`, O(N)); Cython 가속 Myers SES/DMP는 벤치마크용으로 별도 제공 | 표준 `diff` | `xdiff`(Myers 기반) | 해당 없음 |
| 복잡도 | 낮음(단일 클래스, 객체 그래프 없음) | 중간(전용 문법) | 높음(복잡한 객체 모델) | 낮음(SQL) |

**Diff 엔진 관련 참고:** `commit()`은 import 시점에 텍스트 diff
백엔드를 결정한다. PyPI의 wheel에는 컴파일된 Cython Myers
매처가 들어 있고, 소스에서 설치할 때는 C 툴체인이 있으면 자동으로
빌드된다. 매처가 있으면 그걸 사용해 최단 편집 스크립트를 얻고, 없으면 `StreamSequenceMatcher`(최소 편집 거리보다 속도를
우선하는 그리디 O(N) 해시 매칭)로 폴백한다. 어느 쪽이든 설치는 성공하고
기존 이력도 그대로 읽힌다 — 블록 해시는 저장된 델타 바이트가 아니라
논리적 내용을 덮기 때문이다.

`SIMPLE_RCS_MATCHER`로 백엔드를 직접 지정할 수 있다 — `dmp_cython`,
`ses_cython`, `stream`, `dmp_py`, `ses_py`. 이름은 `tools/bench_diff.py`가
출력하는 id와 같아서, 벤치를 돌린 뒤 승자를 그대로 고정하면 된다.
`*_py` 백엔드는 초기 구현 레퍼런스로 비교용으로만 남겨둔 것이고,
비유사 입력에서 O(ND) 최악을 밟아 폴백 대상이 되지는 않는다.

## 사용법

```python
from simple_rcs.simple_rcs import SimpleRCS

# 인메모리로 쓰거나, 경로를 넘기면 디스크에 저장됨
rcs = SimpleRCS("my_document.srcs")

v1 = rcs.commit("Hello\nWorld\n", author="alice", log="initial")
v2 = rcs.commit("Hello\nSimpleRCS\n", author="bob", log="tweak line 2")

rcs.checkout(v1)          # -> "Hello\nWorld\n"
rcs.checkout()            # HEAD, 즉 v2

rcs.log()                 # [{'ver': '1.1', 'author': 'bob', ...}, {'ver': '1.0', ...}]
rcs.diff(v1, v2)           # 두 버전 간 unified diff
rcs.blame()                 # HEAD의 라인별 저자/버전 귀속
rcs.verify()               # v2 해시 체인 검증, True/False 반환

# 지금 커밋하면 HEAD와 같은 버전이 되는가? commit()과 같은 개행 규칙을 적용하므로
# 끝에 개행이 없는 파일도 정확히 판정된다.
rcs.matches_head("Hello\nSimpleRCS")   # -> True

# 바이너리 콘텐츠도 동일하게 동작
rcs.commit(open("image.png", "rb").read(), author="alice")
```

명령줄 도구는 `tools/`에 있다: `srcs_log.py`(히스토리/서명 목록),
`srcs_diff.py`(버전/엔진 간 unified diff), `srcs_sign_head.py`(현재
HEAD를 GPG로 서명), `bench_diff.py`(diff 엔진 벤치마크).

`srcs_diff.py -p`는 `git diff`처럼 hunk 헤더에 그 변경을 감싸는 선언 이름을
붙인다. 이름은 **구 버전**에서 hunk 위쪽으로 거슬러 찾으므로, 함수 이름을
바꾼 경우 옛 이름이 표시된다:

```
$ srcs_diff.py m.py -r 1.0:1.1 -U0 -p
@@ -5 +5 @@ def render(self):
@@ -10 +10 @@ def resize(self):
```

패턴은 확장자로 고른 드라이버에서 온다. `--funcname-driver`로 직접 지정할 수
있고(`default`는 언어 무관 규칙 — 0열에서 식별자로 시작하는 줄), `-F REGEX`는
드라이버 대신 그 정규식을 쓴다.

stdout이 터미널이면 git과 같은 배색과 같은 escape 배치로 색을 입힌다 — 삭제는
빨강, 추가는 초록, hunk 헤더는 cyan, 커밋하면 안 되는 공백은 빨간 배경.
파이프로 넘길 때도 색을 원하면 `--color=always`, 끄려면 `--no-color`이고,
`NO_COLOR`나 `TERM=dumb`도 따른다. `--binary` 출력은 `git apply`로 넘기라고
있는 것이므로 절대 색을 입히지 않는다.

`srcs_commit.py`는 HEAD와 내용이 같은 파일의 커밋을 `git commit`처럼 거부한다
— "nothing to commit", exit 1. 같은 내용을 다시 커밋하면 빈 델타가 하나 쌓이고,
이후 옛 버전을 checkout할 때마다 그 링크를 되짚어야 하기 때문이다. 그래도
남기고 싶으면 `--allow-empty`. 라이브러리 `commit()` 자체는 막지 않는다 —
재서명이나 author/log 정정처럼 같은 바이트를 다시 저장할 이유가 실제로 있다.

## 테스트

```
uv run pytest tests/unit_tests/ -q
```

텍스트/바이너리 라운드트립, 해시 체인 검증, 스냅샷 처리, `log()`의 메타데이터
전용 파싱 경로까지 총 61개 테스트로 커버한다.

## 라이선스

Apache License 2.0 — [LICENSE](LICENSE) 참고.
