#!/usr/bin/env bash
# Attribution guard: only the repository owner appears in the commit history (D-024).
#
#   scripts/check_attribution.sh <git rev-list arguments>   for example origin/main..HEAD
#   scripts/check_attribution.sh --pre-push                  how the pre-push hook calls it
#
# Fails if a commit in the range has an author or committer email other than
# git config user.email, or a message that contains one of the words below. Then reports,
# without failing, tracked files that contain the same words, so the owner can decide.
set -euo pipefail

# Matched without regard to case. "anthropic" also covers noreply@anthropic.com.
WORDS='co-authored-by|generated with|claude|anthropic'
# The guard, its installer and its test must name the words or files they handle, so the
# file report skips exactly these three (D-024).
ALLOWLIST=(scripts/check_attribution.sh scripts/install_hooks.sh tests/test_attribution_guard.py)

cd "$(git rev-parse --show-toplevel)"
expected="$(git config user.email || true)"
if [ -z "$expected" ]; then
  echo "attribution check: git config user.email is not set" >&2
  exit 1
fi
failed=0

# Prints a FAIL line for each problem in the commits that git rev-list "$@" selects.
check_commits() {
  local shas sha short role email matches
  shas="$(git rev-list "$@")"
  for sha in $shas; do
    short="$(git rev-parse --short "$sha")"
    for role in author:%ae committer:%ce; do
      email="$(git log -1 --format="${role#*:}" "$sha")"
      if [ "$email" != "$expected" ]; then
        echo "FAIL $short: ${role%%:*} email $email is not $expected"
        failed=1
      fi
    done
    matches="$(git log -1 --format=%B "$sha" | grep -i -E "$WORDS" || true)"
    if [ -n "$matches" ]; then
      echo "FAIL $short: message contains a forbidden word:"
      echo "$matches" | sed 's/^/    /'
      failed=1
    fi
  done
}

if [ "${1:-}" = "--pre-push" ]; then
  # git writes one line per pushed ref: <local ref> <local sha> <remote ref> <remote sha>.
  # A sha of all zeros means that side does not have the ref.
  while read -r _ local_sha _ remote_sha; do
    if [ -z "${local_sha//0/}" ]; then
      continue # deleting a remote branch adds no commits
    elif [ -z "${remote_sha//0/}" ]; then
      check_commits "$local_sha" --not --remotes # new remote branch: commits no remote has
    else
      check_commits "$remote_sha..$local_sha"
    fi
  done
else
  check_commits "$@"
fi

pathspec=(.)
for path in "${ALLOWLIST[@]}"; do
  pathspec+=(":(exclude)$path")
done
grep_status=0
report="$(git grep -I -i -l -E "$WORDS" -- "${pathspec[@]}")" || grep_status=$?
if [ "$grep_status" -gt 1 ]; then
  exit "$grep_status" # git grep exits 1 when nothing matches and above 1 on a real error
fi
if [ -n "$report" ]; then
  echo "Report only, not a failure. Tracked files that contain these words:"
  echo "$report" | sed 's/^/  /'
fi

if [ "$failed" -ne 0 ]; then
  echo "attribution check FAILED: fix the commits listed above before pushing" >&2
  exit 1
fi
echo "attribution check passed"
