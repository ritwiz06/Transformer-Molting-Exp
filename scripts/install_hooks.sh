#!/usr/bin/env bash
# Installs the attribution guard as this clone's pre-push hook and adds the local ignore
# rules to .git/info/exclude. Safe to run again: it never duplicates or deletes lines, and
# it never replaces a pre-push hook that it did not write. Run it once in every clone.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
hook="$(git rev-parse --git-path hooks)/pre-push"
exclude="$(git rev-parse --git-path info/exclude)"

# Local coding assistant files. They are ignored here, not in the committed .gitignore, so
# no committed file names a tool. Left unignored, they would mark every run git_dirty (D-024).
LOCAL_IGNORES=(CLAUDE.md .claude/)
# The hook calls the tracked guard, so later edits to the guard need no reinstall.
HOOK_LINES=(
  '#!/usr/bin/env bash'
  '# Installed by scripts/install_hooks.sh. Checks the commits being pushed.'
  'exec bash "$(git rev-parse --show-toplevel)/scripts/check_attribution.sh" --pre-push'
)
hook_text="$(printf '%s\n' "${HOOK_LINES[@]}")"

if [ -e "$hook" ] && [ "$(cat "$hook")" != "$hook_text" ]; then
  echo "install_hooks: $hook exists and was not written by this script; not replacing it" >&2
  exit 1
fi
mkdir -p "$(dirname "$hook")"
printf '%s\n' "$hook_text" >"$hook"
chmod +x "$hook"

mkdir -p "$(dirname "$exclude")"
touch "$exclude"
if [ -s "$exclude" ] && [ -n "$(tail -c 1 "$exclude")" ]; then
  echo >>"$exclude" # the file does not end in a newline; keep the next rule on its own line
fi
for rule in "${LOCAL_IGNORES[@]}"; do
  grep -q -x -F -- "$rule" "$exclude" || printf '%s\n' "$rule" >>"$exclude"
done
echo "installed $hook; local ignore rules are in $exclude"
