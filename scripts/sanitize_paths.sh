#!/usr/bin/env bash
# Filter for logs that are saved in the repository: replaces the paths of this machine so that no
# user name or folder layout is published.
#   <absolute path of the repository>  ->  <repo>
#   $HOME                              ->  ~
#   /home/<user>, /mnt/<drive>/Users/<user> (also covers other users and the Windows side of WSL) -> ~
# Only paths change; every other byte goes through as it came. It reads stdin and writes stdout:
#   some_command 2>&1 | scripts/sanitize_paths.sh | tee results/x.log
set -euo pipefail

repository="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# A literal text as a sed pattern: escape the characters that mean something to sed.
escape_for_sed() {
  printf '%s' "$1" | sed 's|[][\.*^$/]|\\&|g'
}

# -u: do not wait for a full buffer, so a long run still shows its progress on the terminal.
exec sed -u \
  -e "s|$(escape_for_sed "${repository}")|<repo>|g" \
  -e "s|$(escape_for_sed "${HOME}")|~|g" \
  -e 's|/home/[A-Za-z0-9._-]*|~|g' \
  -e 's|/mnt/[a-z]/Users/[A-Za-z0-9._-]*|~|g'
