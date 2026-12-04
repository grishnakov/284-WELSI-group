#!/usr/bin/env bash
# Build and test every pushed branch, and print one Markdown table per branch.
# The roadmap agent (tools/roadmap-agent.md) runs this script, and anyone can run it by hand.
#
#   tools/branch_status.sh                 every branch on origin
#   tools/branch_status.sh pal main        only these branches
#
# For each branch it runs `make compile` and `make units` in hardware/. It runs `make core` only when
# hardware/vectors/ holds activation_tile0.txt. Needs git, make, and Icarus Verilog 12 or newer.
# Each branch is exported into a scratch directory, so the current checkout is never touched.
set -u

git fetch --prune --quiet origin
if [ $# -gt 0 ]; then
  branches="$*"
else
  branches=$(git for-each-ref --format='%(refname:lstrip=3)' refs/remotes/origin | grep -v '^HEAD$')
fi

scratch=$(mktemp -d "${TMPDIR:-/tmp}/branch_status.XXXXXX")
trap 'rm -rf "$scratch"' EXIT

for b in $branches; do
  ref="origin/$b"
  sha=$(git rev-parse --short "$ref" 2>/dev/null) || { echo "## $b: no such branch on origin"; echo; continue; }
  subject=$(git log -1 --format='%an, %ad: %s' --date=short "$ref")
  ahead=$(git rev-list --count "origin/main..$ref")
  behind=$(git rev-list --count "$ref..origin/main")
  echo "## $b @ $sha"
  echo
  echo "Last commit: $subject. $ahead commits ahead of main, $behind behind."
  echo
  if [ "$b" != main ] && [ "$ahead" -eq 0 ]; then
    echo "Fully merged into main, so it is not tested again."
    echo
    continue
  fi
  dir="$scratch/$(echo "$b" | tr '/' '_')"
  mkdir -p "$dir"
  git archive "$ref" | tar -x -C "$dir"
  if [ ! -f "$dir/hardware/Makefile" ]; then
    echo "No hardware/Makefile on this branch."
    echo
    continue
  fi
  echo "| Check | Result |"
  echo "|---|---|"
  if (cd "$dir/hardware" && make compile > compile.log 2>&1); then
    echo "| make compile | PASS |"
    (cd "$dir/hardware" && make units 2>&1) | while read -r tb res; do
      case "$res" in
        TB_PASS|TB_FAIL|TB_TODO|NO_RESULT) echo "| $tb | $res |" ;;
      esac
    done
    if [ -f "$dir/hardware/vectors/activation_tile0.txt" ]; then
      if (cd "$dir/hardware" && timeout 900 make core 2>&1) | grep -q 'No error detected'; then
        echo "| make core | PASS (No error detected) |"
      else
        echo "| make core | FAIL |"
      fi
    else
      echo "| make core | not run: no vectors on this branch |"
    fi
  else
    echo "| make compile | FAIL: $(grep -m1 -i 'error' "$dir/hardware/compile.log" | cut -c1-120) |"
  fi
  echo
done
