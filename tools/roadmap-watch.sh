#!/usr/bin/env bash
# Pull-request hook for the roadmap agent. A systemd user timer runs it every 2 minutes on the maintainer's machine.
#
# GitHub cannot reach this machine with a webhook, so the script polls the PR list with `gh`. When a PR is opened,
# reopened, gets new commits, is merged or is closed, it runs a headless Claude Code agent in a dedicated clone. The
# agent follows tools/roadmap-agent.md: it updates ROADMAP.md on main and drafts one comment for each PR in the event
# list. This script posts that comment, and on later runs edits the same comment instead of adding another.
#
#   tools/roadmap-watch.sh            normal run (what the timer calls)
#   tools/roadmap-watch.sh --init     record the current PRs as already seen, without running the agent
#   tools/roadmap-watch.sh --force    run the agent now even if no PR changed
#
# State, logs and the clone live in $ROADMAP_HOME (default ~/.local/share/welsi-roadmap).
set -u

REPO=${ROADMAP_REPO:-grishnakov/284-WELSI}
HOME_DIR=${ROADMAP_HOME:-$HOME/.local/share/welsi-roadmap}
MODEL=${ROADMAP_MODEL:-claude-sonnet-5-5}
CLONE=$HOME_DIR/repo
SNAP=$HOME_DIR/prs.snapshot
LOGS=$HOME_DIR/logs
COMMENTS=$HOME_DIR/comments
# Scratch space for the agent and branch_status.sh. The maintainer's global CLAUDE.md requires ~/Documents/dev/tmp/.
SCRATCH=${ROADMAP_SCRATCH:-$HOME/Documents/dev/tmp/welsi-roadmap-agent}
MARKER='<!-- welsi-roadmap-agent -->'
command -v claude > /dev/null || export PATH="$HOME/.local/bin:$PATH"   # systemd's PATH is minimal

mkdir -p "$LOGS" "$COMMENTS" "$SCRATCH"
exec 9>"$HOME_DIR/lock"
flock -n 9 || exit 0   # a previous run is still going

log() { echo "$(date '+%F %T') $*" >> "$LOGS/watch.log"; }

# One line per PR: number state head-sha head-branch base-branch
now=$(gh pr list -R "$REPO" --state all --limit 100 \
        --json number,state,headRefOid,headRefName,baseRefName \
        --jq '.[] | "\(.number) \(.state) \(.headRefOid[0:7]) \(.headRefName) \(.baseRefName)"' | sort -n) \
  || { log "gh pr list failed"; exit 1; }

if [ "${1:-}" = --init ]; then
  printf '%s\n' "$now" > "$SNAP"; log "init: recorded $(printf '%s\n' "$now" | grep -c .) PRs"; exit 0
fi

declare -A old
if [ -f "$SNAP" ]; then
  while read -r n s h b base; do [ -n "$n" ] && old[$n]="$s $h"; done < "$SNAP"
fi

events=""
targets=""   # branches to test: PR heads that are new or changed, and main after a merge
while read -r n s h b base; do
  [ -z "$n" ] && continue
  prev=${old[$n]:-}
  ps=${prev%% *}; ph=${prev##* }
  ev=""
  if [ -z "$prev" ]; then
    case $s in OPEN) ev=opened ;; MERGED) ev=merged ;; *) ;; esac
  elif [ "$s" != "$ps" ]; then
    case $s in OPEN) ev=reopened ;; MERGED) ev=merged ;; CLOSED) ev="closed without merging" ;; esac
  elif [ "$s" = OPEN ] && [ "$h" != "$ph" ]; then
    ev="updated (head $ph -> $h)"
  fi
  [ -n "$ev" ] && events+="- PR #$n $ev: branch \`$b\` @ $h into \`$base\`"$'\n'
  case $ev in
    opened|reopened|updated*) targets+=" $b" ;;
    merged) targets+=" main" ;;
  esac
  [ "${1:-}" = --force ] && [ "$s" = OPEN ] && targets+=" $b"
done <<< "$now"

if [ -z "$events" ] && [ "${1:-}" != --force ]; then exit 0; fi
[ -z "$events" ] && { events="- none (manual run): re-check every open PR and main"$'\n'; targets+=" main"; }

# Dedicated clone, so the maintainer's own checkouts are never touched.
if [ ! -d "$CLONE/.git" ]; then
  git clone --quiet "git@github.com:$REPO.git" "$CLONE" || { log "clone failed"; exit 1; }
  git -C "$CLONE" config user.name "WELSI roadmap agent"
  git -C "$CLONE" config user.email "roadmap-agent@users.noreply.github.com"
fi
git -C "$CLONE" fetch --prune --quiet origin
git -C "$CLONE" checkout --quiet main
git -C "$CLONE" reset --quiet --hard origin/main

rm -f "$COMMENTS"/pr-*.md
run_log="$LOGS/run-$(date +%Y%m%d-%H%M%S).log"
log "events: $(printf '%s' "$events" | tr '\n' ' ')"

# Run the tests here, as plain shell. The maintainer's Claude Code hooks ask for phone approval on tool calls,
# which nobody answers in a headless run, so the agent gets the results as a file instead of running them.
targets=$(printf '%s\n' $targets | awk 'NF && !seen[$0]++' | tr '\n' ' ')
results=$COMMENTS/test-results.md
(cd "$CLONE" && TMPDIR="$SCRATCH" tools/branch_status.sh $targets) > "$results" 2>&1
log "tested: $targets"

prompt="Read tools/roadmap-agent.md and follow it exactly. Pull-request events since the last run:

$events
Test results for $targets (from tools/branch_status.sh, already run): $results
Write PR comment drafts to $COMMENTS/pr-<number>.md.
Use $SCRATCH for every temporary file (TMPDIR already points there) and delete what you create before finishing."

(cd "$CLONE" && TMPDIR="$SCRATCH" claude -p "$prompt" \
    --model "$MODEL" \
    --no-session-persistence \
    --add-dir "$COMMENTS" "$SCRATCH" \
    --allowedTools "Read" "Edit" "Write" "Glob" "Grep" \
      "Bash(git:*)" "Bash(tools/branch_status.sh:*)" "Bash(make:*)" \
      "Bash(gh pr view:*)" "Bash(gh pr diff:*)" "Bash(gh pr list:*)" \
      "Bash(date:*)" "Bash(ls:*)" "Bash(wc:*)") > "$run_log" 2>&1
status=$?
if [ $status -ne 0 ]; then
  log "agent failed (exit $status), see $run_log; events will be retried"
  exit 1
fi

# Post each drafted comment, editing this agent's earlier comment on the PR when there is one.
for f in "$COMMENTS"/pr-*.md; do
  [ -e "$f" ] || continue
  n=$(basename "$f" .md); n=${n#pr-}
  body="$MARKER"$'\n'"$(cat "$f")"
  id=$(gh api "repos/$REPO/issues/$n/comments" --paginate \
         --jq ".[] | select(.body | startswith(\"$MARKER\")) | .id" | tail -1)
  if [ -n "$id" ]; then
    gh api -X PATCH "repos/$REPO/issues/comments/$id" -f body="$body" > /dev/null && log "PR #$n: comment updated"
  else
    gh api -X POST "repos/$REPO/issues/$n/comments" -f body="$body" > /dev/null && log "PR #$n: comment posted"
  fi
done

printf '%s\n' "$now" > "$SNAP"
ls -1t "$LOGS"/run-*.log 2>/dev/null | tail -n +51 | xargs -r rm -f   # keep the last 50 run logs
log "done: $(tail -n 3 "$run_log" | tr '\n' ' ' | cut -c1-200)"
