#!/usr/bin/env bash
# Writes a shields.io endpoint badge (https://shields.io/badges/endpoint-badge) to <name>.json on the "badges" branch.
# Usage: update_badge.sh <name> <message> <color>
# Needs GITHUB_TOKEN with contents: write. BADGES_REPO_URL can be overridden for local testing.
set -euo pipefail

name=$1
message=$2
color=$3
repo_url=${BADGES_REPO_URL:-"https://x-access-token:${GITHUB_TOKEN}@github.com/${GITHUB_REPOSITORY}.git"}

dir=$(mktemp -d)
if ! git clone --quiet --depth 1 --branch badges "$repo_url" "$dir" 2>/dev/null; then
    # first run: create the branch
    git init --quiet "$dir"
    git -C "$dir" checkout --quiet --orphan badges
    git -C "$dir" remote add origin "$repo_url"
fi
cd "$dir"

printf '{"schemaVersion": 1, "label": "%s", "message": "%s", "color": "%s"}\n' "$name" "$message" "$color" > "$name.json"
git add "$name.json"
if git diff --cached --quiet; then
    echo "Badge $name is already '$message'"
    exit 0
fi
git -c user.name="github-actions[bot]" -c user.email="github-actions[bot]@users.noreply.github.com" \
    commit --quiet -m "$name: $message"

# another workflow may update its badge at the same time
for attempt in 1 2 3 4 5; do
    if git push --quiet origin badges; then
        echo "Badge $name set to '$message'"
        exit 0
    fi
    sleep $((attempt * 2))
    git pull --quiet --rebase origin badges
done
echo "Failed to update badge $name" >&2
exit 1
