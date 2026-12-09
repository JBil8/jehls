#!/usr/bin/env bash
# Release helper: run the checks, tag a reviewed 'main', publish to both remotes.
#
# HUMAN-RUN ONLY. The last step pushes to the public GitHub remote; this script
# must never be executed by an automated agent or by CI. Audit the diff and the
# history first (`git log --oneline main`, `git status`), then run it yourself
# from a clean 'main':
#
#     ./ci/release.sh v0.2.0
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VERSION="${1:-}"
if [[ ! "$VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "usage: ./ci/release.sh vX.Y.Z" >&2
    exit 2
fi

branch="$(git branch --show-current)"
if [[ "$branch" != "main" ]]; then
    echo "error: releases must be pushed from 'main' (currently on '$branch')." >&2
    exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
    echo "error: working tree is not clean; commit or stash first." >&2
    exit 1
fi

if git rev-parse -q --verify "refs/tags/$VERSION" > /dev/null; then
    echo "error: tag '$VERSION' already exists." >&2
    exit 1
fi

expected_origin="git@gitlab.epfl.ch:bilotto/jehls.git"
expected_github="git@github.com:JBil8/jehls.git"
origin_url="$(git remote get-url origin)"
github_url="$(git remote get-url github)"
if [[ "$origin_url" != "$expected_origin" || "$github_url" != "$expected_github" ]]; then
    echo "error: unexpected remotes." >&2
    echo "       origin: $origin_url (expected $expected_origin)" >&2
    echo "       github: $github_url (expected $expected_github)" >&2
    exit 1
fi

echo "Releasing $VERSION from $(git rev-parse --short HEAD):"
git --no-pager log --oneline -5
echo

./ci/checks.sh --docs

echo
echo "Ready to tag '$VERSION' and push 'main' + the tag to:"
echo "  origin (private) $origin_url"
echo "  github (public)  $github_url"
read -rp "Type 'release' to continue: " confirm
if [[ "$confirm" != "release" ]]; then
    echo "aborted." >&2
    exit 1
fi

git tag -a "$VERSION" -m "Release $VERSION"
git push origin main "$VERSION"
git push github main "$VERSION"

echo
echo "Pushed. Verify both workflows finished green:"
echo "  https://github.com/JBil8/jehls/actions"
echo "  https://JBil8.github.io/jehls/"
