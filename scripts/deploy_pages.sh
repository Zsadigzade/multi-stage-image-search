#!/usr/bin/env bash
# Build the static demo and publish it to the GitHub Pages repository.
#
#   bash scripts/deploy_pages.sh
#
# Needs data/pages from scripts/export_pages.py and scripts/export_clip_saliency.py, and
# `gh` signed in to the account that owns the site repository. The site repository holds
# build output only; the source stays here.
set -euo pipefail

SITE_REPO="Zsadigzade/image-search-demo"
SITE_URL="https://zsadigzade.github.io/image-search-demo/"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data/pages"
BUILD="$ROOT/frontend/dist-pages"
cd "$ROOT"

# The README of the site names the commit it was built from, so the build must be that commit.
# git status, not git diff: diff cannot see an untracked file, and a new component that
# was never committed would be built into a site claiming a commit that lacks it.
if [ -n "$(git status --porcelain -- frontend scripts/export_pages.py)" ]; then
  echo "refusing: frontend/ or scripts/export_pages.py has uncommitted or untracked changes" >&2
  git status --short -- frontend scripts/export_pages.py >&2
  exit 1
fi
SHA="$(git rev-parse --short HEAD)"

expected="$(python -c "import json,sys; print(len(json.load(open(sys.argv[1]))['ids']))" "$DATA/index/manifest.json")"
thumbs="$(find "$DATA/thumbnails" -name '*.jpg' | wc -l)"
maps="$(find "$DATA/maps/clip" -name '*.f16' | wc -l)"
if [ "$thumbs" -ne "$expected" ] || [ "$maps" -ne "$expected" ]; then
  echo "refusing: $expected images indexed, $thumbs thumbnails, $maps saliency maps" >&2
  exit 1
fi
# 49 patches x 512 dimensions x 2 bytes. A count cannot see a file cut short by an
# interrupted export, and a short file decodes to a wrong map rather than an error.
short="$(find "$DATA/maps/clip" -name '*.f16' ! -size 50176c | wc -l)"
if [ "$short" -ne 0 ]; then
  echo "refusing: $short saliency maps are not 50176 bytes; delete them and rerun the export" >&2
  exit 1
fi

# Redirected to a file and checked, never piped: a pipeline reports the last command's
# exit code, and a failed build would publish the previous one.
log="$(mktemp)"
if ! (cd frontend && npx --no-install vite build --mode pages) >"$log" 2>&1; then
  cat "$log" >&2
  exit 1
fi
cp -r "$DATA/index" "$DATA/thumbnails" "$DATA/maps" "$DATA/.nojekyll" "$BUILD/"

work="$(mktemp -d)"
git clone --quiet --depth 1 "https://github.com/$SITE_REPO.git" "$work"
cd "$work"
git rm -r -q --cached --ignore-unmatch assets index thumbnails maps index.html .nojekyll
find . -mindepth 1 -maxdepth 1 ! -name .git ! -name README.md -exec rm -rf {} +
cp -r "$BUILD/." .
sed -i "s/^Built from source commit .*/Built from source commit $SHA./" README.md
git add README.md index.html .nojekyll assets index thumbnails maps
if git diff --cached --quiet; then
  echo "site already matches $SHA"
  exit 0
fi
git commit --quiet -m "Deploy static demo built from $SHA"
git push --quiet origin main
echo "pushed $(git rev-parse --short HEAD) built from $SHA"
echo "live in a minute or two at $SITE_URL"
