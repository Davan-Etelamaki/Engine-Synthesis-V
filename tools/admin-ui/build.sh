#!/usr/bin/env bash
# Compile admin.ts -> web/admin.js and regenerate src/server/admin_assets.v.
# Requires node + npx (typescript fetched via npx, pinned). Artifact web/admin.js is checked in.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../..
npx -y -p typescript@5.6.3 tsc admin.ts --target es2019 --module none --strict \
	--lib es2019,dom --outFile "$ROOT/web/admin.js"
./gen_assets.sh
sha256sum "$ROOT/web/admin.js" "$ROOT/web/admin.html"
