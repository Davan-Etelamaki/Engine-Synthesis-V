#!/usr/bin/env bash
# Compile admin.ts -> web/admin.js and regenerate src/server/admin/admin_assets.v.
# Requires node + npx (typescript fetched via npx, pinned). Artifact web/admin.js is checked in.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../..
if [[ "${1:-}" != "--force-stale-admin-ts" ]]; then
	echo "ERROR: tools/admin-ui/admin.ts is stale and lacks Image Studio UI features now in web/admin.js." >&2
	echo "Refusing to overwrite web/admin.js. Update admin.ts first, or pass --force-stale-admin-ts explicitly." >&2
	exit 1
fi
npx -y -p typescript@5.6.3 tsc admin.ts --target es2019 --module none --strict \
	--lib es2019,dom --outFile "$ROOT/web/admin.js"
./gen_assets.sh
sha256sum "$ROOT/web/admin.js" "$ROOT/web/admin.html"
