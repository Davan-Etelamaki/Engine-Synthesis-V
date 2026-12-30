#!/usr/bin/env bash
# Retired legacy Admin UI build script (ADR-0002).
# Regenerate src/server/admin/admin_assets.v directly via tools/admin-ui/gen_assets.sh.
set -euo pipefail
echo "ERROR: legacy TypeScript Admin UI build was retired per ADR-0002." >&2
echo "Edit modular sources under web/ and run ./tools/admin-ui/gen_assets.sh instead." >&2
exit 1
