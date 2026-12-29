---
id: ADR-0002
type: deletion
title: Delete stale superseded TypeScript admin UI source tools/admin-ui/admin.ts
status: Accepted
supersedes: none
superseded_by: none
owner: UI-Lead
approver: Arch-Owner
decision_date: 2026-12-28
effective_date: 2026-12-28
review_cadence: 90d
expires_on: 2027-03-28
validated_against_standard_version: 1.0.1
affected_rules:
  - MOD-FILE-01
  - UI-MOD-01
affected_gates:
  - scripts/check_no_monoliths.sh
  - scripts/gates/safety/security_and_tool_gates.sh
asr_links:
  - UI-MOD-01
debt_ids:
  - DEBT-FILE-003
decision_scores:
  modularity: 5
  parity: 5
  risk: 1
invalidation_triggers:
  - Any remaining caller, script, or test imports or reads tools/admin-ui/admin.ts
  - Modular ES source under web/admin/ loses feature parity with the pre-split web/admin.js bundle
---

# ADR-0002: Delete Stale `tools/admin-ui/admin.ts`

## Classification
`duplicate` — superseded legacy source file explicitly marked stale inside its own header (`tools/admin-ui/admin.ts:3`, "admin.ts is legacy") and guarded against accidental rebuilds in `tools/admin-ui/build.sh:7-11` (`--force-stale-admin-ts`).

## Artifact Provenance Before Deletion
- Path: `tools/admin-ui/admin.ts`
- Size: `4,135` lines (`137,491` bytes)
- SHA-256: `f013d5a2ed095463e9b46af084b026c62cbadc7a34bedc19ad8d01794788a699`
- Last commit touching file: `0c555c18f4af1b6fbc9a88b8a26b94b3e9561abfd51499e0c8a41e94be97b9b7`

## Replacement Parity Proof
- Live production Admin UI sources now live under modular `web/admin.html` (`<= 1,500L`), `web/admin/partials/*.html` (`<= 1,500L`), `web/admin/css/*.css` (`<= 1,500L`), and `web/admin/js/**/*.js` (`<= 1,500L`), containing the full Image Studio, Agentic Edit Chat, ControlNet compatibility reconciliation, SVG sanitizer, Cluster control plane, and Live Execution Treemap omitted from stale `admin.ts`.
- `tools/admin-ui/gen_assets.sh` deterministically generates `src/server/admin_assets.v` via V `$embed_file` directives with per-file SHA-256 integrity headers (zero `tsc`/`node` dependency).
- All `DEFAULT_HOSTS` entries remain empty/same-origin relative in `web/admin/js/core/api-sse.js`.

## Callers Audit
- `tools/admin-ui/build.sh`: retains its `--force-stale-admin-ts` guard (`scripts/gates/safety/security_and_tool_gates.sh` Check 5) until the Wave-2C Integrator retires `build.sh` and updates Check 5.
- `src/integration/admission_scheduler_policies_test.v:1292`: reads `tools/admin-ui/admin.ts` solely to run `validate_default_hosts_clean(ts_src)` (flagged in Wave-2C Integrator handoff manifest to switch to `web/admin/js/core/api-sse.js`).
- `scripts/check_no_monoliths.sh:202`: tracks `max_lines_map["tools/admin-ui/admin.ts"]=4135` (flagged in Wave-2C Integrator handoff manifest to drop from shrink-only baseline).
- Zero runtime/server/build callers depend on `tools/admin-ui/admin.ts`.

## Regeneration / Rollback Command
To restore `tools/admin-ui/admin.ts` from git history if ever needed for forensic comparison:

```bash
git checkout 0c555c18f4af1b6fbc9a88b8a26b94b3e9561abfd51499e0c8a41e94be97b9b7 -- tools/admin-ui/admin.ts
```
