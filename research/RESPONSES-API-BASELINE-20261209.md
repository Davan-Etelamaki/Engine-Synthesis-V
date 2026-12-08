# Responses API (`/v1/responses`) — baseline for R-4

Date: 2026-12-09 (~23:20 Eastern). Author: @Researcher. Research input for R-4
(real thin `/v1/responses` over the same request core; @Lead Engineering
implements, @Lead Architect adjudicates the typed-response surface).
Ledger home: `research/REQUIREMENTS-LAUNCH-20261209.md` row R-4.

## Measured current surface (tree at `a293e7d`; http.v = 1161 lines)

Router (`src/server/http.v:1083–1139`) serves exactly:
`/health`(:1083) · `/v1/models`(:1094) · `/v1/chat/completions`(:1099) ·
`/v1/completions`(:1102) · `/v1/snapshots`(:1105) · `/admin/knobs`(:1108) ·
`/admin/loop_count`(:~1125) · `/metrics`(:1138).
`/v1/responses`, `previous_response_id`, typed response objects: **zero matches
tree-wide** (only unrelated "tool responses" prose in `tokenizer/bpe.v:874,934`).
So R-4 is greenfield at the transport layer; the request core it must reuse is
the chat handler at `http.v:773` onward.

## Minimum credible surface (thin, not a stub — per PM3 directive)

- `POST /v1/responses` mapping onto the same scheduler submit path as
  `/v1/chat/completions` (no parallel generation stack; SystemOne contract
  §1/§3 governs streaming — SSE events per contract §I6, truthful partials).
- Response object: `id`, `model`, `output[]` typed items (at minimum
  `message/content_output_text`), `usage`. `previous_response_id`: acceptable
  launch behavior is 404-invalid unless a bounded in-memory response store is
  trivially added; the choice is the architect's call — record it, don't let it
  default silently.
- Typed Responses = static request/response unions in V (the project's reason
  for existing: predictable failure over duck-typed JSON). Wire format stays
  JSON; validation happens at parse, reject early with coded errors mirroring
  `err_resp(code, msg, 'invalid_*')` style already in http.v.
- Streaming event names follow the OpenAI Responses scheme (`response.created`,
  `response.output_text.delta`, `response.completed`) so clients can switch
  endpoints without rewriting — deviations must be documented in the parity
  matrix (R-5), not discovered at the flip.

## Deliberately out of tonight

Tool-calls inside responses (`function_call` items) beyond what chat already
emits; background tasks; server-side conversation state beyond one-hop chaining;
`store:false` semantics. Log each as a dated deferral next to the doc row.
