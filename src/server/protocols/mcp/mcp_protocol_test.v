// Scope: Pure unit tests for MCP JSON-RPC framing helpers (zero skip-layer imports).
// Targets: mcp_id_json_scrubbed, mcp_ok_resp.
// Invariants: null fallback when id missing/oversized/non-primitive, secrets scrubbed in string id, exact JSON-RPC 2.0 envelope structure.
module mcp

import contracts
import json2
import server.security

fn test_mcp_jsonrpc_envelope_helpers() {
	mut sc := security.new_secret_scrubber(8, 6)
	sc.remember_secret('supersecretkey')
	port := contracts.SecretScrubberPort(&sc)
	empty := map[string]json2.Any{}
	assert mcp_id_json_scrubbed(empty, &port) == 'null'
	with_id := {
		'id': json2.Any(7)
	}
	assert mcp_id_json_scrubbed(with_id, &port) == '7'
	resp := mcp_ok_resp('7', '{"ok":true}')
	assert resp.status_code == 200
	assert resp.body == '{"jsonrpc":"2.0","id":7,"result":{"ok":true}}'
	assert mcp_id_json_scrubbed({
		'id': json2.Any('x'.repeat(200))
	}, &port) == 'null'
	assert mcp_id_json_scrubbed({
		'id': json2.Any({ 'nested': json2.Any(1) })
	}, &port) == 'null'
	assert mcp_id_json_scrubbed({
		'id': json2.Any(true)
	}, &port) == 'null'
	scrubbed := mcp_id_json_scrubbed({
		'id': json2.Any('req-supersecretkey')
	}, &port)
	assert !scrubbed.contains('supersecretkey')
}
