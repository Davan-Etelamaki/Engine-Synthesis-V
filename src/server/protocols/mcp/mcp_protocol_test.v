// Scope: Pure unit tests for MCP JSON-RPC framing helpers (zero skip-layer imports).
// Targets: mcp_id_json, mcp_ok_resp.
// Invariants: null fallback when id missing, exact JSON-RPC 2.0 envelope structure.
module mcp

import json2

fn test_mcp_jsonrpc_envelope_helpers() {
	empty := map[string]json2.Any{}
	assert mcp_id_json(empty) == 'null'
	with_id := {
		'id': json2.Any(7)
	}
	assert mcp_id_json(with_id) == '7'
	resp := mcp_ok_resp('7', '{"ok":true}')
	assert resp.status_code == 200
	assert resp.body == '{"jsonrpc":"2.0","id":7,"result":{"ok":true}}'
}
