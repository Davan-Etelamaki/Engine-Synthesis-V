module server

import cognition
import config
import json2
import kv
import net.http
import tokenizer

pub struct ApiServer {
pub mut:
	cfg_store &config.ConfigStore
	pt        &kv.PageTable
}

struct Handler {
mut:
	cfg_store &config.ConfigStore
	pt        &kv.PageTable
}

fn json_resp(status http.Status, body string) http.Response {
	return http.new_response(
		status: status
		header: http.new_header(key: .content_type, value: 'application/json')
		body: body
	)
}

fn (mut h Handler) handle(req http.Request) http.Response {
	path := req.url.all_before('?')
	match path {
		'/v1/models' {
			cfg := h.cfg_store.snapshot()
			return json_resp(.ok, '{"object":"list","data":[{"id":"${cfg.served_name}","object":"model"}]}')
		}
		'/admin/knobs' {
			if req.method == .post {
				m := (json2.decode[json2.Any](req.data) or {
					return json_resp(.bad_request, '{"error":"invalid_json"}')
				}).as_map()
				mut last_epoch := h.cfg_store.snapshot().epoch
				for k, v in m {
					last_epoch = h.cfg_store.set_knob(k, v.str()) or {
						return json_resp(.bad_request, '{"error":"${err}"}')
					}
				}
				return json_resp(.ok, '{"ok":true,"epoch":${last_epoch}}')
			}
			cfg := h.cfg_store.snapshot()
			return json_resp(.ok, '{"epoch":${cfg.epoch},"replay_max_tokens":${cfg.replay_max_tokens},"replay_relax_veto":${cfg.replay_relax_veto},"replay_skip_mtp":${cfg.replay_skip_mtp},"replay_batch_cap":${cfg.replay_batch_cap},"replay_ramp_cap":${cfg.replay_ramp_cap},"loop_passes":${cfg.loop_passes}}')
		}
		'/admin/loop_count' {
			if req.method == .post {
				m := (json2.decode[json2.Any](req.data) or {
					return json_resp(.bad_request, '{"error":"invalid_json"}')
				}).as_map()
				n := (m['loop_count'] or { m['loop_passes'] or { json2.Any(1) } }).str()
				ep := h.cfg_store.set_knob('loop_passes', n) or {
					return json_resp(.bad_request, '{"error":"${err}"}')
				}
				return json_resp(.ok, '{"ok":true,"loop_passes":${n},"epoch":${ep}}')
			}
			return json_resp(.ok, '{"loop_passes":${h.cfg_store.snapshot().loop_passes}}')
		}
		'/v1/snapshots' {
			if req.method == .post {
				snap_id := h.pt.create_snapshot([]int{}, 0, -1)
				return json_resp(.ok, '{"snapshot_id":${snap_id}}')
			}
			if req.method == .delete {
				m := (json2.decode[json2.Any](req.data) or {
					return json_resp(.bad_request, '{"error":"invalid_json"}')
				}).as_map()
				sid := (m['snapshot_id'] or { json2.Any(0) }).int()
				h.pt.release_snapshot(sid)
				return json_resp(.ok, '{"released":${sid}}')
			}
			return json_resp(.ok, '{"active_snapshots":${h.pt.snapshots.len}}')
		}
		'/v1/chat/completions' {
			if req.method != .post {
				return json_resp(.method_not_allowed, '{"error":"method_not_allowed"}')
			}
			cfg := h.cfg_store.snapshot()
			req_map := (json2.decode[json2.Any](req.data) or {
				return json_resp(.bad_request, '{"error":"invalid_json"}')
			}).as_map()
			stream := (req_map['stream'] or { json2.Any(false) }).bool()
			enable_think := (req_map['enable_thinking'] or { json2.Any(true) }).bool()
			msgs_any := (req_map['messages'] or { json2.Any([]json2.Any{}) }).as_array()
			mut msgs := []tokenizer.ChatMessage{cap: msgs_any.len}
			for item in msgs_any {
				mm := item.as_map()
				msgs << tokenizer.ChatMessage{
					role: (mm['role'] or { json2.Any('user') }).str()
					content: (mm['content'] or { json2.Any('') }).str()
				}
			}
			_ = tokenizer.render_chat_prompt(msgs, enable_think, '')
			_ = cognition.route_loop_passes(enable_think, cfg.loop_passes)
			if stream {
				sse := 'data: {"id":"es-1","object":"chat.completion.chunk","model":"${cfg.served_name}","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\ndata: [DONE]\n\n'
				return http.new_response(
					status: .ok
					header: http.new_header(key: .content_type, value: 'text/event-stream')
					body: sse
				)
			}
			return json_resp(.ok, '{"id":"es-1","object":"chat.completion","model":"${cfg.served_name}","choices":[{"index":0,"message":{"role":"assistant","content":""},"finish_reason":"stop"}]}')
		}
		'/health' {
			return json_resp(.ok, '{"status":"ok"}')
		}
		else {
			return json_resp(.not_found, '{"error":"not_found"}')
		}
	}
}

pub fn start_server(mut cfg_store config.ConfigStore, mut pt kv.PageTable) ! {
	cfg := cfg_store.snapshot()
	mut srv := http.Server{
		addr: '0.0.0.0:${cfg.port}'
		handler: &Handler{
			cfg_store: cfg_store
			pt: pt
		}
	}
	println('[engine-synthesis] HTTP server listening on 0.0.0.0:${cfg.port} (served=${cfg.served_name})')
	srv.listen_and_serve()
}
