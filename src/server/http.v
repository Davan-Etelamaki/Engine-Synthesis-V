module server

import config
import net.http

pub struct ApiServer {
pub mut:
	cfg_store &config.ConfigStore
}

struct Handler {
mut:
	cfg_store &config.ConfigStore
}

fn (mut h Handler) handle(req http.Request) http.Response {
	match req.url {
		'/v1/models' {
			cfg := h.cfg_store.snapshot()
			body := '{"object":"list","data":[{"id":"${cfg.served_name}","object":"model"}]}'
			return http.new_response(
				status: .ok
				header: http.new_header(key: .content_type, value: 'application/json')
				body: body
			)
		}
		'/admin/knobs' {
			cfg := h.cfg_store.snapshot()
			body := '{"epoch":${cfg.epoch},"replay_max_tokens":${cfg.replay_max_tokens},"loop_passes":${cfg.loop_passes}}'
			return http.new_response(
				status: .ok
				header: http.new_header(key: .content_type, value: 'application/json')
				body: body
			)
		}
		'/health' {
			return http.new_response(status: .ok, body: '{"status":"ok"}')
		}
		else {
			return http.new_response(status: .not_found, body: '{"error":"not_found"}')
		}
	}
}

pub fn start_server(mut cfg_store config.ConfigStore) ! {
	cfg := cfg_store.snapshot()
	mut srv := http.Server{
		addr: '0.0.0.0:${cfg.port}'
		handler: &Handler{
			cfg_store: cfg_store
		}
	}
	println('[engine-synthesis] HTTP server listening on 0.0.0.0:${cfg.port} (served=${cfg.served_name})')
	srv.listen_and_serve()
}
