// Bounded TCP connection worker pool and fast-lane dispatch helpers for the HTTP server listener.
// Supports lazy scaling from the initial worker set up to ESV_MAX_TCP_WORKERS (16..2048) via
// lock-free atomic slot reservation without spawning inside a loop.
module main

import net
import os
import server.http as srv_http
import server.infra as srv_infra
import sync
import sync.stdatomic
import sys
import sys.telemetry
import time

const default_tcp_worker_pool_size = 512
const tcp_fast_lane_pool_size = 16

@[heap]
struct TcpConnJob {
mut:
	conn      net.TcpConn
	rctx      telemetry.RequestContext
	ext_chain &telemetry.RequestExtensionChain = unsafe { nil }
	start_ns  u64
}

fn resolve_tcp_worker_pool_size() int {
	raw := os.getenv('ESV_MAX_TCP_WORKERS').trim_space()
	if raw.len == 0 {
		return default_tcp_worker_pool_size
	}
	n := parse_env_int_min('ESV_MAX_TCP_WORKERS', raw, 16)
	if n > 2048 {
		eprintln('[engine-synthesis] ESV_MAX_TCP_WORKERS must be in 16..2048, got ${n}')
		exit(2)
	}
	return n
}

fn is_fast_lane_peek_request(fd int) bool {
	if fd < 0 {
		return false
	}
	mut buf := [128]u8{}
	n := sys.recv(fd, voidptr(&buf[0]), u64(buf.len), sys.msg_peek | sys.msg_dontwait)
	if n <= 0 {
		return false
	}
	head := unsafe { tos(&buf[0], int(n)) }
	sp1 := head.index(' ') or { return false }
	if head[..sp1] !in ['GET', 'HEAD'] {
		return false
	}
	rest := head[sp1 + 1..]
	mut sp2 := 0
	for i := 0; i < rest.len && rest[i] !in [` `, `\r`, `\n`, `?`]; i++ {
		sp2 = i + 1
	}
	path := rest[..if sp2 < rest.len { sp2 } else { rest.len }]
	return path in ['/health', '/ready', '/livez', '/metrics', '/admin'] || path.starts_with('/admin/')
}

fn serve_tcp_conn_bounded_wg(mut h srv_http.Handler, mut conn net.TcpConn, sem chan bool, ext_chain &telemetry.RequestExtensionChain, rctx telemetry.RequestContext, start_ns u64, mut wg sync.WaitGroup) {
	mut status := 0
	defer {
		if ext_chain != unsafe { nil } {
			ext_chain.run_complete(rctx, status, f64(time.sys_mono_now() - start_ns) / 1_000_000.0)
		}
		select {
			_ := <-sem {}
			else {}
		}
		wg.done()
	}
	h.ensure_callbacks_bound()
	status = srv_infra.serve_tcp_conn_status(mut h.infra_st, mut conn)
}

fn maybe_grow_tcp_workers(mut h srv_http.Handler, jobs chan &TcpConnJob, sem chan bool, mut wg sync.WaitGroup, spawned &u64, max_workers int) {
	for {
		cur := stdatomic.load_u64(spawned)
		if cur >= u64(max_workers) {
			return
		}
		if stdatomic.compare_and_swap_u64(spawned, cur, cur + 1) {
			break
		}
	}
	spawn run_tcp_conn_worker(mut h, jobs, sem, mut wg)
}

fn run_tcp_conn_worker(mut h srv_http.Handler, jobs chan &TcpConnJob, sem chan bool, mut wg sync.WaitGroup) {
	for {
		mut job := <-jobs or { break }
		serve_tcp_conn_bounded_wg(mut h, mut job.conn, sem, job.ext_chain, job.rctx, job.start_ns, mut wg)
	}
}
