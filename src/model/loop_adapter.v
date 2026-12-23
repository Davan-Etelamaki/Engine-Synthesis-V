module model

import crypto.sha256
import kv as kvmod
import math

// D4-14: 4-stream recurrent-depth loop adapter (WorkspaceEntry + CrossPassMixer +
// per-pass GDN/QSA state pools + loop_adapter_mlx sidecar).

pub const loop_adapter_streams = 4
pub const loop_adapter_mlx_magic = 'LAMLX001'

pub struct WorkspaceEntry {
pub:
	pass_idx   int
	stream_idx int
	hidden_dim int
pub mut:
	norm_scale f32 = 1.0
	is_active  bool
	data       []f32
}

pub struct CrossPassMixer {
pub mut:
	mix_weights    [4][4]f32
	gate_bias      [4]f32
	residual_alpha f32 = 1.0
}

pub struct LoopAdapterMlxSidecar {
pub:
	version         u32 = 1
	num_streams     u32 = 4
	num_passes      u32 = 2
	hidden_dim      u32
	checksum_sha256 string
}

pub struct LoopAdapterRuntime {
pub mut:
	enabled     bool
	num_passes  int = 1
	omega       f32
	mixer       CrossPassMixer
	sidecar     LoopAdapterMlxSidecar
	workspace   []WorkspaceEntry
	state_pool  kvmod.LoopPassStatePool
	cache_key   u64
	active_pass int
	passes_run  u64
}

pub fn new_identity_cross_pass_mixer() CrossPassMixer {
	mut m := CrossPassMixer{
		residual_alpha: 1.0
	}
	for i := 0; i < loop_adapter_streams; i++ {
		m.mix_weights[i][i] = 1.0
	}
	return m
}

// sinkhorn_normalize projects mix_weights onto the Birkhoff polytope (doubly-stochastic),
// guaranteeing spectral radius <= 1 so recurrent-depth passes cannot explode.
fn (mut m CrossPassMixer) sinkhorn_normalize(iters int) ! {
	steps := if iters > 0 { iters } else { 16 }
	for i := 0; i < loop_adapter_streams; i++ {
		for j := 0; j < loop_adapter_streams; j++ {
			v := m.mix_weights[i][j]
			if math.is_nan(v) || math.is_inf(v, 0) || v < 0.0 {
				return error('sinkhorn_normalize requires finite non-negative weights at (${i},${j}): ${v}')
			}
			if v == 0.0 {
				m.mix_weights[i][j] = f32(1e-7)
			}
		}
	}
	for _ in 0 .. steps {
		// Row normalize
		for i := 0; i < loop_adapter_streams; i++ {
			mut rsum := f64(0.0)
			for j := 0; j < loop_adapter_streams; j++ {
				rsum += f64(m.mix_weights[i][j])
			}
			if rsum <= 0.0 {
				return error('zero row sum in CrossPassMixer at row ${i}')
			}
			for j := 0; j < loop_adapter_streams; j++ {
				m.mix_weights[i][j] = f32(f64(m.mix_weights[i][j]) / rsum)
			}
		}
		// Column normalize
		for j := 0; j < loop_adapter_streams; j++ {
			mut csum := f64(0.0)
			for i := 0; i < loop_adapter_streams; i++ {
				csum += f64(m.mix_weights[i][j])
			}
			if csum <= 0.0 {
				return error('zero col sum in CrossPassMixer at col ${j}')
			}
			for i := 0; i < loop_adapter_streams; i++ {
				m.mix_weights[i][j] = f32(f64(m.mix_weights[i][j]) / csum)
			}
		}
	}
}

// validate_stability verifies row-sum and column-sum bounds <= 1 + tol (prevents recurrent blowup).
pub fn (m &CrossPassMixer) validate_stability(tol f32) ! {
	t := if tol > 0.0 { tol } else { f32(1e-3) }
	for i := 0; i < loop_adapter_streams; i++ {
		mut rsum := f32(0.0)
		mut csum := f32(0.0)
		for j := 0; j < loop_adapter_streams; j++ {
			w_ij := m.mix_weights[i][j]
			if math.is_nan(w_ij) || math.is_inf(w_ij, 0) || w_ij < 0.0 {
				return error('invalid CrossPassMixer weight at (${i},${j}): ${w_ij}')
			}
			rsum += w_ij
			csum += m.mix_weights[j][i]
		}
		if rsum > 1.0 + t || csum > 1.0 + t {
			return error('unstable CrossPassMixer: row_sum=${rsum} col_sum=${csum} exceeds 1+${t}')
		}
	}
}

// apply_mix computes out[i][d] = sum_j mix_weights[i][j] * streams[j][d] + gate_bias[i]
// across the 4 recurrent streams.
pub fn (m &CrossPassMixer) apply_mix(mut streams [4][]f32) ! {
	dim := streams[0].len
	if dim == 0 {
		return error('apply_mix requires non-empty stream tensors')
	}
	for s := 1; s < loop_adapter_streams; s++ {
		if streams[s].len != dim {
			return error('stream ${s} dim mismatch: ${streams[s].len} != ${dim}')
		}
	}
	mut next := [4][]f32{}
	for i := 0; i < loop_adapter_streams; i++ {
		mut out := []f32{len: dim}
		bias := m.gate_bias[i]
		for d := 0; d < dim; d++ {
			mut acc := f32(0.0)
			for j := 0; j < loop_adapter_streams; j++ {
				acc += m.mix_weights[i][j] * streams[j][d]
			}
			out[d] = m.residual_alpha * acc + bias
		}
		next[i] = out
	}
	for i := 0; i < loop_adapter_streams; i++ {
		streams[i] = next[i]
	}
}

fn put_u32_le(mut out []u8, v u32) {
	out << u8(v & 0xff)
	out << u8((v >> 8) & 0xff)
	out << u8((v >> 16) & 0xff)
	out << u8((v >> 24) & 0xff)
}

fn get_u32_le(buf []u8, off int) u32 {
	return u32(buf[off]) | (u32(buf[off + 1]) << 8) | (u32(buf[off + 2]) << 16) | (u32(buf[off + 3]) << 24)
}

// encode_loop_adapter_sidecar_header serializes a loop_adapter_mlx sidecar header with SHA-256 digest.
fn encode_loop_adapter_sidecar_header(s LoopAdapterMlxSidecar) []u8 {
	mut body := []u8{cap: 64}
	body << loop_adapter_mlx_magic.bytes()
	put_u32_le(mut body, s.version)
	put_u32_le(mut body, s.num_streams)
	put_u32_le(mut body, s.num_passes)
	put_u32_le(mut body, s.hidden_dim)
	digest := sha256.sum(body)
	body << digest
	return body
}

// parse_loop_adapter_sidecar_header validates magic, stream count (== 4), and SHA-256 integrity.
fn parse_loop_adapter_sidecar_header(raw []u8) !LoopAdapterMlxSidecar {
	if raw.len < 56 {
		return error('loop_adapter_mlx sidecar header too short: ${raw.len} < 56')
	}
	magic := raw[0..8].bytestr()
	if magic != loop_adapter_mlx_magic {
		return error('invalid loop_adapter_mlx magic: ${magic}')
	}
	version := get_u32_le(raw, 8)
	num_streams := get_u32_le(raw, 12)
	num_passes := get_u32_le(raw, 16)
	hidden_dim := get_u32_le(raw, 20)
	if num_streams != u32(loop_adapter_streams) {
		return error('loop_adapter_mlx requires 4 streams, got ${num_streams}')
	}
	if num_passes == 0 || hidden_dim == 0 {
		return error('loop_adapter_mlx invalid passes=${num_passes} hidden_dim=${hidden_dim}')
	}
	expected := sha256.sum(raw[0..24])
	for i := 0; i < 32; i++ {
		if raw[24 + i] != expected[i] {
			return error('loop_adapter_mlx header SHA-256 mismatch at byte ${i}')
		}
	}
	return LoopAdapterMlxSidecar{
		version:         version
		num_streams:     num_streams
		num_passes:      num_passes
		hidden_dim:      hidden_dim
		checksum_sha256: expected.hex()
	}
}

pub fn new_loop_adapter_runtime(max_slots int, num_passes int, hidden_dim int, omega f32) LoopAdapterRuntime {
	np := if num_passes > 0 { num_passes } else { 1 }
	ms := if max_slots > 0 { max_slots } else { 1 }
	pool := kvmod.new_loop_pass_state_pool(ms, np, u64(hidden_dim) * 4, 4) or {
		kvmod.LoopPassStatePool{}
	}
	mut ws := []WorkspaceEntry{cap: loop_adapter_streams}
	for s := 0; s < loop_adapter_streams; s++ {
		ws << WorkspaceEntry{
			pass_idx:   0
			stream_idx: s
			hidden_dim: hidden_dim
			is_active:  np > 1
		}
	}
	mut sc := LoopAdapterMlxSidecar{
		version:         1
		num_streams:     u32(loop_adapter_streams)
		num_passes:      u32(np)
		hidden_dim:      u32(if hidden_dim > 0 { hidden_dim } else { 2048 })
		checksum_sha256: 'default'
	}
	mut mixer := new_identity_cross_pass_mixer()
	mixer.sinkhorn_normalize(4) or { panic('loop_adapter identity mixer normalization failed: ${err}') }
	mixer.validate_stability(f32(1e-3)) or {
		panic('loop_adapter identity mixer stability validation failed: ${err}')
	}
	hdr := encode_loop_adapter_sidecar_header(sc)
	sc = parse_loop_adapter_sidecar_header(hdr) or {
		panic('loop_adapter sidecar header roundtrip failed: ${err}')
	}
	return LoopAdapterRuntime{
		enabled:    np > 1
		num_passes: np
		omega:      omega
		mixer:      mixer
		sidecar:    sc
		workspace:  ws
		state_pool: pool
		cache_key:  kvmod.loop_adapter_cache_key(np, omega, sc.checksum_sha256)
	}
}

pub fn (mut r LoopAdapterRuntime) prepare_pass(pass_idx int, total_passes int) {
	r.active_pass = pass_idx
	if total_passes != r.num_passes && total_passes > 0 {
		r.num_passes = total_passes
		r.enabled = total_passes > 1
		r.cache_key = kvmod.loop_adapter_cache_key(r.num_passes, r.omega, r.sidecar.checksum_sha256)
	}
	r.passes_run++
}

// LoopLayerStage partitions model layers into prelude (executed once before
// recurrence), core (executed across recurrent passes), and coda (executed once
// after the final recurrent pass).
pub enum LoopLayerStage {
	prelude
	core
	coda
}

// layer_stage classifies layer_idx within [0, total_layers) into prelude, core,
// or coda using single-layer prelude and coda boundaries when total_layers >= 3.
pub fn layer_stage(layer_idx int, total_layers int) LoopLayerStage {
	if total_layers < 3 {
		return .core
	}
	return layer_stage_with_bounds(layer_idx, total_layers, 1, 1)
}

// layer_stage_with_bounds classifies layer_idx with explicit prelude and coda
// layer counts.
pub fn layer_stage_with_bounds(layer_idx int, total_layers int, prelude_count int, coda_count int) LoopLayerStage {
	if total_layers <= 0 {
		return .core
	}
	pre := if prelude_count > 0 { prelude_count } else { 0 }
	coda := if coda_count > 0 { coda_count } else { 0 }
	if pre + coda >= total_layers {
		return .core
	}
	if layer_idx < pre {
		return .prelude
	}
	if layer_idx >= total_layers - coda {
		return .coda
	}
	return .core
}

// pass_kv_slot delegates per-pass KV/GDN slot isolation to the runtime state pool.
pub fn (r &LoopAdapterRuntime) pass_kv_slot(base_slot int, pass_idx int) int {
	return r.state_pool.pass_kv_slot(base_slot, pass_idx)
}

// record_pass_state tracks live per-(slot, pass) token progress and re-reads the slot
// to verify the stored state checksum round-trips.
pub fn (mut r LoopAdapterRuntime) record_pass_state(slot_id int, pass_idx int, tokens_delta int, state_checksum u64) !kvmod.LoopPassStateSlot {
	touched := r.state_pool.touch_pass(slot_id, pass_idx, tokens_delta, state_checksum)!
	check := r.state_pool.get_pass(slot_id, pass_idx)!
	if check.checksum != state_checksum || check.pass_idx != pass_idx || check.slot_id != slot_id {
		return error('loop pass state checksum mismatch for slot ${slot_id} pass ${pass_idx}')
	}
	if check.gdn_epoch != touched.gdn_epoch || check.qsa_tokens != touched.qsa_tokens
		|| check.dirty != touched.dirty {
		return error('loop pass state write/read mismatch for slot ${slot_id} pass ${pass_idx}')
	}
	return touched
}

// pass_qsa_page_base exposes the runtime QSA page offset for a (slot, pass) pair.
pub fn (r &LoopAdapterRuntime) pass_qsa_page_base(base_slot int, pass_idx int) int {
	return r.state_pool.pass_qsa_page_base(base_slot, pass_idx)
}

// reset_slot_pass_state rolls every recurrent pass of a recycled slot back to clean state.
pub fn (mut r LoopAdapterRuntime) reset_slot_pass_state(slot_id int) !int {
	return r.state_pool.rollback_slot(slot_id, 0)
}

// advance_delayed_hc_pass mirrors the delayed Hyper-Connection accumulation across the
// configured hybrid layers for one recurrent pass and commits the mixed streams.
pub fn (mut r LoopAdapterRuntime) advance_delayed_hc_pass(pass_idx int, layer_kinds []HybridLayerKind) ! {
	if r.workspace.len < loop_adapter_streams {
		return error('advance_delayed_hc_pass requires ${loop_adapter_streams} workspace streams, got ${r.workspace.len}')
	}
	mut streams := [4][]f32{}
	for s := 0; s < loop_adapter_streams; s++ {
		if r.workspace[s].data.len == 0 {
			return error('advance_delayed_hc_pass requires populated workspace stream ${s}')
		}
		streams[s] = r.workspace[s].data.clone()
	}
	mut hc := new_delayed_hc_state(streams[0])!
	for layer_idx, kind in layer_kinds {
		if kind == .gdn_linear {
			hc.accumulate_gdn_deferred(streams[layer_idx % loop_adapter_streams])!
		} else {
			fired := r.mixer.apply_at_layer_boundary(layer_idx, kind, pass_idx, mut streams, mut hc)!
			if fired {
				// apply_at_layer_boundary leaves hc.hidden as the pre-mix residual
				// (its documented contract). The recurrent pass loop must continue
				// accumulating deferred GDN residuals against the mixed stream 0, so
				// sync hc.hidden to stream 0 here; otherwise the final commit would
				// overwrite the mixer output with stale pre-mix hidden state.
				hc.hidden = streams[0].clone()
				for s := 0; s < loop_adapter_streams; s++ {
					r.workspace[s].data = streams[s].clone()
				}
			}
		}
	}
	// pass 0 is a bit-exact passthrough: no deferred HC or mixer runs. For
	// recurrent passes, flush any trailing GDN residual (after the last QSA
	// boundary) into stream 0 so it actually reaches the workspace streams.
	if pass_idx >= 1 {
		commit_delayed_hc_to_streams(mut streams, mut hc)!
	}
	for s := 0; s < loop_adapter_streams; s++ {
		r.workspace[s].data = streams[s].clone()
	}
}

// ============================================================================
// QSA-boundary-only CrossPassMixer with delayed-HC preservation across GDN
// ============================================================================

pub enum HybridLayerKind {
	gdn_linear
	qsa_full_attn
}

// DelayedHcState holds the residual hidden state plus deferred Hyper-Connection
// block outputs accumulated across GDN linear-attention layers until a QSA boundary.
pub struct DelayedHcState {
pub mut:
	hidden             []f32
	pending_delta      []f32
	gdn_steps_deferred int
	qsa_mixes_applied  int
}

// is_qsa_mixer_boundary returns true strictly at QSA/full-attention layer boundaries
// during recurrent extra passes (pass_idx >= 1). GDN layers and pass 0 always return false.
pub fn is_qsa_mixer_boundary(layer_idx int, kind HybridLayerKind, pass_idx int) bool {
	return layer_idx >= 0 && kind == .qsa_full_attn && pass_idx >= 1
}

pub fn new_delayed_hc_state(hidden []f32) !DelayedHcState {
	if hidden.len == 0 {
		return error('new_delayed_hc_state requires non-empty hidden vector')
	}
	return DelayedHcState{
		hidden:             hidden.clone()
		pending_delta:      []f32{len: hidden.len, init: f32(0.0)}
		gdn_steps_deferred: 0
		qsa_mixes_applied:  0
	}
}

// accumulate_gdn_deferred records a GDN sublayer residual contribution without
// prematurely materializing combine or invoking CrossPassMixer mid-block.
pub fn (mut s DelayedHcState) accumulate_gdn_deferred(block_output []f32) ! {
	if block_output.len != s.hidden.len {
		return error('block_output length ${block_output.len} != hidden length ${s.hidden.len}')
	}
	for d := 0; d < s.hidden.len; d++ {
		s.pending_delta[d] += block_output[d]
	}
	s.gdn_steps_deferred++
}

// commit_delayed_hc_to_streams materializes pending GDN residual into hc.hidden,
// zeroes pending_delta and commits the hidden residual into stream[0].
fn commit_delayed_hc_to_streams(mut streams [4][]f32, mut hc DelayedHcState) ! {
	if hc.hidden.len != hc.pending_delta.len {
		return error('DelayedHcState dimension mismatch: hidden=${hc.hidden.len} pending=${hc.pending_delta.len}')
	}
	if streams[0].len != hc.hidden.len {
		return error('stream[0] length ${streams[0].len} != delayed hc hidden length ${hc.hidden.len}')
	}
	for d := 0; d < hc.hidden.len; d++ {
		hc.hidden[d] += hc.pending_delta[d]
		hc.pending_delta[d] = f32(0.0)
	}
	hc.gdn_steps_deferred = 0
	streams[0] = hc.hidden.clone()
}

// apply_at_layer_boundary fires CrossPassMixer ONLY at QSA full-attention boundaries
// for pass_idx >= 1, materializing any deferred Hyper-Connection residual delta first
// and committing the hidden residual back into stream[0] before mixing.
// On GDN linear-attention layers (or pass 0), it is a bit-exact passthrough no-op.
pub fn (m &CrossPassMixer) apply_at_layer_boundary(layer_idx int, kind HybridLayerKind, pass_idx int, mut streams [4][]f32, mut hc DelayedHcState) !bool {
	if !is_qsa_mixer_boundary(layer_idx, kind, pass_idx) {
		return false
	}
	commit_delayed_hc_to_streams(mut streams, mut hc)!
	m.apply_mix(mut streams)!
	hc.qsa_mixes_applied++
	return true
}
