module policy

import crypto.hmac
import crypto.sha256
import math
import multimodal
import sync
import time

// ---------------------------------------------------------------------------
// D9-01 .. D9-06: Multi-GPU (TP/PP/EP/DP), Disaggregated Prefill/Decode
// (1P1D + RDMA + HMAC Cluster Control Plane), and Process-Isolated Multi-Model
// Residency, Hot Swap, Non-Draining Live VRAM Reserve & Conductor.
// ---------------------------------------------------------------------------

// =========================== D9-01: Tensor Parallelism =====================

pub enum TpCollectiveBackend {
	nccl_nonblocking
	cuda_p2p_zero_nccl
	host_staged
	vulkan_collective
}

pub struct LinkProbe {
pub:
	src_gpu   int
	dst_gpu   int
	bw_gbps   f64
	lat_us    f64
	p2p_ok    bool
	is_nvlink bool
}

pub struct TpTopologyPlan {
pub:
	world_size          int
	backend             TpCollectiveBackend
	ring_order          []int
	min_link_bw_gbps    f64
	allreduce_us        f64
	lm_head_vocab_shard int
	valid               bool
	reason              string
}

pub fn plan_tp_topology(gpu_ids []int, probes []LinkProbe, vocab_size int, hidden_bytes int, prefer_zero_nccl bool) TpTopologyPlan {
	n := gpu_ids.len
	if n <= 0 {
		return TpTopologyPlan{ valid: false, reason: 'empty_gpu_list' }
	}
	if n == 1 {
		return TpTopologyPlan{
			world_size:          1
			backend:             .cuda_p2p_zero_nccl
			ring_order:          gpu_ids.clone()
			min_link_bw_gbps:    0.0
			allreduce_us:        0.0
			lm_head_vocab_shard: vocab_size
			valid:               true
			reason:              'single_gpu'
		}
	}
	// Check duplicate GPU IDs.
	mut seen := map[int]bool{}
	for g in gpu_ids {
		if seen[g] {
			return TpTopologyPlan{ valid: false, reason: 'duplicate_gpu_id' }
		}
		seen[g] = true
	}

	// Build pairwise link map and determine minimum ring bandwidth + P2P availability.
	mut all_p2p := true
	mut any_nvlink := false
	mut min_bw := 1.0e9
	mut max_lat := 0.0
	for i := 0; i < n; i++ {
		src := gpu_ids[i]
		dst := gpu_ids[(i + 1) % n]
		mut found := false
		for p in probes {
			if (p.src_gpu == src && p.dst_gpu == dst) || (p.src_gpu == dst && p.dst_gpu == src) {
				found = true
				if !p.p2p_ok {
					all_p2p = false
				}
				if p.is_nvlink {
					any_nvlink = true
				}
				if p.bw_gbps > 0.0 && p.bw_gbps < min_bw {
					min_bw = p.bw_gbps
				}
				if p.lat_us > max_lat {
					max_lat = p.lat_us
				}
				break
			}
		}
		if !found {
			all_p2p = false
			if 16.0 < min_bw {
				min_bw = 16.0 // conservative PCIe host-staged fallback
			}
			if 25.0 > max_lat {
				max_lat = 25.0
			}
		}
	}
	if min_bw >= 1.0e8 {
		min_bw = 16.0
	}

	backend := if !all_p2p {
		TpCollectiveBackend.host_staged
	} else if prefer_zero_nccl && n <= 4 {
		TpCollectiveBackend.cuda_p2p_zero_nccl
	} else if any_nvlink {
		TpCollectiveBackend.nccl_nonblocking
	} else {
		TpCollectiveBackend.cuda_p2p_zero_nccl
	}

	// Ring all-reduce latency: 2*(N-1)/N * payload / min_bw + 2*(N-1) * lat_us
	payload_b := f64(if hidden_bytes > 0 { hidden_bytes } else { 16384 })
	ring_factor := 2.0 * f64(n - 1) / f64(n)
	bw_bps := min_bw * 1.0e9
	xfer_us := (ring_factor * payload_b / bw_bps) * 1.0e6
	allreduce_us := xfer_us + f64(2 * (n - 1)) * max_lat
	vocab_shard := if vocab_size > 0 { (vocab_size + n - 1) / n } else { 0 }

	return TpTopologyPlan{
		world_size:          n
		backend:             backend
		ring_order:          gpu_ids.clone()
		min_link_bw_gbps:    min_bw
		allreduce_us:        allreduce_us
		lm_head_vocab_shard: vocab_shard
		valid:               true
		reason:              'ok'
	}
}

// =========================== D9-02: Pipeline Parallelism ===================

pub struct PpStageShard {
pub:
	device_id  int
	layer_lo   int
	layer_hi   int // exclusive
	weight_pct f64
}

pub struct PpPlan {
pub:
	shards       []PpStageShard
	total_layers int
	valid        bool
	reason       string
}

pub struct TcpStageLink {
pub mut:
	lo_layer         int
	hi_layer         int
	stage_epoch      u64
	cache_seq_ver    u64
	peer_seq_ver     u64
	hmac_secret      string
	prev_hmac_secret string
	key_id           string = 'primary'
	prev_key_id      string = 'previous'
	public_url       string
	authenticated    bool
}

pub fn plan_pp_shards(devices []int, split_weights []f64, total_layers int) PpPlan {
	if devices.len == 0 || devices.len > 16 {
		return PpPlan{ valid: false, reason: 'device_count_out_of_range_1_16' }
	}
	if total_layers <= 0 || total_layers < devices.len {
		return PpPlan{ valid: false, reason: 'insufficient_layers_for_devices' }
	}
	mut weights := []f64{len: devices.len}
	mut wsum := 0.0
	for i := 0; i < devices.len; i++ {
		w := if i < split_weights.len && split_weights[i] > 0.0 {
			split_weights[i]
		} else {
			1.0
		}
		weights[i] = w
		wsum += w
	}
	if wsum <= 0.0 {
		return PpPlan{ valid: false, reason: 'invalid_split_weights' }
	}

	mut shards := []PpStageShard{cap: devices.len}
	mut cursor := 0
	for i := 0; i < devices.len; i++ {
		rem_devs := devices.len - i
		mut count := if i == devices.len - 1 {
			total_layers - cursor
		} else {
			int(math.round(f64(total_layers) * (weights[i] / wsum)))
		}
		if count < 1 {
			count = 1
		}
		max_here := (total_layers - cursor) - (rem_devs - 1)
		if count > max_here {
			count = max_here
		}
		shards << PpStageShard{
			device_id:  devices[i]
			layer_lo:   cursor
			layer_hi:   cursor + count
			weight_pct: (weights[i] / wsum) * 100.0
		}
		cursor += count
	}
	return PpPlan{
		shards:       shards
		total_layers: total_layers
		valid:        cursor == total_layers
		reason:       if cursor == total_layers { 'ok' } else { 'layer_coverage_mismatch' }
	}
}

pub fn (link &TcpStageLink) sign_stage_frame(seq_ver u64, payload_hash string) string {
	if link.hmac_secret.len == 0 {
		return ''
	}
	msg := '${link.lo_layer}:${link.hi_layer}:${link.stage_epoch}:${seq_ver}:${payload_hash}'
	mac := hmac.new(link.hmac_secret.bytes(), msg.bytes(), sha256.sum, sha256.block_size)
	return mac.hex()
}

pub fn (link &TcpStageLink) validate_public_url() ! {
	if link.public_url.trim_space().len == 0 {
		return
	}
	multimodal.validate_outbound_url(link.public_url)!
}

pub fn (mut link TcpStageLink) verify_and_sync_peer(seq_ver u64, payload_hash string, mac_hex string) bool {
	if (link.hmac_secret.len == 0 && link.prev_hmac_secret.len == 0) || mac_hex.len == 0 {
		return false
	}
	mut matched := false
	if link.hmac_secret.len > 0 {
		cur_mac := link.sign_stage_frame(seq_ver, payload_hash)
		if hmac.equal(cur_mac.bytes(), mac_hex.bytes()) {
			matched = true
		}
	}
	if !matched && link.prev_hmac_secret.len > 0 {
		msg := '${link.lo_layer}:${link.hi_layer}:${link.stage_epoch}:${seq_ver}:${payload_hash}'
		old_mac := hmac.new(link.prev_hmac_secret.bytes(), msg.bytes(), sha256.sum, sha256.block_size).hex()
		if hmac.equal(old_mac.bytes(), mac_hex.bytes()) {
			matched = true
			eprintln('[distributed_topology] info: verified stage frame via rotated prev_key_id=${link.prev_key_id}')
		}
	}
	if !matched {
		return false
	}
	// Dual-stage cache synchronization: reject regressive sequence versions.
	if seq_ver < link.peer_seq_ver || (link.authenticated && seq_ver < link.cache_seq_ver) {
		return false
	}
	link.peer_seq_ver = seq_ver
	link.cache_seq_ver = seq_ver
	link.authenticated = true
	return true
}

// =========================== D9-03: Expert Parallelism & P2PDMA ============

pub struct EpDispatchPlan {
pub:
	num_gpus          int
	num_experts       int
	experts_per_gpu   []int
	q8_dispatch_bytes u64
	fp16_bytes        u64
	imbalance_ratio   f64
	valid             bool
}

pub fn plan_uniep_q8_dispatch(num_gpus int, num_experts int, token_expert_counts []int, hidden_dim int) EpDispatchPlan {
	if num_gpus <= 0 || num_experts <= 0 {
		return EpDispatchPlan{ valid: false }
	}
	mut per_gpu := []int{len: num_gpus}
	mut gpu_loads := []int{len: num_gpus}
	for e := 0; e < num_experts; e++ {
		g := e % num_gpus
		per_gpu[g]++
		if e < token_expert_counts.len && token_expert_counts[e] > 0 {
			gpu_loads[g] += token_expert_counts[e]
		}
	}
	mut total_toks := 0
	mut max_load := 0
	for l in gpu_loads {
		total_toks += l
		if l > max_load {
			max_load = l
		}
	}
	avg_load := if num_gpus > 0 { f64(total_toks) / f64(num_gpus) } else { 1.0 }
	imb := if avg_load > 0.0 { f64(max_load) / avg_load } else { 1.0 }
	h := u64(if hidden_dim > 0 { hidden_dim } else { 4096 })
	// Q8 dispatch: 1 byte/elem + 4-byte scale per 128 elems vs FP16 2 bytes/elem.
	q8_row := h + ((h + 127) / 128) * 4
	fp16_row := h * 2
	tok_u := u64(if total_toks > 0 { total_toks } else { num_experts })
	return EpDispatchPlan{
		num_gpus:          num_gpus
		num_experts:       num_experts
		experts_per_gpu:   per_gpu
		q8_dispatch_bytes: tok_u * q8_row
		fp16_bytes:        tok_u * fp16_row
		imbalance_ratio:   imb
		valid:             true
	}
}

pub struct NvmeP2pDmaConfig {
pub:
	xolp2p_present   bool
	bar1_free_bytes  u64
	iommu_blocks_p2p bool
	alignment_bytes  u64 = 4096
	nvme_bw_gbps     f64 = 12.0
}

pub struct P2pDmaVerdict {
pub:
	use_direct_p2pdma bool
	transfer_ms       f64
	path              string // 'xolp2p_direct' | 'host_bounce_fallback'
	reason            string
}

pub fn evaluate_nvme_p2pdma(cfg NvmeP2pDmaConfig, vram_offset u64, size_bytes u64) P2pDmaVerdict {
	if size_bytes == 0 {
		return P2pDmaVerdict{ use_direct_p2pdma: false, path: 'host_bounce_fallback', reason: 'zero_size' }
	}
	align := if cfg.alignment_bytes > 0 { cfg.alignment_bytes } else { u64(4096) }
	aligned := (vram_offset % align == 0) && (size_bytes % align == 0)
	bw := if cfg.nvme_bw_gbps > 0.0 { cfg.nvme_bw_gbps } else { 7.0 }
	direct_ms := (f64(size_bytes) / (bw * 1.0e9)) * 1000.0
	if !cfg.xolp2p_present {
		return P2pDmaVerdict{
			use_direct_p2pdma: false
			transfer_ms:       direct_ms * 1.65
			path:              'host_bounce_fallback'
			reason:            'xolp2p_driver_absent'
		}
	}
	if cfg.iommu_blocks_p2p {
		return P2pDmaVerdict{
			use_direct_p2pdma: false
			transfer_ms:       direct_ms * 1.65
			path:              'host_bounce_fallback'
			reason:            'iommu_acs_blocks_p2p'
		}
	}
	if !aligned {
		return P2pDmaVerdict{
			use_direct_p2pdma: false
			transfer_ms:       direct_ms * 1.65
			path:              'host_bounce_fallback'
			reason:            'unaligned_bar1_offset_or_size'
		}
	}
	if size_bytes > cfg.bar1_free_bytes {
		return P2pDmaVerdict{
			use_direct_p2pdma: false
			transfer_ms:       direct_ms * 1.65
			path:              'host_bounce_fallback'
			reason:            'bar1_aperture_exhausted'
		}
	}
	return P2pDmaVerdict{
		use_direct_p2pdma: true
		transfer_ms:       direct_ms
		path:              'xolp2p_direct'
		reason:            'ok'
	}
}

// =========================== D9-04: Data-Parallel Replicas & Failover ======

pub struct ReplicaNode {
pub mut:
	replica_id     int
	gpu_id         int
	cpu_affinity   []int
	healthy        bool = true
	active_load    int
	warm_prefixes  map[u64]bool
	restart_count  int
	consecutive_ok int
	shm_arena_ver  u64
}

pub struct ReplicaEngine {
pub mut:
	replicas          []ReplicaNode
	shm_arena_path    string = '/dev/shm/esv_expert_arena'
	shm_arena_version u64    = 1
	failover_active   bool
	secondary_backend string = 'standby-secondary'
	max_restarts      int    = 5
}

pub fn new_replica_engine(gpu_ids []int, cores_per_replica int) ReplicaEngine {
	mut reps := []ReplicaNode{cap: gpu_ids.len}
	cpr := if cores_per_replica > 0 { cores_per_replica } else { 2 }
	for i, g in gpu_ids {
		mut cpus := []int{cap: cpr}
		for c := 0; c < cpr; c++ {
			cpus << i * cpr + c
		}
		reps << ReplicaNode{
			replica_id:    i
			gpu_id:        g
			cpu_affinity:  cpus
			healthy:       true
			warm_prefixes: map[u64]bool{}
			shm_arena_ver: 1
		}
	}
	return ReplicaEngine{
		replicas: reps
	}
}

pub struct ReplicaRouteDecision {
pub:
	replica_id      int
	used_prefix_hit bool
	used_failover   bool
	backend_label   string
}

pub fn (mut re ReplicaEngine) route_request(prefix_hash u64) ReplicaRouteDecision {
	// 1) Prefer healthy replica with warm prefix_hash and lowest active load.
	mut best_warm := -1
	mut best_warm_load := 1_000_000_000
	mut best_cold := -1
	mut best_cold_load := 1_000_000_000
	for i, r in re.replicas {
		if !r.healthy || r.shm_arena_ver != re.shm_arena_version {
			continue
		}
		if prefix_hash != 0 && r.warm_prefixes[prefix_hash] {
			if r.active_load < best_warm_load {
				best_warm = i
				best_warm_load = r.active_load
			}
		}
		if r.active_load < best_cold_load {
			best_cold = i
			best_cold_load = r.active_load
		}
	}
	if best_warm >= 0 {
		prefix_hit := !re.failover_active
		re.failover_active = false
		re.replicas[best_warm].active_load++
		return ReplicaRouteDecision{
			replica_id:      re.replicas[best_warm].replica_id
			used_prefix_hit: prefix_hit
			used_failover:   false
			backend_label:   'replica-${re.replicas[best_warm].replica_id}'
		}
	}
	if best_cold >= 0 {
		re.failover_active = false
		re.replicas[best_cold].active_load++
		if prefix_hash != 0 {
			re.replicas[best_cold].warm_prefixes[prefix_hash] = true
		}
		return ReplicaRouteDecision{
			replica_id:      re.replicas[best_cold].replica_id
			used_prefix_hit: false
			used_failover:   false
			backend_label:   'replica-${re.replicas[best_cold].replica_id}'
		}
	}
	// All primary replicas unhealthy -> dual-backend failover.
	re.failover_active = true
	return ReplicaRouteDecision{
		replica_id:      -1
		used_prefix_hit: false
		used_failover:   true
		backend_label:   re.secondary_backend
	}
}

pub fn (mut re ReplicaEngine) mark_fault_and_auto_heal(replica_id int) bool {
	for i := 0; i < re.replicas.len; i++ {
		if re.replicas[i].replica_id == replica_id {
			re.replicas[i].healthy = false
			re.replicas[i].active_load = 0
			if re.replicas[i].restart_count < re.max_restarts {
				re.replicas[i].restart_count++
				re.replicas[i].healthy = true
				if re.replicas[i].shm_arena_ver != re.shm_arena_version {
					re.replicas[i].warm_prefixes.clear()
				}
				re.replicas[i].shm_arena_ver = re.shm_arena_version
				return true
			}
			return false
		}
	}
	return false
}

// =========================== D9-05: 1P1D Disaggregation & RDMA =============

pub enum KvHandoffTransport {
	shm_split_engine
	rdma_rocev2_qwen4
	tcp_fallback
}

pub struct DisaggBreakEven {
pub:
	should_disaggregate  bool
	kv_transfer_ms       f64
	interference_save_ms f64
	break_even_tokens    int
	transport            KvHandoffTransport
}

pub fn evaluate_1p1d_break_even(prompt_tokens int, kv_bytes_per_token u64, transport KvHandoffTransport, decode_interference_ms_per_1k f64) DisaggBreakEven {
	bw_gbps := match transport {
		.shm_split_engine { 48.0 }
		.rdma_rocev2_qwen4 { 25.0 } // 200GbE RoCEv2
		.tcp_fallback { 2.5 }
	}
	fixed_lat_ms := match transport {
		.shm_split_engine { 0.15 }
		.rdma_rocev2_qwen4 { 0.35 }
		.tcp_fallback { 2.50 }
	}
	kv_b := f64(prompt_tokens) * f64(kv_bytes_per_token)
	xfer_ms := fixed_lat_ms + (kv_b / (bw_gbps * 1.0e9)) * 1000.0
	save_ms := (f64(prompt_tokens) / 1000.0) * decode_interference_ms_per_1k

	// Solve fixed_lat + T * (kv_bpt / bw_bpms) <= T * (save_per_1k / 1000)
	xfer_per_tok := (f64(kv_bytes_per_token) / (bw_gbps * 1.0e9)) * 1000.0
	save_per_tok := decode_interference_ms_per_1k / 1000.0
	net_gain_per_tok := save_per_tok - xfer_per_tok
	be_toks := if net_gain_per_tok > 1e-9 {
		int(math.ceil(fixed_lat_ms / net_gain_per_tok))
	} else {
		1_000_000_000
	}
	return DisaggBreakEven{
		should_disaggregate:  prompt_tokens >= be_toks && save_ms > xfer_ms
		kv_transfer_ms:       xfer_ms
		interference_save_ms: save_ms
		break_even_tokens:    be_toks
		transport:            transport
	}
}

pub struct ClusterControlAuth {
pub mut:
	secret       string
	prev_secret  string
	key_id       string = 'primary'
	prev_key_id  string = 'previous'
	max_skew_sec i64    = 30
	seen_nonces  map[string]bool
}

pub fn (mut a ClusterControlAuth) rotate_secret(new_secret string, new_key_id string) ! {
	ns := new_secret.trim_space()
	if ns.len == 0 {
		return error('cluster HMAC secret must not be empty')
	}
	nk := new_key_id.trim_space()
	if nk.len == 0 {
		return error('cluster HMAC key_id must not be empty')
	}
	a.prev_secret = a.secret
	a.prev_key_id = a.key_id
	a.secret = ns
	a.key_id = nk
}

pub fn (a &ClusterControlAuth) sign_command(cmd string, nonce string, ts_sec i64) string {
	if a.secret.len == 0 {
		return ''
	}
	msg := '${cmd}|${nonce}|${ts_sec}'
	return hmac.new(a.secret.bytes(), msg.bytes(), sha256.sum, sha256.block_size).hex()
}

pub fn (mut a ClusterControlAuth) verify_command(cmd string, nonce string, ts_sec i64, now_sec i64, mac_hex string) bool {
	if (a.secret.len == 0 && a.prev_secret.len == 0) || nonce.len == 0 || mac_hex.len == 0 {
		return false
	}
	skew := if now_sec >= ts_sec { now_sec - ts_sec } else { ts_sec - now_sec }
	if skew > a.max_skew_sec {
		return false
	}
	if a.seen_nonces[nonce] {
		return false // replay rejected
	}
	mut matched := false
	if a.secret.len > 0 {
		cur_mac := a.sign_command(cmd, nonce, ts_sec)
		if hmac.equal(cur_mac.bytes(), mac_hex.bytes()) {
			matched = true
		}
	}
	if !matched && a.prev_secret.len > 0 {
		msg := '${cmd}|${nonce}|${ts_sec}'
		old_mac := hmac.new(a.prev_secret.bytes(), msg.bytes(), sha256.sum, sha256.block_size).hex()
		if hmac.equal(old_mac.bytes(), mac_hex.bytes()) {
			matched = true
			eprintln('[distributed_topology] info: verified command via rotated prev_key_id=${a.prev_key_id}')
		}
	}
	if !matched {
		return false
	}
	if a.seen_nonces.len >= 4096 {
		mut evict_n := ''
		for k, _ in a.seen_nonces {
			if evict_n.len == 0 || k < evict_n {
				evict_n = k
			}
		}
		if evict_n.len > 0 {
			a.seen_nonces.delete(evict_n)
		}
	}
	a.seen_nonces[nonce] = true
	return true
}

// =========================== D9-06: Residency, Hot Swap & Conductor ========

pub enum FitVerdictKind {
	fits_full_vram
	fits_with_offload
	oom_rejected
}

pub struct ModelFitAssessment {
pub:
	verdict      FitVerdictKind
	required_mb  u64
	available_mb u64
	headroom_mb  i64
	offload_mb   u64
	reason       string
}

pub fn assess_model_fit(weights_mb u64, kv_min_mb u64, scratch_mb u64, vram_total_mb u64, vram_reserve_mb u64, host_ram_avail_mb u64) ModelFitAssessment {
	req := weights_mb + kv_min_mb + scratch_mb
	avail := if vram_total_mb > vram_reserve_mb { vram_total_mb - vram_reserve_mb } else { u64(0) }
	if req <= avail {
		return ModelFitAssessment{
			verdict:      .fits_full_vram
			required_mb:  req
			available_mb: avail
			headroom_mb:  i64(avail - req)
			offload_mb:   0
			reason:       'fits_in_vram'
		}
	}
	deficit := req - avail
	// KV + scratch must stay in VRAM; weights may spill to host RAM.
	if kv_min_mb + scratch_mb <= avail && deficit <= host_ram_avail_mb {
		return ModelFitAssessment{
			verdict:      .fits_with_offload
			required_mb:  req
			available_mb: avail
			headroom_mb:  -i64(deficit)
			offload_mb:   deficit
			reason:       'requires_host_weight_offload'
		}
	}
	return ModelFitAssessment{
		verdict:      .oom_rejected
		required_mb:  req
		available_mb: avail
		headroom_mb:  -i64(deficit)
		offload_mb:   deficit
		reason:       'exceeds_vram_and_host_capacity'
	}
}

pub enum ConductorRole {
	laya
	narrator
	shadow
}

pub struct ResidentModelSlot {
pub mut:
	model_id      string
	worker_pid    int
	role          ConductorRole = .laya
	vram_mb       u64
	last_used_sec i64
	active_reqs   int
	loaded        bool
}

pub struct ResidencyController {
pub mut:
	slots             []ResidentModelSlot
	active_model_id   string
	vram_total_mb     u64 = 32768
	vram_reserve_mb   u64 = 1024
	idle_unload_sec   i64 = 600
	swap_count        u64
	non_draining_vram bool = true
}

pub fn new_residency_controller(vram_total_mb u64, vram_reserve_mb u64) ResidencyController {
	return ResidencyController{
		slots:           []ResidentModelSlot{}
		vram_total_mb:   vram_total_mb
		vram_reserve_mb: vram_reserve_mb
	}
}

pub const residency_max_slots = 64

pub fn (mut rc ResidencyController) register_model(slot ResidentModelSlot) {
	for i := 0; i < rc.slots.len; i++ {
		if rc.slots[i].model_id == slot.model_id {
			rc.slots[i] = slot
			return
		}
	}
	if rc.slots.len >= residency_max_slots {
		mut evict_idx := 0
		for i := 0; i < rc.slots.len; i++ {
			if !rc.slots[i].loaded {
				evict_idx = i
				break
			}
		}
		rc.slots.delete(evict_idx)
	}
	rc.slots << slot
	if rc.active_model_id.len == 0 && slot.loaded {
		rc.active_model_id = slot.model_id
	}
}

// hot_swap switches the active model atomically without dropping in-flight
// requests on the outgoing model slot.
pub fn (mut rc ResidencyController) hot_swap(target_model_id string, now_sec i64) bool {
	for i := 0; i < rc.slots.len; i++ {
		if rc.slots[i].model_id == target_model_id && rc.slots[i].loaded {
			rc.active_model_id = target_model_id
			rc.slots[i].last_used_sec = now_sec
			rc.swap_count++
			return true
		}
	}
	return false
}

// resize_vram_reserve_live updates vram_reserve_mb without draining active
// requests, rejecting only if the new reserve would collide with resident weights.
pub fn (mut rc ResidencyController) resize_vram_reserve_live(new_reserve_mb u64) bool {
	mut used := u64(0)
	for s in rc.slots {
		if s.loaded {
			used += s.vram_mb
		}
	}
	if new_reserve_mb >= rc.vram_total_mb || used + new_reserve_mb > rc.vram_total_mb {
		return false
	}
	rc.vram_reserve_mb = new_reserve_mb
	return true
}

// evict_idle_models unloads inactive, non-active models whose idle time exceeds idle_unload_sec.
pub fn (mut rc ResidencyController) evict_idle_models(now_sec i64) []string {
	mut unloaded := []string{}
	for i := 0; i < rc.slots.len; i++ {
		if !rc.slots[i].loaded || rc.slots[i].active_reqs > 0 {
			continue
		}
		if rc.slots[i].model_id == rc.active_model_id {
			continue
		}
		if now_sec - rc.slots[i].last_used_sec >= rc.idle_unload_sec {
			rc.slots[i].loaded = false
			unloaded << rc.slots[i].model_id
		}
	}
	return unloaded
}

pub fn (rc &ResidencyController) shadow_targets() []string {
	mut out := []string{}
	for s in rc.slots {
		if s.loaded && s.role == .shadow {
			out << s.model_id
		}
	}
	return out
}

// Unified cluster controller wired into Scheduler.
pub struct DistributedClusterController {
pub mut:
	tp_plan     TpTopologyPlan
	pp_plan     PpPlan
	ep_plan     EpDispatchPlan
	replicas    ReplicaEngine
	auth        ClusterControlAuth
	residency   ResidencyController
	stage_link  TcpStageLink
	nvme_p2p    NvmeP2pDmaConfig
	last_fit    ModelFitAssessment
	last_disagg DisaggBreakEven
	last_p2p    P2pDmaVerdict
}

pub struct ClusterAuthConfig {
pub:
	secret      string
	prev_secret string
	key_id      string
}

pub struct StageAuthConfig {
pub:
	hmac_secret      string
	prev_hmac_secret string
	key_id           string
}

struct DistributedAuthConfigState {
mut:
	mu      sync.Mutex
	cluster ClusterAuthConfig
	stage   StageAuthConfig
}

const distributed_auth_config_state = &DistributedAuthConfigState{}

fn distributed_auth_config_state_ref() &DistributedAuthConfigState {
	return unsafe { distributed_auth_config_state }
}

pub fn set_distributed_auth_config(cluster ClusterAuthConfig, stage StageAuthConfig) {
	mut st := distributed_auth_config_state_ref()
	st.mu.@lock()
	st.cluster = ClusterAuthConfig{
		secret:      cluster.secret.trim_space()
		prev_secret: cluster.prev_secret.trim_space()
		key_id:      cluster.key_id.trim_space()
	}
	st.stage = StageAuthConfig{
		hmac_secret:      stage.hmac_secret.trim_space()
		prev_hmac_secret: stage.prev_hmac_secret.trim_space()
		key_id:           stage.key_id.trim_space()
	}
	st.mu.unlock()
}

pub fn get_distributed_auth_config() (ClusterAuthConfig, StageAuthConfig) {
	st := distributed_auth_config_state_ref()
	st.mu.@lock()
	cluster := st.cluster
	stage := st.stage
	st.mu.unlock()
	return cluster, stage
}

pub fn new_distributed_cluster_controller_with_auth(cluster ClusterAuthConfig, stage StageAuthConfig) DistributedClusterController {
	mut residency := new_residency_controller(32768, 1024)
	fit := assess_model_fit(16384, 4096, 1024, 32768, 1024, 65536)
	residency.register_model(ResidentModelSlot{
		model_id: 'primary'
		vram_mb:  16384
		role:     .laya
		loaded:   true
	})
	cur_cluster_sec := cluster.secret.trim_space()
	prev_cluster_sec := cluster.prev_secret.trim_space()
	cur_cluster_kid := if cluster.key_id.trim_space().len > 0 {
		cluster.key_id.trim_space()
	} else {
		'primary'
	}
	cluster_auth := ClusterControlAuth{
		secret:      cur_cluster_sec
		prev_secret: prev_cluster_sec
		key_id:      if cur_cluster_sec.len > 0 { cur_cluster_kid } else { 'previous' }
		prev_key_id: 'previous'
	}
	stage_kid := if stage.key_id.trim_space().len > 0 {
		stage.key_id.trim_space()
	} else {
		'primary'
	}
	return DistributedClusterController{
		tp_plan:    plan_tp_topology([0], []LinkProbe{}, 248320, 16384, true)
		pp_plan:    plan_pp_shards([0], [1.0], 64)
		ep_plan:    plan_uniep_q8_dispatch(1, 64, []int{}, 4096)
		replicas:   new_replica_engine([0], 4)
		auth:       cluster_auth
		residency:  residency
		stage_link: TcpStageLink{
			hmac_secret:      stage.hmac_secret.trim_space()
			prev_hmac_secret: stage.prev_hmac_secret.trim_space()
			key_id:           stage_kid
		}
		nvme_p2p:   NvmeP2pDmaConfig{}
		last_fit:   fit
	}
}

pub fn new_distributed_cluster_controller() DistributedClusterController {
	cluster, stage := get_distributed_auth_config()
	return new_distributed_cluster_controller_with_auth(cluster, stage)
}

pub fn (mut c DistributedClusterController) on_request_admit(prefix_hash u64, prompt_tokens int, kv_bytes_per_token u64, now_sec i64) ReplicaRouteDecision {
	route := c.replicas.route_request(prefix_hash)
	if prompt_tokens >= 2048 {
		c.last_disagg = evaluate_1p1d_break_even(prompt_tokens, kv_bytes_per_token, .rdma_rocev2_qwen4,
			1.5)
	}
	_ = c.residency.evict_idle_models(now_sec)
	_ = c.residency.shadow_targets()
	return route
}

pub fn (mut c DistributedClusterController) on_replica_fault(replica_id int) bool {
	return c.replicas.mark_fault_and_auto_heal(replica_id)
}

pub fn (mut c DistributedClusterController) on_vram_pressure(new_reserve_mb u64, target_model string, now_sec i64) bool {
	resized := c.residency.resize_vram_reserve_live(new_reserve_mb)
	if target_model.len > 0 {
		return c.residency.hot_swap(target_model, now_sec)
	}
	return resized
}

pub fn (mut c DistributedClusterController) check_kv_p2p_offload(vram_offset u64, size_bytes u64) P2pDmaVerdict {
	c.last_p2p = evaluate_nvme_p2pdma(c.nvme_p2p, vram_offset, size_bytes)
	return c.last_p2p
}

pub fn (mut c DistributedClusterController) sync_stage_peer(seq_ver u64, payload_hash string, mac_hex string) bool {
	c.stage_link.validate_public_url() or {
		eprintln('[distributed_topology] warn=stage_public_url_invalid err=${err}')
		return false
	}
	cluster_cfg, _ := get_distributed_auth_config()
	latest_sec := cluster_cfg.secret.trim_space()
	latest_kid := if cluster_cfg.key_id.trim_space().len > 0 {
		cluster_cfg.key_id.trim_space()
	} else {
		'primary'
	}
	if latest_sec.len > 0 && latest_sec != c.auth.secret {
		c.auth.rotate_secret(latest_sec, latest_kid) or {
			eprintln('[distributed_topology] warn=rotate_secret_failed err=${err}')
		}
	}
	if c.auth.secret.len > 0 && payload_hash.len > 0 && mac_hex.len > 0 {
		seq_ts := i64(seq_ver)
		now_sec := time.now().unix()
		if c.auth.verify_command(payload_hash, 'stage_${seq_ver}', seq_ts, now_sec, mac_hex) {
			return true
		}
	}
	return c.stage_link.verify_and_sync_peer(seq_ver, payload_hash, mac_hex)
}
