module scheduler

// ---------------------------------------------------------------------------
// D8-07: Analytical physics cost model (PhysicsCostModel) + constraint-
// programming placement & schedule solver (PlacementSolver).
// ---------------------------------------------------------------------------

pub struct HardwarePhysics {
pub:
	gpu_count        int = 1
	vram_per_gpu_mb  u64 = 32768
	fp16_tflops      f64 = 104.8
	fp4_tflops       f64 = 419.0
	hbm_bw_gbps      f64 = 1792.0
	pcie_bw_gbps     f64 = 64.0
	nvlink_bw_gbps   f64 = 0.0
	overhead_us_step f64 = 120.0
}

pub struct ModelPhysics {
pub:
	num_layers             int = 64
	weight_mb_per_layer    f64 = 280.0
	active_mb_per_layer    f64 = 64.0 // MoE active weights per decode token
	flops_per_token_layer  f64 = 1.2e8
	kv_bytes_per_tok_layer u64 = 1024
	scratch_mb             f64 = 1536.0
}

pub struct RooflineEstimate {
pub:
	compute_ms           f64
	memory_ms            f64
	offload_ms           f64
	total_ms             f64
	arithmetic_intensity f64
	bound_regime         string // 'compute' | 'memory' | 'offload'
}

pub struct PhysicsCostModel {
pub:
	hw    HardwarePhysics
	model ModelPhysics
}

pub fn new_physics_cost_model(hw &HardwarePhysics, model ModelPhysics) PhysicsCostModel {
	return PhysicsCostModel{
		hw:    *hw
		model: model
	}
}

pub fn (m &PhysicsCostModel) estimate_prefill(chunk_tokens int, batch_size int, gpu_layers int, cpu_layers int) RooflineEstimate {
	toks := if chunk_tokens > 0 { chunk_tokens } else { 1 }
	bs := if batch_size > 0 { batch_size } else { 1 }
	gl := if gpu_layers > 0 { gpu_layers } else { 0 }
	cl := if cpu_layers > 0 { cpu_layers } else { 0 }
	total_layers := gl + cl
	if total_layers == 0 {
		return RooflineEstimate{ bound_regime: 'compute' }
	}
	eff_tflops := if m.hw.fp4_tflops > 0.0 { m.hw.fp4_tflops } else { m.hw.fp16_tflops }
	gpu_scale := f64(if m.hw.gpu_count > 0 { m.hw.gpu_count } else { 1 })
	total_flops := f64(toks * bs) * f64(total_layers) * m.model.flops_per_token_layer
	compute_ms := (total_flops / (eff_tflops * 1.0e12 * gpu_scale)) * 1000.0

	// Weight + KV write bytes on GPU HBM.
	weight_bytes := f64(gl) * m.model.weight_mb_per_layer * 1024.0 * 1024.0
	kv_bytes := f64(toks * bs) * f64(gl) * f64(m.model.kv_bytes_per_tok_layer)
	hbm_bw_bps := (if m.hw.hbm_bw_gbps > 0.0 { m.hw.hbm_bw_gbps } else { 1000.0 }) * 1.0e9 * gpu_scale
	memory_ms := ((weight_bytes + kv_bytes) / hbm_bw_bps) * 1000.0

	// Offloaded layers stream over PCIe.
	offload_bytes := f64(cl) * m.model.weight_mb_per_layer * 1024.0 * 1024.0
	pcie_bps := (if m.hw.pcie_bw_gbps > 0.0 { m.hw.pcie_bw_gbps } else { 32.0 }) * 1.0e9
	offload_ms := (offload_bytes / pcie_bps) * 1000.0

	denom_bytes := weight_bytes + kv_bytes + offload_bytes
	ai := if denom_bytes > 0.0 { total_flops / denom_bytes } else { 0.0 }

	mut core_ms := compute_ms
	mut regime := 'compute'
	if memory_ms > core_ms {
		core_ms = memory_ms
		regime = 'memory'
	}
	if offload_ms > core_ms {
		regime = 'offload'
	}
	total_ms := core_ms + offload_ms + (m.hw.overhead_us_step / 1000.0)
	return RooflineEstimate{
		compute_ms:           compute_ms
		memory_ms:            memory_ms
		offload_ms:           offload_ms
		total_ms:             total_ms
		arithmetic_intensity: ai
		bound_regime:         regime
	}
}

pub fn (m &PhysicsCostModel) estimate_decode_step(batch_size int, avg_seq_len int, gpu_layers int, cpu_layers int) RooflineEstimate {
	bs := if batch_size > 0 { batch_size } else { 1 }
	seq := if avg_seq_len > 0 { avg_seq_len } else { 1 }
	gl := if gpu_layers > 0 { gpu_layers } else { 0 }
	cl := if cpu_layers > 0 { cpu_layers } else { 0 }
	total_layers := gl + cl
	if total_layers == 0 {
		return RooflineEstimate{ bound_regime: 'memory' }
	}
	gpu_scale := f64(if m.hw.gpu_count > 0 { m.hw.gpu_count } else { 1 })
	eff_tflops := if m.hw.fp4_tflops > 0.0 { m.hw.fp4_tflops } else { m.hw.fp16_tflops }
	total_flops := f64(bs) * f64(total_layers) * m.model.flops_per_token_layer
	compute_ms := (total_flops / (eff_tflops * 1.0e12 * gpu_scale)) * 1000.0

	// Active weights (MoE sparse) + full KV scan for all active sequences.
	active_w_mb := if m.model.active_mb_per_layer > 0.0 {
		m.model.active_mb_per_layer
	} else {
		m.model.weight_mb_per_layer
	}
	weight_bytes := f64(gl) * active_w_mb * 1024.0 * 1024.0
	kv_scan_bytes := f64(bs * seq) * f64(gl) * f64(m.model.kv_bytes_per_tok_layer)
	hbm_bw_bps := (if m.hw.hbm_bw_gbps > 0.0 { m.hw.hbm_bw_gbps } else { 1000.0 }) * 1.0e9 * gpu_scale
	memory_ms := ((weight_bytes + kv_scan_bytes) / hbm_bw_bps) * 1000.0

	offload_bytes := f64(cl) * active_w_mb * 1024.0 * 1024.0
	pcie_bps := (if m.hw.pcie_bw_gbps > 0.0 { m.hw.pcie_bw_gbps } else { 32.0 }) * 1.0e9
	offload_ms := (offload_bytes / pcie_bps) * 1000.0

	denom_bytes := weight_bytes + kv_scan_bytes + offload_bytes
	ai := if denom_bytes > 0.0 { total_flops / denom_bytes } else { 0.0 }

	mut core_ms := memory_ms
	mut regime := 'memory'
	if compute_ms > core_ms {
		core_ms = compute_ms
		regime = 'compute'
	}
	if offload_ms > core_ms {
		regime = 'offload'
	}
	total_ms := core_ms + offload_ms + (m.hw.overhead_us_step / 1000.0)
	return RooflineEstimate{
		compute_ms:           compute_ms
		memory_ms:            memory_ms
		offload_ms:           offload_ms
		total_ms:             total_ms
		arithmetic_intensity: ai
		bound_regime:         regime
	}
}

// ---------------------------------------------------------------------------
// Constraint-Programming Placement & Schedule Solver (CP-SAT finite-domain
// branch-and-bound over layer placement, batch cap, and prefill chunk size).
// ---------------------------------------------------------------------------

pub struct SolverConstraints {
pub:
	max_batch_upper   int = 16
	min_chunk         int = 64
	max_chunk         int = 2048
	avg_seq_len       int = 4096
	target_itl_ms     f64 = 35.0
	vram_reserve_mb   f64 = 1024.0
	allow_cpu_offload bool = true
}

pub struct PlacementSolution {
pub:
	feasible         bool
	infeasible_reason string
	gpu_layers       int
	cpu_layers       int
	per_gpu_layers   []int
	optimal_batch    int
	optimal_chunk    int
	est_decode_ms    f64
	est_prefill_ms   f64
	est_vram_used_mb f64
	objective_score  f64
	explored_states  int
}

pub struct PlacementSolver {
pub mut:
	enabled       bool
	cost_model    PhysicsCostModel
	last_solution PlacementSolution
}

pub fn new_placement_solver(enabled bool, hw &HardwarePhysics, model ModelPhysics) PlacementSolver {
	return PlacementSolver{
		enabled:    enabled
		cost_model: new_physics_cost_model(hw, model)
	}
}

pub fn (mut s PlacementSolver) solve(c SolverConstraints) PlacementSolution {
	gpus := if s.cost_model.hw.gpu_count > 0 { s.cost_model.hw.gpu_count } else { 1 }
	total_vram_mb := f64(gpus) * f64(s.cost_model.hw.vram_per_gpu_mb)
	usable_vram_mb := total_vram_mb - c.vram_reserve_mb - s.cost_model.model.scratch_mb
	if usable_vram_mb <= 0.0 {
		sol := PlacementSolution{
			feasible:          false
			infeasible_reason: 'vram_reserve_and_scratch_exceed_total'
		}
		s.last_solution = sol
		return sol
	}

	n_layers := if s.cost_model.model.num_layers > 0 { s.cost_model.model.num_layers } else { 1 }
	max_b := if c.max_batch_upper > 0 { c.max_batch_upper } else { 1 }
	min_ck := if c.min_chunk > 0 { c.min_chunk } else { 64 }
	max_ck := if c.max_chunk >= min_ck { c.max_chunk } else { min_ck }

	// Finite candidate chunk grid (powers of 2 bounded by [min_ck, max_ck]).
	mut chunk_cands := []int{}
	mut ck := min_ck
	for ck < max_ck {
		chunk_cands << ck
		ck *= 2
	}
	chunk_cands << max_ck

	mut best := PlacementSolution{
		feasible:        false
		objective_score: 1.0e18
	}
	mut explored := 0
	mut any_mem_feasible := false

	// Branch over batch size (largest feasible throughput first) and maximal GPU layers.
	for b := 1; b <= max_b; b++ {
		kv_per_layer_mb := (f64(b * c.avg_seq_len) * f64(s.cost_model.model.kv_bytes_per_tok_layer)) / (1024.0 * 1024.0)
		mb_per_gpu_layer := s.cost_model.model.weight_mb_per_layer + kv_per_layer_mb
		max_gl_fit := if mb_per_gpu_layer > 0.0 {
			int(usable_vram_mb / mb_per_gpu_layer)
		} else {
			n_layers
		}
		gl := clamp_int(max_gl_fit, 0, n_layers)
		cl := n_layers - gl
		if cl > 0 && !c.allow_cpu_offload {
			continue
		}
		if gl == 0 && !c.allow_cpu_offload {
			continue
		}
		vram_used := f64(gl) * mb_per_gpu_layer + s.cost_model.model.scratch_mb
		if vram_used > total_vram_mb - c.vram_reserve_mb + 1e-6 {
			continue
		}
		any_mem_feasible = true

		dec := s.cost_model.estimate_decode_step(b, c.avg_seq_len, gl, cl)
		if c.target_itl_ms > 0.0 && dec.total_ms > c.target_itl_ms {
			// Prune: increasing batch only increases decode ITL.
			continue
		}

		for cand_ck in chunk_cands {
			explored++
			pf := s.cost_model.estimate_prefill(cand_ck, 1, gl, cl)
			// Objective: minimize decode latency + prefill interference while maximizing batch throughput.
			tps := f64(b) * (1000.0 / if dec.total_ms > 0.1 { dec.total_ms } else { 0.1 })
			score := dec.total_ms * 2.0 + pf.total_ms * 0.25 - tps * 0.05 + f64(cl) * 5.0
			if !best.feasible || score < best.objective_score {
				best = PlacementSolution{
					feasible:          true
					infeasible_reason: ''
					gpu_layers:        gl
					cpu_layers:        cl
					optimal_batch:     b
					optimal_chunk:     cand_ck
					est_decode_ms:     dec.total_ms
					est_prefill_ms:    pf.total_ms
					est_vram_used_mb:  vram_used
					objective_score:   score
					explored_states:   explored
				}
			}
		}
	}
	if best.feasible {
		mut per_gpu := []int{len: gpus}
		base_l := best.gpu_layers / gpus
		rem_l := best.gpu_layers % gpus
		for d := 0; d < gpus; d++ {
			per_gpu[d] = base_l + if d < rem_l { 1 } else { 0 }
		}
		best = PlacementSolution{
			...best
			per_gpu_layers: per_gpu
		}
	}

	if !best.feasible {
		reason := if !any_mem_feasible {
			'vram_capacity_exceeded_without_offload'
		} else {
			'target_itl_ms_infeasible'
		}
		best = PlacementSolution{
			feasible:          false
			infeasible_reason: reason
			explored_states:   explored
		}
	} else {
		best = PlacementSolution{ ...best, explored_states: explored }
	}
	s.last_solution = best
	return best
}
