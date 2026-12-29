module codecs

pub struct PhotonConfig {
pub mut:
	enabled               bool
	l0_window_tokens      int  = 512
	l1_chunk_size         int  = 16
	l2_chunk_size         int  = 64
	recursive_coarse_only bool = true
	tail_window           int  = 1024
	compress_stride       int  = 16
	compress_after_layer  int  = 8
}

pub fn (c PhotonConfig) should_compress_prefill(seq_len int) bool {
	// Compression triggers iff keeping the exact tail plus stride-chunked prefix
	// strictly reduces the number of surviving rows.
	return c.compressed_row_count(seq_len) < seq_len
}

pub fn (c PhotonConfig) should_compress_at_layer(layer_idx int, seq_len int) bool {
	return c.should_compress_prefill(seq_len) && layer_idx >= c.compress_after_layer
}

pub fn (c PhotonConfig) compressed_row_count(rows int) int {
	if rows <= 0 {
		return 0
	}
	if !c.enabled {
		return rows
	}
	stride := if c.compress_stride > 1 { c.compress_stride } else { 1 }
	if stride <= 1 {
		return rows
	}
	tail := if c.tail_window > 0 { c.tail_window } else { 0 }
	if rows < tail + stride {
		return rows
	}
	prefix_rows := rows - tail
	compressed_prefix := (prefix_rows + stride - 1) / stride
	return compressed_prefix + tail
}

pub struct PhotonHierarchy {
pub mut:
	cfg          PhotonConfig
	total_tokens int
	l1_tokens    int
	l2_tokens    int
}

pub fn new_photon_hierarchy(cfg PhotonConfig) PhotonHierarchy {
	return PhotonHierarchy{
		cfg: cfg
	}
}

pub fn (mut h PhotonHierarchy) advance(n_tokens int) {
	if n_tokens <= 0 {
		return
	}
	h.total_tokens += n_tokens
	if !h.cfg.enabled {
		h.l1_tokens = 0
		h.l2_tokens = 0
		return
	}
	l0_win := if h.cfg.l0_window_tokens > 0 { h.cfg.l0_window_tokens } else { 0 }
	overflow := if h.total_tokens > l0_win { h.total_tokens - l0_win } else { 0 }
	l1_cs := if h.cfg.l1_chunk_size > 0 { h.cfg.l1_chunk_size } else { 16 }
	l2_cs := if h.cfg.l2_chunk_size > 0 { h.cfg.l2_chunk_size } else { 64 }
	h.l1_tokens = overflow / l1_cs
	h.l2_tokens = h.l1_tokens / l2_cs
}

pub fn (mut h PhotonHierarchy) reset() {
	h.total_tokens = 0
	h.l1_tokens = 0
	h.l2_tokens = 0
}

pub fn (mut h PhotonHierarchy) rewind(n_tokens int) {
	if n_tokens <= 0 {
		return
	}
	if n_tokens >= h.total_tokens {
		h.reset()
		return
	}
	h.total_tokens -= n_tokens
	if !h.cfg.enabled {
		h.l1_tokens = 0
		h.l2_tokens = 0
		return
	}
	l0_win := if h.cfg.l0_window_tokens > 0 { h.cfg.l0_window_tokens } else { 0 }
	overflow := if h.total_tokens > l0_win { h.total_tokens - l0_win } else { 0 }
	l1_cs := if h.cfg.l1_chunk_size > 0 { h.cfg.l1_chunk_size } else { 16 }
	l2_cs := if h.cfg.l2_chunk_size > 0 { h.cfg.l2_chunk_size } else { 64 }
	h.l1_tokens = overflow / l1_cs
	h.l2_tokens = h.l1_tokens / l2_cs
}

pub fn (h PhotonHierarchy) effective_decode_kv_tokens() int {
	if !h.cfg.enabled || h.total_tokens <= 0 {
		return h.total_tokens
	}
	l0_win := if h.cfg.l0_window_tokens > 0 { h.cfg.l0_window_tokens } else { 0 }
	if h.total_tokens <= l0_win {
		return h.total_tokens
	}
	// Decode compression only governs KV rows once the configured compression
	// threshold is reached at the first compressed layer; below it all rows stay.
	if !h.cfg.should_compress_at_layer(h.cfg.compress_after_layer, h.total_tokens) {
		return h.total_tokens
	}
	l2_cs := if h.cfg.l2_chunk_size > 0 { h.cfg.l2_chunk_size } else { 64 }
	coarse := if h.cfg.recursive_coarse_only && h.l2_tokens > 0 {
		h.l2_tokens + (h.l1_tokens % l2_cs)
	} else {
		h.l1_tokens
	}
	eff := l0_win + coarse
	return if eff < h.total_tokens { eff } else { h.total_tokens }
}

pub fn (h PhotonHierarchy) bandwidth_savings_ratio() f32 {
	if h.total_tokens <= 0 {
		return 1.0
	}
	eff := h.effective_decode_kv_tokens()
	if eff <= 0 {
		return 1.0
	}
	return f32(h.total_tokens) / f32(eff)
}

pub fn (h PhotonHierarchy) should_compress_prefill(seq_len int) bool {
	return h.cfg.should_compress_at_layer(h.cfg.compress_after_layer, seq_len)
}
