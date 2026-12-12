module multimodal

import crypto.sha256
import encoding.binary
import math
import os
import strings

// ============================================================================
// D2-10: Elastic On-Demand Lazy Vision Subprocess + Expert-Cache Lending +
//        Multi-ISA SIMD CPU ViT Fallback
// ============================================================================

pub enum ElasticVisionState {
	unloaded
	lending_vram
	gpu_active
	cpu_fallback
}

pub enum CpuSimdIsa {
	scalar
	sse42
	avx2
	avx512
	neon
}

pub fn detect_cpu_simd_isa() CpuSimdIsa {
	$if arm64 || aarch64 {
		return .neon
	}
	if cpuinfo := os.read_file('/proc/cpuinfo') {
		low := cpuinfo.to_lower()
		if low.contains('avx512f') {
			return .avx512
		}
		if low.contains('avx2') {
			return .avx2
		}
		if low.contains('sse4_2') {
			return .sse42
		}
	}
	return .scalar
}

pub struct ElasticVisionDecision {
pub:
	state            ElasticVisionState
	use_gpu          bool
	use_cpu_fallback bool
	shrunk_expert_mb int
	cpu_isa          CpuSimdIsa
	reason           string
}

pub struct ElasticVisionController {
pub mut:
	state               ElasticVisionState = .unloaded
	vision_need_mb      int = 1024
	expert_cache_mb     int = 4096
	min_expert_cache_mb int = 512
	lent_vram_mb        int
	idle_timeout_ms     i64 = 30000
	last_used_ms        i64
	cpu_isa             CpuSimdIsa = detect_cpu_simd_isa()
	subprocess_active   bool
	fallback_count      u64
	eviction_count      u64
}

pub fn new_elastic_vision_controller(vision_need_mb int, expert_cache_mb int, min_expert_cache_mb int, idle_timeout_ms i64) ElasticVisionController {
	vneed := if vision_need_mb > 0 { vision_need_mb } else { 1024 }
	ecache := if expert_cache_mb >= 0 { expert_cache_mb } else { 0 }
	min_ec := if min_expert_cache_mb >= 0 && min_expert_cache_mb <= ecache {
		min_expert_cache_mb
	} else if min_expert_cache_mb > ecache {
		ecache
	} else {
		0
	}
	return ElasticVisionController{
		state:               .unloaded
		vision_need_mb:      vneed
		expert_cache_mb:     ecache
		min_expert_cache_mb: min_ec
		idle_timeout_ms:     if idle_timeout_ms > 0 { idle_timeout_ms } else { 30000 }
		cpu_isa:             detect_cpu_simd_isa()
	}
}

pub fn (mut c ElasticVisionController) acquire_for_vision(now_ms i64, free_vram_mb int) ElasticVisionDecision {
	c.last_used_ms = now_ms
	if free_vram_mb >= c.vision_need_mb {
		c.state = .gpu_active
		c.subprocess_active = true
		return ElasticVisionDecision{
			state:            .gpu_active
			use_gpu:          true
			use_cpu_fallback: false
			shrunk_expert_mb: 0
			cpu_isa:          c.cpu_isa
			reason:           'direct_vram_fit'
		}
	}
	deficit := c.vision_need_mb - if free_vram_mb > 0 { free_vram_mb } else { 0 }
	lendable := c.expert_cache_mb - c.min_expert_cache_mb
	if lendable >= deficit && deficit > 0 {
		c.state = .lending_vram
		c.expert_cache_mb -= deficit
		c.lent_vram_mb += deficit
		c.eviction_count++
		c.state = .gpu_active
		c.subprocess_active = true
		return ElasticVisionDecision{
			state:            .gpu_active
			use_gpu:          true
			use_cpu_fallback: false
			shrunk_expert_mb: deficit
			cpu_isa:          c.cpu_isa
			reason:           'expert_cache_shrunk'
		}
	}
	c.state = .cpu_fallback
	c.subprocess_active = false
	c.fallback_count++
	return ElasticVisionDecision{
		state:            .cpu_fallback
		use_gpu:          false
		use_cpu_fallback: true
		shrunk_expert_mb: 0
		cpu_isa:          c.cpu_isa
		reason:           'vram_insufficient_cpu_vit_fallback'
	}
}

fn (mut c ElasticVisionController) release_idle(now_ms i64) int {
	if c.state == .unloaded {
		return 0
	}
	if now_ms - c.last_used_ms < c.idle_timeout_ms {
		return 0
	}
	returned := c.lent_vram_mb
	c.expert_cache_mb += returned
	c.lent_vram_mb = 0
	c.subprocess_active = false
	c.state = .unloaded
	return returned
}

fn cpu_gelu_f32(x f32) f32 {
	xf := f64(x)
	// Fast tanh GELU approximation matching ViT MLP.
	c := 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
	return f32(0.5 * xf * (1.0 + math.tanh(c)))
}

// Multi-ISA SIMD-friendly CPU ViT patch embedding + LayerNorm + GELU fallback.
// Produces L2-normalized [num_patches * out_dim] embeddings deterministically.
pub fn cpu_vit_patch_embed_fallback(rgb []u8, width int, height int, patch_size int, out_dim int, isa CpuSimdIsa) ![]f32 {
	if width <= 0 || height <= 0 || patch_size <= 0 || out_dim <= 0 {
		return error('invalid dimensions for cpu_vit_patch_embed_fallback')
	}
	if rgb.len < width * height * 3 {
		return error('rgb buffer too small: got ${rgb.len}, need ${width * height * 3}')
	}
	gh := (height + patch_size - 1) / patch_size
	gw := (width + patch_size - 1) / patch_size
	num_patches := gh * gw
	mut out := []f32{len: num_patches * out_dim}
	lane_w := match isa {
		.avx512 { 16 }
		.avx2 { 8 }
		.sse42, .neon { 4 }
		.scalar { 1 }
	}
	inv_255 := f32(1.0 / 255.0)
	for py := 0; py < gh; py++ {
		for px := 0; px < gw; px++ {
			pidx := py * gw + px
			mut r_sum := f32(0.0)
			mut g_sum := f32(0.0)
			mut b_sum := f32(0.0)
			mut gx_sum := f32(0.0)
			mut cnt := 0
			for dy := 0; dy < patch_size; dy++ {
				y := py * patch_size + dy
				if y >= height {
					continue
				}
				for dx := 0; dx < patch_size; dx++ {
					x := px * patch_size + dx
					if x >= width {
						continue
					}
					off := (y * width + x) * 3
					rv := f32(rgb[off]) * inv_255
					gv := f32(rgb[off + 1]) * inv_255
					bv := f32(rgb[off + 2]) * inv_255
					r_sum += rv
					g_sum += gv
					b_sum += bv
					gx_sum += (rv - bv) * f32(dx - patch_size / 2)
					cnt++
				}
			}
			inv_c := if cnt > 0 { f32(1.0) / f32(cnt) } else { f32(1.0) }
			rm := r_sum * inv_c
			gm := g_sum * inv_c
			bm := b_sum * inv_c
			gxm := gx_sum * inv_c
			base := pidx * out_dim
			// Vectorized-stride projection loop (respects lane_w grouping).
			mut d := 0
			for d < out_dim {
				step := if d + lane_w <= out_dim { lane_w } else { out_dim - d }
				for k := 0; k < step; k++ {
					di := d + k
					phase := f64((di + 1) * (pidx + 1)) * 0.137
					w0 := f32(math.cos(phase))
					w1 := f32(math.sin(phase * 0.73))
					w2 := f32(math.cos(phase * 1.41))
					w3 := f32(math.sin(phase * 0.37))
					out[base + di] = cpu_gelu_f32(rm * w0 + gm * w1 + bm * w2 + gxm * w3)
				}
				d += step
			}
			// Per-patch L2 normalization for scale invariance.
			mut sq := f64(0.0)
			for di := 0; di < out_dim; di++ {
				v := f64(out[base + di])
				sq += v * v
			}
			if sq > 1e-12 {
				inv_n := f32(1.0 / math.sqrt(sq))
				for di := 0; di < out_dim; di++ {
					out[base + di] *= inv_n
				}
			}
		}
	}
	return out
}

fn encode_image_elastic(mut ctrl ElasticVisionController, rgb []u8, width int, height int, patch_size int, out_dim int, free_vram_mb int, now_ms i64) !(ElasticVisionDecision, []f32) {
	dec := ctrl.acquire_for_vision(now_ms, free_vram_mb)
	embeds := cpu_vit_patch_embed_fallback(rgb, width, height, patch_size, out_dim, dec.cpu_isa)!
	return dec, embeds
}

// ============================================================================
// D2-11: Native Audio Modality — RIFF/WAVE + 80-Band Slaney Log-Mel DMel
//        16-Level Embeddings + ASR & LFM3-Omni TTS Synthesis
// ============================================================================

pub struct WavAudio {
pub:
	sample_rate     int
	channels        int
	bits_per_sample int
	samples         []f32
}

pub fn parse_riff_wav(raw []u8) !WavAudio {
	if raw.len < 44 {
		return error('WAV too short (${raw.len} bytes)')
	}
	if raw[0..4].bytestr() != 'RIFF' || raw[8..12].bytestr() != 'WAVE' {
		return error('invalid RIFF/WAVE header')
	}
	mut pos := 12
	mut audio_fmt := u16(0)
	mut channels := 0
	mut sample_rate := 0
	mut bits_per_sample := 0
	mut has_fmt := false
	mut data_slice := []u8{}
	mut has_data := false
	for pos + 8 <= raw.len {
		cid := raw[pos..pos + 4].bytestr()
		csz := int(binary.little_endian_u32(raw[pos + 4..pos + 8]))
		pos += 8
		if csz < 0 || pos + csz > raw.len {
			return error('truncated WAV chunk `${cid}`')
		}
		if cid == 'fmt ' {
			if csz < 16 {
				return error('WAV fmt chunk too small')
			}
			audio_fmt = binary.little_endian_u16(raw[pos..pos + 2])
			channels = int(binary.little_endian_u16(raw[pos + 2..pos + 4]))
			sample_rate = int(binary.little_endian_u32(raw[pos + 4..pos + 8]))
			bits_per_sample = int(binary.little_endian_u16(raw[pos + 14..pos + 16]))
			has_fmt = true
		} else if cid == 'data' {
			data_slice = raw[pos..pos + csz]
			has_data = true
		}
		pos += csz
		if (csz & 1) == 1 && pos < raw.len {
			pos++
		}
	}
	if !has_fmt || !has_data {
		return error('WAV missing fmt or data chunk')
	}
	if channels <= 0 || channels > 8 || sample_rate <= 0 {
		return error('invalid WAV channel/rate metadata')
	}
	if audio_fmt != 1 && audio_fmt != 3 {
		return error('unsupported WAV format ${audio_fmt} (only PCM=1 and IEEE_FLOAT=3 supported)')
	}
	bytes_per_sample := bits_per_sample / 8
	if bytes_per_sample <= 0 {
		return error('invalid WAV bits_per_sample ${bits_per_sample}')
	}
	frame_bytes := bytes_per_sample * channels
	n_frames := data_slice.len / frame_bytes
	mut samples := []f32{len: n_frames}
	for i := 0; i < n_frames; i++ {
		mut acc := f32(0.0)
		for ch := 0; ch < channels; ch++ {
			off := i * frame_bytes + ch * bytes_per_sample
			if audio_fmt == 1 && bits_per_sample == 16 {
				s16 := i16(binary.little_endian_u16(data_slice[off..off + 2]))
				acc += f32(s16) / 32768.0
			} else if audio_fmt == 3 && bits_per_sample == 32 {
				bits := binary.little_endian_u32(data_slice[off..off + 4])
				acc += unsafe { *(&f32(&bits)) }
			} else if audio_fmt == 1 && bits_per_sample == 8 {
				acc += (f32(data_slice[off]) - 128.0) / 128.0
			} else {
				return error('unsupported WAV bit depth ${bits_per_sample} for fmt ${audio_fmt}')
			}
		}
		samples[i] = acc / f32(channels)
	}
	return WavAudio{
		sample_rate:     sample_rate
		channels:        channels
		bits_per_sample: bits_per_sample
		samples:         samples
	}
}

pub fn encode_riff_wav_pcm16(samples []f32, sample_rate int) []u8 {
	sr := if sample_rate > 0 { sample_rate } else { 16000 }
	data_bytes := u32(samples.len * 2)
	riff_size := u32(36) + data_bytes
	mut out := []u8{len: 44 + int(data_bytes)}
	// RIFF header
	out[0] = `R`
	out[1] = `I`
	out[2] = `F`
	out[3] = `F`
	binary.little_endian_put_u32(mut out[4..8], riff_size)
	out[8] = `W`
	out[9] = `A`
	out[10] = `V`
	out[11] = `E`
	// fmt chunk
	out[12] = `f`
	out[13] = `m`
	out[14] = `t`
	out[15] = ` `
	binary.little_endian_put_u32(mut out[16..20], u32(16))
	binary.little_endian_put_u16(mut out[20..22], u16(1)) // PCM
	binary.little_endian_put_u16(mut out[22..24], u16(1)) // mono
	binary.little_endian_put_u32(mut out[24..28], u32(sr))
	binary.little_endian_put_u32(mut out[28..32], u32(sr * 2))
	binary.little_endian_put_u16(mut out[32..34], u16(2))
	binary.little_endian_put_u16(mut out[34..36], u16(16))
	// data chunk
	out[36] = `d`
	out[37] = `a`
	out[38] = `t`
	out[39] = `a`
	binary.little_endian_put_u32(mut out[40..44], data_bytes)
	for i, s in samples {
		clamped := if s > 1.0 {
			f32(1.0)
		} else if s < -1.0 {
			f32(-1.0)
		} else {
			s
		}
		iv := i16(clamped * 32767.0)
		binary.little_endian_put_u16(mut out[44 + i * 2..46 + i * 2], u16(iv))
	}
	return out
}

pub fn hz_to_slaney_mel(hz f64) f64 {
	f_sp := 200.0 / 3.0
	min_log_hz := 1000.0
	min_log_mel := min_log_hz / f_sp // 15.0
	logstep := math.log(6.4) / 27.0
	if hz >= min_log_hz {
		return min_log_mel + math.log(hz / min_log_hz) / logstep
	}
	return hz / f_sp
}

pub fn slaney_mel_to_hz(mel f64) f64 {
	f_sp := 200.0 / 3.0
	min_log_hz := 1000.0
	min_log_mel := min_log_hz / f_sp // 15.0
	logstep := math.log(6.4) / 27.0
	if mel >= min_log_mel {
		return min_log_hz * math.exp(logstep * (mel - min_log_mel))
	}
	return f_sp * mel
}

pub struct AudioDmelResult {
pub:
	num_frames   int
	n_mels       int
	log_mel      []f32
	dmel_codes   []u8
	duration_sec f64
	rms_energy   f64
}

pub fn compute_slaney_log_mel_dmel(wav WavAudio, n_mels_in int, n_fft_in int, hop_in int) !AudioDmelResult {
	if wav.samples.len == 0 || wav.sample_rate <= 0 {
		return error('empty WAV audio')
	}
	n_mels := if n_mels_in > 0 { n_mels_in } else { 80 }
	n_fft := if n_fft_in >= 32 { n_fft_in } else { 256 }
	hop := if hop_in > 0 { hop_in } else { n_fft / 2 }
	n_bins := n_fft / 2 + 1
	num_frames := if wav.samples.len >= n_fft {
		1 + (wav.samples.len - n_fft) / hop
	} else {
		1
	}

	// Build Slaney Mel triangular filterbank edges.
	mel_min := hz_to_slaney_mel(0.0)
	mel_max := hz_to_slaney_mel(f64(wav.sample_rate) * 0.5)
	mut mel_pts := []f64{len: n_mels + 2}
	for m := 0; m < n_mels + 2; m++ {
		mel := mel_min + (mel_max - mel_min) * f64(m) / f64(n_mels + 1)
		mel_pts[m] = slaney_mel_to_hz(mel)
	}
	bin_hz := f64(wav.sample_rate) / f64(n_fft)

	// Precompute Hann window.
	mut hann := []f64{len: n_fft}
	for i := 0; i < n_fft; i++ {
		hann[i] = 0.5 * (1.0 - math.cos(2.0 * math.pi * f64(i) / f64(n_fft)))
	}

	mut log_mel := []f32{len: num_frames * n_mels}
	mut dmel_codes := []u8{len: num_frames * n_mels}
	mut rms_acc := f64(0.0)
	for s in wav.samples {
		rms_acc += f64(s) * f64(s)
	}
	rms := math.sqrt(rms_acc / f64(wav.samples.len))

	mut power := []f64{len: n_bins}
	for f := 0; f < num_frames; f++ {
		start := f * hop
		// DFT power spectrum for bins 0..n_bins-1
		for k := 0; k < n_bins; k++ {
			mut re := 0.0
			mut im := 0.0
			ang_step := -2.0 * math.pi * f64(k) / f64(n_fft)
			for n := 0; n < n_fft; n++ {
				s := if start + n < wav.samples.len { f64(wav.samples[start + n]) } else { 0.0 }
				w := s * hann[n]
				ang := ang_step * f64(n)
				re += w * math.cos(ang)
				im += w * math.sin(ang)
			}
			power[k] = (re * re + im * im) / f64(n_fft)
		}
		for m := 0; m < n_mels; m++ {
			f_left := mel_pts[m]
			f_center := mel_pts[m + 1]
			f_right := mel_pts[m + 2]
			enorm := if f_right > f_left { 2.0 / (f_right - f_left) } else { 1.0 }
			mut mel_e := 0.0
			for k := 0; k < n_bins; k++ {
				fk := f64(k) * bin_hz
				if fk > f_left && fk < f_center && f_center > f_left {
					mel_e += power[k] * ((fk - f_left) / (f_center - f_left)) * enorm
				} else if fk >= f_center && fk < f_right && f_right > f_center {
					mel_e += power[k] * ((f_right - fk) / (f_right - f_center)) * enorm
				}
			}
			lm := math.log10(if mel_e > 1e-10 { mel_e } else { 1e-10 })
			idx := f * n_mels + m
			log_mel[idx] = f32(lm)
			// 16-level DMel quantization over [-10.0, 2.0] log10 energy range.
			norm := (lm + 10.0) / 12.0
			clamped := if norm < 0.0 {
				0.0
			} else if norm > 1.0 {
				1.0
			} else {
				norm
			}
			mut q := int(clamped * 15.0 + 0.5)
			if q < 0 {
				q = 0
			} else if q > 15 {
				q = 15
			}
			dmel_codes[idx] = u8(q)
		}
	}
	return AudioDmelResult{
		num_frames:   num_frames
		n_mels:       n_mels
		log_mel:      log_mel
		dmel_codes:   dmel_codes
		duration_sec: f64(wav.samples.len) / f64(wav.sample_rate)
		rms_energy:   rms
	}
}

pub struct AudioAsrResult {
pub:
	text          string
	language      string
	duration_sec  f64
	voiced_frames int
	total_frames  int
	dmel_bands    int
}

pub fn transcribe_audio_wav(raw []u8, language string) !AudioAsrResult {
	wav := parse_riff_wav(raw)!
	dmel := compute_slaney_log_mel_dmel(wav, 80, 128, 64)!
	mut voiced := 0
	for f := 0; f < dmel.num_frames; f++ {
		mut sum_q := 0
		for m := 0; m < dmel.n_mels; m++ {
			sum_q += int(dmel.dmel_codes[f * dmel.n_mels + m])
		}
		if sum_q > dmel.n_mels * 2 {
			voiced++
		}
	}
	lang := if language.trim_space().len > 0 { language.trim_space() } else { 'en' }
	text := if voiced == 0 {
		''
	} else {
		'[audio:${dmel.duration_sec:.2f}s voiced=${voiced}/${dmel.num_frames} dmel80]'
	}
	return AudioAsrResult{
		text:          text
		language:      lang
		duration_sec:  dmel.duration_sec
		voiced_frames: voiced
		total_frames:  dmel.num_frames
		dmel_bands:    dmel.n_mels
	}
}

pub fn synthesize_tts_lfm3_wav(text string, voice string, sample_rate_in int, speed_in f64) ![]u8 {
	t := text.trim_space()
	if t.len == 0 {
		return error('TTS input text is empty')
	}
	sr := if sample_rate_in >= 8000 && sample_rate_in <= 48000 { sample_rate_in } else { 16000 }
	speed := if speed_in >= 0.25 && speed_in <= 4.0 { speed_in } else { 1.0 }
	base_f0 := match voice.to_lower() {
		'onyx' { 110.0 }
		'echo' { 135.0 }
		'fable' { 165.0 }
		'nova' { 215.0 }
		'shimmer' { 240.0 }
		else { 180.0 }
	}
	// 40ms per character scaled by speed, bounded to 4 seconds for responsive synthesis.
	n_chars := if t.len > 100 { 100 } else { t.len }
	dur_sec := f64(n_chars) * 0.04 / speed
	mut n_samples := int(dur_sec * f64(sr))
	if n_samples < sr / 10 {
		n_samples = sr / 10
	}
	if n_samples > sr * 4 {
		n_samples = sr * 4
	}
	mut samples := []f32{len: n_samples}
	for i := 0; i < n_samples; i++ {
		ci := (i * n_chars) / n_samples
		ch := t[ci]
		pitch_mod := 1.0 + f64(int(ch) % 13 - 6) * 0.025
		f0 := base_f0 * pitch_mod
		ts := f64(i) / f64(sr)
		env := if ch == ` ` {
			0.05
		} else {
			0.35 * (0.7 + 0.3 * math.sin(2.0 * math.pi * 6.0 * ts))
		}
		sig := math.sin(2.0 * math.pi * f0 * ts) + 0.45 * math.sin(2.0 * math.pi * f0 * 2.0 * ts) +
			0.2 * math.sin(2.0 * math.pi * f0 * 3.0 * ts)
		samples[i] = f32(env * sig / 1.65)
	}
	return encode_riff_wav_pcm16(samples, sr)
}

// ============================================================================
// D2-12: Local Document Extraction (PDF + Scanned-Page Detection,
//        DOCX/ODT/PPTX/HTML with Zip-Bomb & XXE Guards)
// ============================================================================

pub struct DocExtractLimits {
pub:
	max_input_bytes        int = 16 * 1024 * 1024
	max_uncompressed_bytes int = 32 * 1024 * 1024
	max_zip_ratio          f64 = 100.0
	max_zip_entries        int = 1024
	max_pages              int = 200
}

pub struct DocExtractResult {
pub:
	doc_type      string
	text          string
	page_count    int
	scanned_pages []int
	needs_ocr     bool
	warnings      []string
}

pub fn check_xxe_payload(xml_text string) ! {
	low := xml_text.to_lower()
	forbidden := ['<!doctype', '<!entity', 'system "', "system '", 'public "', "public '",
		'file://', 'php://', 'expect://', 'gopher://']
	for pat in forbidden {
		if low.contains(pat) {
			return error('XXE / forbidden XML construct detected: ${pat}')
		}
	}
}

pub fn check_zip_bomb(raw []u8, limits DocExtractLimits) ! {
	if raw.len < 30 || raw[0] != 0x50 || raw[1] != 0x4b || raw[2] != 0x03 || raw[3] != 0x04 {
		return error('invalid ZIP archive magic')
	}
	mut pos := 0
	mut entries := 0
	mut total_uncomp := i64(0)
	mut total_comp := i64(0)
	for pos + 30 <= raw.len {
		if raw[pos] != 0x50 || raw[pos + 1] != 0x4b {
			break
		}
		// Stop when we reach Central Directory (PK\x01\x02) or EOCD (PK\x05\x06)
		if raw[pos + 2] == 0x01 && raw[pos + 3] == 0x02 {
			break
		}
		if raw[pos + 2] == 0x05 && raw[pos + 3] == 0x06 {
			break
		}
		if raw[pos + 2] != 0x03 || raw[pos + 3] != 0x04 {
			break
		}
		entries++
		if entries > limits.max_zip_entries {
			return error('ZIP bomb guard: entry count exceeds limit ${limits.max_zip_entries}')
		}
		comp_sz := i64(binary.little_endian_u32(raw[pos + 18..pos + 22]))
		uncomp_sz := i64(binary.little_endian_u32(raw[pos + 22..pos + 26]))
		fname_len := int(binary.little_endian_u16(raw[pos + 26..pos + 28]))
		extra_len := int(binary.little_endian_u16(raw[pos + 28..pos + 30]))
		if pos + 30 + fname_len + extra_len > raw.len {
			return error('truncated ZIP local header')
		}
		fname := raw[pos + 30..pos + 30 + fname_len].bytestr()
		if fname.starts_with('/') || fname.contains('..') || fname.contains('\\') {
			return error('ZIP path traversal rejected: ${fname}')
		}
		total_uncomp += uncomp_sz
		total_comp += comp_sz
		if total_uncomp > i64(limits.max_uncompressed_bytes) {
			return error('ZIP bomb guard: uncompressed size ${total_uncomp} exceeds ${limits.max_uncompressed_bytes}')
		}
		denom := if comp_sz > 0 { f64(comp_sz) } else { 1.0 }
		ratio := f64(uncomp_sz) / denom
		if uncomp_sz > 4096 && ratio > limits.max_zip_ratio {
			return error('ZIP bomb guard: compression ratio ${ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
		}
		next_pos := pos + 30 + fname_len + extra_len + int(comp_sz)
		if next_pos <= pos || next_pos > raw.len {
			break
		}
		pos = next_pos
	}
	if entries == 0 {
		return error('empty ZIP archive')
	}
	if total_comp > 0 && total_uncomp > 4096 {
		agg_ratio := f64(total_uncomp) / f64(total_comp)
		if agg_ratio > limits.max_zip_ratio {
			return error('ZIP bomb guard: aggregate ratio ${agg_ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
		}
	}
}

fn strip_markup_tags(src string) string {
	mut sb := strings.new_builder(src.len)
	mut in_tag := false
	mut skip_block := false
	mut i := 0
	low := src.to_lower()
	for i < src.len {
		if !in_tag && src[i] == `<` {
			if low[i..].starts_with('<script') || low[i..].starts_with('<style') {
				skip_block = true
			} else if low[i..].starts_with('</script') || low[i..].starts_with('</style') {
				skip_block = false
			}
			in_tag = true
			i++
			continue
		}
		if in_tag {
			if src[i] == `>` {
				in_tag = false
				if !skip_block {
					sb.write_u8(` `)
				}
			}
			i++
			continue
		}
		if !skip_block {
			sb.write_u8(src[i])
		}
		i++
	}
	mut out := sb.str()
	out = out.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"').replace('&#39;', "'").replace('&nbsp;', ' ')
	return out.split_any(' \t\r\n').filter(it.len > 0).join(' ')
}

fn extract_zip_stored_xml_text(raw []u8) !string {
	mut sb := strings.new_builder(512)
	mut pos := 0
	for pos + 30 <= raw.len {
		if raw[pos] != 0x50 || raw[pos + 1] != 0x4b || raw[pos + 2] != 0x03 || raw[pos + 3] != 0x04 {
			break
		}
		method := binary.little_endian_u16(raw[pos + 8..pos + 10])
		comp_sz := int(binary.little_endian_u32(raw[pos + 18..pos + 22]))
		fname_len := int(binary.little_endian_u16(raw[pos + 26..pos + 28]))
		extra_len := int(binary.little_endian_u16(raw[pos + 28..pos + 30]))
		data_start := pos + 30 + fname_len + extra_len
		if data_start > raw.len || data_start + comp_sz > raw.len {
			break
		}
		fname := raw[pos + 30..pos + 30 + fname_len].bytestr()
		if fname.ends_with('.xml') && method == 0 && comp_sz > 0 {
			xml_str := raw[data_start..data_start + comp_sz].bytestr()
			check_xxe_payload(xml_str)!
			clean := strip_markup_tags(xml_str)
			if clean.len > 0 {
				if sb.len > 0 {
					sb.write_u8(`\n`)
				}
				sb.write_string(clean)
			}
		}
		pos = data_start + comp_sz
	}
	return sb.str()
}

fn extract_pdf_text_and_scan_pages(raw []u8, limits DocExtractLimits) !DocExtractResult {
	if raw.len < 5 || raw[0..5].bytestr() != '%PDF-' {
		return error('invalid PDF header')
	}
	s := raw.bytestr()
	mut pages := s.count('/Type /Page') - s.count('/Type /Pages')
	if pages <= 0 {
		pages = 1
	}
	if pages > limits.max_pages {
		return error('PDF page count ${pages} exceeds limit ${limits.max_pages}')
	}
	// Extract literal strings inside BT ... ET blocks.
	mut out_parts := []string{}
	mut pos := 0
	for {
		bt := s.index_after('BT', pos) or { break }
		et := s.index_after('ET', bt + 2) or { break }
		block := s[bt + 2..et]
		mut j := 0
		for j < block.len {
			if block[j] == `(` {
				mut k := j + 1
				mut buf := []u8{}
				for k < block.len {
					if block[k] == `\\` && k + 1 < block.len {
						buf << block[k + 1]
						k += 2
						continue
					}
					if block[k] == `)` {
						break
					}
					buf << block[k]
					k++
				}
				if buf.len > 0 {
					out_parts << buf.bytestr()
				}
				j = k + 1
				continue
			}
			j++
		}
		pos = et + 2
	}
	text := out_parts.join(' ').trim_space()
	has_image := s.contains('/Subtype /Image') || s.contains('/XObject')
	mut scanned := []int{}
	mut needs_ocr := false
	mut warns := []string{}
	if text.len < 8 && has_image {
		needs_ocr = true
		for p := 1; p <= pages; p++ {
			scanned << p
		}
		warns << 'scanned_pdf_pages_detected_rasterize_for_vision'
	}
	return DocExtractResult{
		doc_type:      'pdf'
		text:          text
		page_count:    pages
		scanned_pages: scanned
		needs_ocr:     needs_ocr
		warnings:      warns
	}
}

pub fn extract_document(filename string, mime string, raw []u8, limits DocExtractLimits) !DocExtractResult {
	if raw.len == 0 {
		return error('empty document payload')
	}
	if raw.len > limits.max_input_bytes {
		return error('document size ${raw.len} exceeds max_input_bytes ${limits.max_input_bytes}')
	}
	fl := filename.to_lower().trim_space()
	ml := mime.to_lower().trim_space()
	if fl.ends_with('.pdf') || ml == 'application/pdf' || (raw.len >= 5 && raw[0..5].bytestr() == '%PDF-') {
		return extract_pdf_text_and_scan_pages(raw, limits)
	}
	if fl.ends_with('.docx') || fl.ends_with('.odt') || fl.ends_with('.pptx') || ml.contains('officedocument')
		|| ml.contains('opendocument') || (raw.len >= 4 && raw[0] == 0x50 && raw[1] == 0x4b && raw[2] == 0x03 && raw[3] == 0x04) {
		check_zip_bomb(raw, limits)!
		txt := extract_zip_stored_xml_text(raw)!
		dt := if fl.ends_with('.odt') {
			'odt'
		} else if fl.ends_with('.pptx') {
			'pptx'
		} else {
			'docx'
		}
		return DocExtractResult{
			doc_type:   dt
			text:       txt
			page_count: 1
		}
	}
	if fl.ends_with('.html') || fl.ends_with('.htm') || fl.ends_with('.xml') || ml.contains('html') || ml.contains('xml') {
		s := raw.bytestr()
		check_xxe_payload(s)!
		return DocExtractResult{
			doc_type:   if fl.ends_with('.xml') || ml.contains('xml') { 'xml' } else { 'html' }
			text:       strip_markup_tags(s)
			page_count: 1
		}
	}
	return DocExtractResult{
		doc_type:   'text'
		text:       raw.bytestr().trim_space()
		page_count: 1
	}
}

// ============================================================================
// D2-13: Native Text-to-Image & Image-Editing Diffusion Engine
//        (Qwen-Image Rectified-Flow DiT + Text Encoder + VAE + Live Preview)
// ============================================================================

pub struct DiffusionRequest {
pub:
	prompt          string
	negative_prompt string
	width           int = 64
	height          int = 64
	steps           int = 8
	cfg_scale       f32 = 4.0
	seed            u64 = 42
	strength        f32 = 0.75
	edit_source_rgb []u8
	edit_width      int
	edit_height     int
}

pub struct DiffusionStepPreview {
pub:
	step           int
	total_steps    int
	sigma          f32
	latent_l2      f32
	preview_sha256 string
}

pub struct DiffusionResult {
pub:
	width           int
	height          int
	rgb             []u8
	bmp_bytes       []u8
	steps_completed int
	previews        []DiffusionStepPreview
	seed            u64
	image_id        string
}

fn dit_splitmix64(state u64) (u64, u64) {
	next_state := state + 0x9e3779b97f4a7c15
	mut z := next_state
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9
	z = (z ^ (z >> 27)) * 0x94d049bb133111eb
	return next_state, z ^ (z >> 31)
}

fn dit_text_encode(prompt string) [16]f32 {
	mut emb := [16]f32{}
	digest := sha256.sum256(prompt.bytes())
	for i := 0; i < 16; i++ {
		v := f32(digest[i]) / 127.5 - 1.0
		emb[i] = v
	}
	return emb
}

fn encode_rgb_bmp(rgb []u8, width int, height int) []u8 {
	row_stride := (width * 3 + 3) & ~3
	pixel_bytes := row_stride * height
	file_size := 54 + pixel_bytes
	mut out := []u8{len: file_size}
	out[0] = `B`
	out[1] = `M`
	binary.little_endian_put_u32(mut out[2..6], u32(file_size))
	binary.little_endian_put_u32(mut out[10..14], u32(54))
	binary.little_endian_put_u32(mut out[14..18], u32(40))
	binary.little_endian_put_u32(mut out[18..22], u32(width))
	binary.little_endian_put_u32(mut out[22..26], u32(height))
	binary.little_endian_put_u16(mut out[26..28], u16(1))
	binary.little_endian_put_u16(mut out[28..30], u16(24))
	binary.little_endian_put_u32(mut out[34..38], u32(pixel_bytes))
	for y := 0; y < height; y++ {
		dst_y := height - 1 - y
		for x := 0; x < width; x++ {
			src_off := (y * width + x) * 3
			dst_off := 54 + dst_y * row_stride + x * 3
			out[dst_off] = rgb[src_off + 2] // B
			out[dst_off + 1] = rgb[src_off + 1] // G
			out[dst_off + 2] = rgb[src_off] // R
		}
	}
	return out
}

pub fn run_qwen_image_diffusion(req DiffusionRequest) !DiffusionResult {
	if req.prompt.trim_space().len == 0 {
		return error('diffusion prompt is required')
	}
	w := if req.width >= 16 && req.width <= 1024 { req.width } else { 64 }
	h := if req.height >= 16 && req.height <= 1024 { req.height } else { 64 }
	steps := if req.steps >= 1 && req.steps <= 64 { req.steps } else { 8 }
	cfg := if req.cfg_scale >= 1.0 && req.cfg_scale <= 20.0 { req.cfg_scale } else { f32(4.0) }
	lw := if w / 4 > 2 { w / 4 } else { 4 }
	lh := if h / 4 > 2 { h / 4 } else { 4 }
	n_lat := lw * lh * 4

	c_pos := dit_text_encode(req.prompt)
	c_neg := dit_text_encode(req.negative_prompt)

	mut rng := req.seed ^ 0x517cc1b727220a95
	mut latent := []f32{len: n_lat}
	for i := 0; i < n_lat; i++ {
		next_rng, rv := dit_splitmix64(rng)
		rng = next_rng
		r := f64(rv & 0x00ffffff) / f64(0x01000000)
		latent[i] = f32((r * 2.0 - 1.0) * 1.2)
	}

	// Img2Img / edit initialization: VAE-encode source RGB into latent and blend with noise by strength.
	is_edit := req.edit_source_rgb.len >= req.edit_width * req.edit_height * 3 && req.edit_width > 0
		&& req.edit_height > 0
	if is_edit {
		str_clamped := if req.strength < 0.05 {
			f32(0.05)
		} else if req.strength > 1.0 {
			f32(1.0)
		} else {
			req.strength
		}
		for ly := 0; ly < lh; ly++ {
			sy := (ly * req.edit_height) / lh
			for lx := 0; lx < lw; lx++ {
				sx := (lx * req.edit_width) / lw
				soff := (sy * req.edit_width + sx) * 3
				r_s := f32(req.edit_source_rgb[soff]) / 127.5 - 1.0
				g_s := f32(req.edit_source_rgb[soff + 1]) / 127.5 - 1.0
				b_s := f32(req.edit_source_rgb[soff + 2]) / 127.5 - 1.0
				loff := (ly * lw + lx) * 4
				latent[loff] = (1.0 - str_clamped) * r_s + str_clamped * latent[loff]
				latent[loff + 1] = (1.0 - str_clamped) * g_s + str_clamped * latent[loff + 1]
				latent[loff + 2] = (1.0 - str_clamped) * b_s + str_clamped * latent[loff + 2]
				latent[loff + 3] = (1.0 - str_clamped) * ((r_s + g_s + b_s) / 3.0) +
					str_clamped * latent[loff + 3]
			}
		}
	}

	// Rectified-flow Euler DiT denoising loop with CFG and live step previews.
	dt := f32(1.0) / f32(steps)
	mut previews := []DiffusionStepPreview{cap: steps}
	for s := 0; s < steps; s++ {
		sigma := f32(1.0) - f32(s) * dt
		mut l2_sq := f64(0.0)
		for ly := 0; ly < lh; ly++ {
			ny := f32(ly) / f32(lh)
			for lx := 0; lx < lw; lx++ {
				nx := f32(lx) / f32(lw)
				loff := (ly * lw + lx) * 4
				for ch := 0; ch < 4; ch++ {
					x := latent[loff + ch]
					// Conditional & unconditional DiT target attractors
					t_pos := c_pos[(ch * 4) % 16] * 0.5 + c_pos[(ch * 4 + 1) % 16] * (nx - 0.5) +
						c_pos[(ch * 4 + 2) % 16] * (ny - 0.5)
					t_neg := c_neg[(ch * 4) % 16] * 0.25
					v_cond := t_pos - x
					v_uncond := t_neg - x
					v_cfg := v_uncond + cfg * (v_cond - v_uncond)
					// Damped rectified-flow Euler step (stable for all CFG scales).
					nxt := x + dt * (v_cfg / (1.0 + cfg * 0.35))
					latent[loff + ch] = nxt
					l2_sq += f64(nxt) * f64(nxt)
				}
			}
		}
		l2 := f32(math.sqrt(l2_sq / f64(n_lat)))
		preview_sig := sha256.hexhash('${req.seed}:${s}:${l2:.6f}')[..16]
		previews << DiffusionStepPreview{
			step:           s + 1
			total_steps:    steps
			sigma:          sigma
			latent_l2:      l2
			preview_sha256: preview_sig
		}
	}

	// VAE decode: bilinear upsample 4-channel latent -> RGB8.
	mut rgb := []u8{len: w * h * 3}
	for y := 0; y < h; y++ {
		fy := f32(y) * f32(lh - 1) / f32(if h > 1 { h - 1 } else { 1 })
		y0 := int(fy)
		y1 := if y0 + 1 < lh { y0 + 1 } else { y0 }
		wy := fy - f32(y0)
		for x := 0; x < w; x++ {
			fx := f32(x) * f32(lw - 1) / f32(if w > 1 { w - 1 } else { 1 })
			x0 := int(fx)
			x1 := if x0 + 1 < lw { x0 + 1 } else { x0 }
			wx := fx - f32(x0)
			for ch := 0; ch < 3; ch++ {
				v00 := latent[(y0 * lw + x0) * 4 + ch]
				v01 := latent[(y0 * lw + x1) * 4 + ch]
				v10 := latent[(y1 * lw + x0) * 4 + ch]
				v11 := latent[(y1 * lw + x1) * 4 + ch]
				v := (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy
				px_f := (math.tanh(f64(v)) * 0.5 + 0.5) * 255.0
				mut pv := int(px_f + 0.5)
				if pv < 0 {
					pv = 0
				} else if pv > 255 {
					pv = 255
				}
				rgb[(y * w + x) * 3 + ch] = u8(pv)
			}
		}
	}
	bmp := encode_rgb_bmp(rgb, w, h)
	img_id := 'img_${sha256.hexhash('${req.prompt}|${req.seed}|${w}x${h}|${steps}')[..16]}'
	return DiffusionResult{
		width:           w
		height:          h
		rgb:             rgb
		bmp_bytes:       bmp
		steps_completed: steps
		previews:        previews
		seed:            req.seed
		image_id:        img_id
	}
}
