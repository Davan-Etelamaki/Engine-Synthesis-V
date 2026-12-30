module multimodal

import compress.deflate
import contracts
import encoding.binary
import math
import os
import strings
import time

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
	vision_need_mb      int                = 1024
	expert_cache_mb     int                = 4096
	min_expert_cache_mb int                = 512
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

const wav_max_input_bytes = 16 * 1024 * 1024
const wav_max_output_bytes = 16 * 1024 * 1024
const wav_max_transcript_bytes = 256 * 1024
const wav_max_channels = 8
const wav_max_sample_rate = 192000
const wav_max_samples = 8 * 1024 * 1024
const wav_max_duration_seconds = 120.0
const slaney_max_n_mels = 128
const slaney_max_fft = 4096
const slaney_min_fft = 32
const slaney_max_frames = 1024
const slaney_analysis_timeout_ms = 2000

pub fn audio_max_upload_bytes() int {
	return wav_max_input_bytes
}

pub fn parse_riff_wav(raw []u8) !WavAudio {
	if raw.len > wav_max_input_bytes {
		return error('WAV input exceeds byte limit')
	}
	if raw.len < 44 {
		return error('WAV too short (${raw.len} bytes)')
	}
	if raw[0..4].bytestr() != 'RIFF' || raw[8..12].bytestr() != 'WAVE' {
		return error('invalid RIFF/WAVE header')
	}
	mut pos := u64(12)
	mut audio_fmt := u16(0)
	mut channels := 0
	mut sample_rate := 0
	mut bits_per_sample := 0
	mut has_fmt := false
	mut data_slice := []u8{}
	mut has_data := false
	raw_len := u64(raw.len)
	for pos + 8 <= raw_len {
		cid := raw[int(pos)..int(pos + 4)].bytestr()
		csz := u64(binary.little_endian_u32(raw[int(pos + 4)..int(pos + 8)]))
		pos += 8
		if csz > raw_len - pos {
			return error('truncated WAV chunk `${cid}`')
		}
		if cid == 'fmt ' {
			if csz < 16 {
				return error('WAV fmt chunk too small')
			}
			audio_fmt = binary.little_endian_u16(raw[int(pos)..int(pos + 2)])
			channels = int(binary.little_endian_u16(raw[int(pos + 2)..int(pos + 4)]))
			sample_rate = int(binary.little_endian_u32(raw[int(pos + 4)..int(pos + 8)]))
			bits_per_sample = int(binary.little_endian_u16(raw[int(pos + 14)..int(pos + 16)]))
			has_fmt = true
		} else if cid == 'data' {
			data_slice = raw[int(pos)..int(pos + csz)]
			has_data = true
		}
		pos += csz
		if (csz & 1) == 1 && pos < raw_len {
			pos++
		}
	}
	if !has_fmt || !has_data {
		return error('WAV missing fmt or data chunk')
	}
	if channels <= 0 || channels > wav_max_channels || sample_rate <= 0
		|| sample_rate > wav_max_sample_rate {
		return error('invalid WAV channel/rate metadata')
	}
	if audio_fmt != 1 && audio_fmt != 3 {
		return error('unsupported WAV format ${audio_fmt} (only PCM=1 and IEEE_FLOAT=3 supported)')
	}
	pcm_ok := audio_fmt == 1 && (bits_per_sample == 8 || bits_per_sample == 16)
	float_ok := audio_fmt == 3 && bits_per_sample == 32
	if !pcm_ok && !float_ok {
		return error('unsupported WAV bit depth ${bits_per_sample} for format ${audio_fmt}')
	}
	bytes_per_sample := bits_per_sample / 8
	if bytes_per_sample <= 0 || bytes_per_sample > 4 {
		return error('invalid WAV bits_per_sample ${bits_per_sample}')
	}
	frame_bytes := bytes_per_sample * channels
	n_frames := data_slice.len / frame_bytes
	if n_frames > wav_max_samples {
		return error('WAV sample count exceeds limit')
	}
	if f64(n_frames) / f64(sample_rate) > wav_max_duration_seconds {
		return error('WAV duration exceeds limit')
	}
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
				sample := math.f32_from_bits(bits)
				if math.is_nan(f64(sample)) || math.is_inf(f64(sample), 0) {
					return error('WAV IEEE float sample at frame ${i} ch ${ch} is non-finite')
				}
				acc += sample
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

fn fft_power_spectrum(windowed []f64, n_fft int, n_bins int) []f64 {
	mut re := []f64{len: n_fft}
	mut im := []f64{len: n_fft}
	for i := 0; i < n_fft; i++ {
		re[i] = windowed[i]
	}
	// Bit-reversal permutation.
	mut j := 0
	for i := 1; i < n_fft; i++ {
		mut bit := n_fft >> 1
		for j & bit != 0 {
			j ^= bit
			bit >>= 1
		}
		j ^= bit
		if i < j {
			tmp := re[i]
			re[i] = re[j]
			re[j] = tmp
			tmpi := im[i]
			im[i] = im[j]
			im[j] = tmpi
		}
	}
	// Iterative radix-2 Cooley-Tukey butterflies.
	mut length := 2
	for length <= n_fft {
		ang := -2.0 * math.pi / f64(length)
		wlen_re := math.cos(ang)
		wlen_im := math.sin(ang)
		half := length >> 1
		for i := 0; i < n_fft; i += length {
			mut w_re := 1.0
			mut w_im := 0.0
			for k := 0; k < half; k++ {
				u_re := re[i + k]
				u_im := im[i + k]
				v_re := re[i + k + half] * w_re - im[i + k + half] * w_im
				v_im := re[i + k + half] * w_im + im[i + k + half] * w_re
				re[i + k] = u_re + v_re
				im[i + k] = u_im + v_im
				re[i + k + half] = u_re - v_re
				im[i + k + half] = u_im - v_im
				nw_re := w_re * wlen_re - w_im * wlen_im
				nw_im := w_re * wlen_im + w_im * wlen_re
				w_re = nw_re
				w_im = nw_im
			}
		}
		length <<= 1
	}
	mut power := []f64{len: n_bins}
	for k := 0; k < n_bins; k++ {
		power[k] = (re[k] * re[k] + im[k] * im[k]) / f64(n_fft)
	}
	return power
}

// compute_slaney_log_mel_dmel computes bounded 80-band Slaney log-mel features.
// n_fft must be a power of two in [32, 4096]; analysis is capped at
// slaney_max_frames frames with a hard wall-clock timeout.
pub fn compute_slaney_log_mel_dmel(wav WavAudio, n_mels_in int, n_fft_in int, hop_in int) !AudioDmelResult {
	if wav.samples.len == 0 || wav.sample_rate <= 0 {
		return error('empty WAV audio')
	}
	n_mels := if n_mels_in > 0 { n_mels_in } else { 80 }
	if n_mels > slaney_max_n_mels {
		return error('WAV mel band count exceeds limit')
	}
	n_fft := if n_fft_in > 0 { n_fft_in } else { 256 }
	if n_fft < slaney_min_fft || n_fft > slaney_max_fft || (n_fft & (n_fft - 1)) != 0 {
		return error('WAV mel n_fft must be a power of two within bounds')
	}
	hop := if hop_in > 0 { hop_in } else { n_fft / 2 }
	if hop <= 0 {
		return error('WAV mel hop must be positive')
	}
	n_bins := n_fft / 2 + 1
	total_frames := if wav.samples.len >= n_fft {
		1 + (wav.samples.len - n_fft) / hop
	} else {
		1
	}
	num_frames := if total_frames > slaney_max_frames { slaney_max_frames } else { total_frames }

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

	started := time.now()
	mut frame_buf := []f64{len: n_fft}
	for f := 0; f < num_frames; f++ {
		if f % 16 == 0 && (time.now() - started).milliseconds() > i64(slaney_analysis_timeout_ms) {
			return error('WAV mel analysis timed out')
		}
		start := f * hop
		for n := 0; n < n_fft; n++ {
			s := if start + n < wav.samples.len { f64(wav.samples[start + n]) } else { 0.0 }
			frame_buf[n] = s * hann[n]
		}
		power := fft_power_spectrum(frame_buf, n_fft, n_bins)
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
	text         string
	language     string
	duration_sec f64
	// sample_rate is the original upload WAV rate; ASR always transcribes the
	// canonical mono 16 kHz PCM and mel_frames/mel_rms are computed from that
	// same canonical PCM.
	sample_rate   int
	voiced_frames int
	total_frames  int
	mel_frames    int
	mel_rms       f64
}

pub fn transcribe_audio_wav(raw []u8, language string) !AudioAsrResult {
	return transcribe_audio_wav_with_options(raw, language, false)
}

// transcribe_audio_wav_with_options transcribes a WAV upload. When include_mel
// is true it additionally returns bounded Slaney log-mel diagnostics computed
// from the canonical mono 16 kHz PCM actually fed to the ASR backend.
pub fn transcribe_audio_wav_with_options(raw []u8, language string, include_mel bool) !AudioAsrResult {
	configured := configure_asr_backend_from_env()!
	if !configured {
		return error('unsupported: audio transcription (ASR) model backend is not loaded')
	}
	backend := current_asr_backend()
	if backend.kind == .unloaded {
		return error('unsupported: audio transcription (ASR) model backend is not loaded')
	}
	if raw.len == 0 || raw.len > wav_max_input_bytes {
		return error('WAV input size out of bounds')
	}
	wav := parse_riff_wav(raw)!
	if wav.samples.len == 0 {
		return error('WAV audio contains no samples')
	}
	total_frames := if wav.samples.len >= 256 { 1 + (wav.samples.len - 256) / 128 } else { 1 }
	duration_sec := f64(wav.samples.len) / f64(wav.sample_rate)
	voiced_frames := audio_voiced_frame_count(wav.samples, 256, 128)
	return transcribe_with_whisper_backend(backend, raw, language, duration_sec, voiced_frames, total_frames, wav.sample_rate, include_mel)
}

pub fn synthesize_tts_lfm3_wav(text string, voice string, sample_rate_in int, speed_in f64) ![]u8 {
	t := validate_tts_text(text)!
	configure_tts_backend_from_env()!
	backend := current_tts_backend()
	if backend.kind == .unloaded {
		return error('unsupported: TTS synthesis model backend is not loaded')
	}
	sample_rate := validate_tts_sample_rate(sample_rate_in)!
	speed := validate_tts_speed(speed_in)!
	mut samples := []f32{}
	if backend.kind == .espeak_ng {
		samples = synthesize_espeak_tts(backend, t, voice, sample_rate, speed)!
	} else if backend.kind == .lfm3_omni {
		samples = synthesize_lfm3_omni_tts(backend, t, voice, sample_rate, speed)!
	} else {
		return error('unsupported: TTS synthesis model backend is not loaded')
	}
	if samples.len == 0 {
		return error('TTS backend returned no PCM samples')
	}
	return encode_riff_wav_pcm16(samples, sample_rate)
}

// ============================================================================
// D2-12: Local Document Extraction (PDF + Scanned-Page Detection,
//        DOCX/ODT/PPTX/HTML with Zip-Bomb & XXE Guards)
// ============================================================================

pub type DocExtractLimits = contracts.DocExtractLimits

pub struct DocExtractResult {
pub:
	doc_type      string
	text          string
	page_count    int
	scanned_pages []int
	needs_ocr     bool
	warnings      []string
}

struct ZipCdEntry {
	fname     string
	method    u16
	flags     u16
	comp_sz   u64
	uncomp_sz u64
	lh_offset u64
}

fn decode_xml_text_utf16_aware(xml_text string) string {
	b := xml_text.bytes()
	if b.len < 2 {
		return xml_text
	}
	mut is_le := false
	mut is_be := false
	mut start := 0
	if b[0] == 0xFF && b[1] == 0xFE {
		is_le = true
		start = 2
	} else if b[0] == 0xFE && b[1] == 0xFF {
		is_be = true
		start = 2
	} else if b.len >= 4 {
		// Detect BOM-less UTF-16LE/BE XML header (e.g. '<\0?\0' or '\0<\0?').
		if b[0] != 0 && b[1] == 0 && b[2] != 0 && b[3] == 0 {
			is_le = true
		} else if b[0] == 0 && b[1] != 0 && b[2] == 0 && b[3] != 0 {
			is_be = true
		}
	}
	if !is_le && !is_be {
		return xml_text
	}
	mut sb := strings.new_builder(b.len / 2)
	mut i := start
	for i + 1 < b.len {
		cu := if is_le {
			u16(b[i]) | (u16(b[i + 1]) << 8)
		} else {
			(u16(b[i]) << 8) | u16(b[i + 1])
		}
		if cu < 0x80 {
			sb.write_u8(u8(cu))
		} else if cu < 0x800 {
			sb.write_u8(u8(0xC0 | (cu >> 6)))
			sb.write_u8(u8(0x80 | (cu & 0x3F)))
		} else {
			sb.write_u8(u8(0xE0 | (cu >> 12)))
			sb.write_u8(u8(0x80 | ((cu >> 6) & 0x3F)))
			sb.write_u8(u8(0x80 | (cu & 0x3F)))
		}
		i += 2
	}
	return sb.str()
}

fn is_xml_ws(ch u8) bool {
	return ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n`
}

fn is_xml_name_start(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_` || ch == `:`
}

fn is_xml_name_char(ch u8) bool {
	return is_xml_name_start(ch) || (ch >= `0` && ch <= `9`) || ch == `-` || ch == `.`
}

pub fn check_xxe_payload(xml_text string) ! {
	norm := decode_xml_text_utf16_aware(xml_text)
	low := norm.to_lower()
	// Check forbidden external URI schemes anywhere (case-insensitive, including inside attributes).
	schemes := ['file://', 'php://', 'expect://', 'gopher://']
	for sch in schemes {
		if low.contains(sch) {
			return error('XXE / forbidden XML construct detected: ${sch}')
		}
	}
	// Tokenized XML declaration / DTD / ENTITY / SYSTEM / PUBLIC / parameter-entity scanner.
	n := low.len
	mut i := 0
	for i < n {
		if low[i] != `<` {
			i++
			continue
		}
		// Skip XML comments <!-- ... -->
		if i + 4 <= n && low[i..i + 4] == '<!--' {
			if end_c := low.index_after('-->', i + 4) {
				i = end_c + 3
				continue
			}
			i += 4
			continue
		}
		// Skip CDATA sections <![CDATA[ ... ]]>
		if i + 9 <= n && low[i..i + 9] == '<![cdata[' {
			if end_cd := low.index_after(']]>', i + 9) {
				i = end_cd + 3
				continue
			}
			i += 9
			continue
		}
		mut j := i + 1
		for j < n && is_xml_ws(low[j]) {
			j++
		}
		if j < n && low[j] == `!` {
			j++
			for j < n && is_xml_ws(low[j]) {
				j++
			}
			kw_start := j
			for j < n && low[j] >= `a` && low[j] <= `z` {
				j++
			}
			kw := low[kw_start..j]
			if kw == 'doctype' || kw == 'entity' {
				return error('XXE / forbidden XML construct detected: <!${kw}')
			}
			// Scan declaration body for SYSTEM / PUBLIC keywords or parameter entities (%name;)
			mut k := j
			for k < n && low[k] != `>` {
				if low[k] == `%` && k + 1 < n && is_xml_name_start(low[k + 1]) {
					return error('XXE / forbidden XML construct detected: parameter entity')
				}
				if (k == j || is_xml_ws(low[k - 1]) || low[k - 1] == `[`) && is_xml_name_start(low[k]) {
					ts := k
					for k < n && is_xml_name_char(low[k]) {
						k++
					}
					tok := low[ts..k]
					if tok == 'system' || tok == 'public' {
						return error('XXE / forbidden XML construct detected: ${tok}')
					}
					continue
				}
				k++
			}
		}
		i++
	}
	// Secondary check for standalone SYSTEM/PUBLIC external IDs with arbitrary whitespace before quote.
	for kw in ['system', 'public'] {
		mut pos := 0
		for {
			idx := low.index_after(kw, pos) or { break }
			prev_ok := idx == 0 || is_xml_ws(low[idx - 1]) || low[idx - 1] == `[` || low[idx - 1] == `<`
			mut after := idx + kw.len
			if prev_ok && after < n && is_xml_ws(low[after]) {
				for after < n && is_xml_ws(low[after]) {
					after++
				}
				if after < n && (low[after] == `"` || low[after] == `'`) {
					return error('XXE / forbidden XML construct detected: ${kw}')
				}
			}
			pos = idx + kw.len
		}
	}
}

fn parse_zip_central_directory(raw []u8, limits DocExtractLimits) !([]ZipCdEntry, bool) {
	if raw.len < 22 {
		return []ZipCdEntry{}, false
	}
	min_off := if raw.len > 65557 { raw.len - 65557 } else { 0 }
	mut eocd := -1
	for i := raw.len - 22; i >= min_off; i-- {
		if raw[i] == 0x50 && raw[i + 1] == 0x4b && raw[i + 2] == 0x05 && raw[i + 3] == 0x06 {
			eocd = i
			break
		}
	}
	if eocd < 0 {
		return []ZipCdEntry{}, false
	}
	cd_size := u64(binary.little_endian_u32(raw[eocd + 12..eocd + 16]))
	cd_off := u64(binary.little_endian_u32(raw[eocd + 16..eocd + 20]))
	raw_len := u64(raw.len)
	if cd_off > raw_len || cd_size > raw_len - cd_off {
		return error('ZIP Central Directory out of bounds')
	}
	mut entries := []ZipCdEntry{}
	mut pos := cd_off
	cd_end := cd_off + cd_size
	for pos + 46 <= cd_end {
		p := int(pos)
		if raw[p] != 0x50 || raw[p + 1] != 0x4b || raw[p + 2] != 0x01 || raw[p + 3] != 0x02 {
			break
		}
		if entries.len >= limits.max_zip_entries {
			return error('ZIP bomb guard: entry count exceeds limit ${limits.max_zip_entries}')
		}
		flags := binary.little_endian_u16(raw[p + 8..p + 10])
		method := binary.little_endian_u16(raw[p + 10..p + 12])
		comp_sz := u64(binary.little_endian_u32(raw[p + 20..p + 24]))
		uncomp_sz := u64(binary.little_endian_u32(raw[p + 24..p + 28]))
		fname_len := u64(binary.little_endian_u16(raw[p + 28..p + 30]))
		extra_len := u64(binary.little_endian_u16(raw[p + 30..p + 32]))
		comment_len := u64(binary.little_endian_u16(raw[p + 32..p + 34]))
		lh_off := u64(binary.little_endian_u32(raw[p + 42..p + 46]))
		next_pos := pos + 46 + fname_len + extra_len + comment_len
		if next_pos < pos || next_pos > raw_len {
			return error('truncated ZIP Central Directory header')
		}
		fname := raw[p + 46..int(pos + 46 + fname_len)].bytestr()
		if fname.starts_with('/') || fname.contains('..') || fname.contains('\\') {
			return error('ZIP path traversal rejected: ${fname}')
		}
		entries << ZipCdEntry{
			fname:     fname
			method:    method
			flags:     flags
			comp_sz:   comp_sz
			uncomp_sz: uncomp_sz
			lh_offset: lh_off
		}
		pos = next_pos
	}
	return entries, entries.len > 0
}

fn validate_zip_entry_sizes(comp_sz u64, uncomp_sz u64, total_comp u64, total_uncomp u64, limits DocExtractLimits) !(u64, u64) {
	new_uncomp := total_uncomp + uncomp_sz
	new_comp := total_comp + comp_sz
	if new_uncomp > u64(limits.max_uncompressed_bytes) {
		return error('ZIP bomb guard: uncompressed size ${new_uncomp} exceeds ${limits.max_uncompressed_bytes}')
	}
	denom := if comp_sz > 0 { f64(comp_sz) } else { 1.0 }
	ratio := f64(uncomp_sz) / denom
	if uncomp_sz > 4096 && ratio > limits.max_zip_ratio {
		return error('ZIP bomb guard: compression ratio ${ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
	}
	return new_comp, new_uncomp
}

pub fn check_zip_bomb(raw []u8, limits DocExtractLimits) ! {
	if raw.len < 30 || raw[0] != 0x50 || raw[1] != 0x4b || raw[2] != 0x03 || raw[3] != 0x04 {
		return error('invalid ZIP archive magic')
	}
	raw_len := u64(raw.len)
	cd_entries, has_cd := parse_zip_central_directory(raw, limits)!
	if has_cd {
		mut total_uncomp := u64(0)
		mut total_comp := u64(0)
		for e in cd_entries {
			if e.lh_offset + 30 > raw_len {
				return error('ZIP local header offset out of bounds for ${e.fname}')
			}
			lp := int(e.lh_offset)
			if raw[lp] != 0x50 || raw[lp + 1] != 0x4b || raw[lp + 2] != 0x03 || raw[lp + 3] != 0x04 {
				return error('ZIP local header signature mismatch for ${e.fname}')
			}
			total_comp, total_uncomp = validate_zip_entry_sizes(e.comp_sz, e.uncomp_sz, total_comp, total_uncomp, limits)!
		}
		if total_comp > 0 && total_uncomp > 4096 {
			agg_ratio := f64(total_uncomp) / f64(total_comp)
			if agg_ratio > limits.max_zip_ratio {
				return error('ZIP bomb guard: aggregate ratio ${agg_ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
			}
		}
		return
	}
	mut pos := u64(0)
	mut entries := 0
	mut total_uncomp := u64(0)
	mut total_comp := u64(0)
	for pos + 30 <= raw_len {
		p := int(pos)
		if raw[p] != 0x50 || raw[p + 1] != 0x4b {
			break
		}
		if (raw[p + 2] == 0x01 && raw[p + 3] == 0x02)
			|| (raw[p + 2] == 0x05 && raw[p + 3] == 0x06) {
			break
		}
		if raw[p + 2] != 0x03 || raw[p + 3] != 0x04 {
			break
		}
		entries++
		if entries > limits.max_zip_entries {
			return error('ZIP bomb guard: entry count exceeds limit ${limits.max_zip_entries}')
		}
		flags := binary.little_endian_u16(raw[p + 6..p + 8])
		mut comp_sz := u64(binary.little_endian_u32(raw[p + 18..p + 22]))
		mut uncomp_sz := u64(binary.little_endian_u32(raw[p + 22..p + 26]))
		fname_len := u64(binary.little_endian_u16(raw[p + 26..p + 28]))
		extra_len := u64(binary.little_endian_u16(raw[p + 28..p + 30]))
		hdr_end := pos + 30 + fname_len + extra_len
		if hdr_end < pos || hdr_end > raw_len {
			return error('truncated ZIP local header')
		}
		fname := raw[p + 30..int(pos + 30 + fname_len)].bytestr()
		if fname.starts_with('/') || fname.contains('..') || fname.contains('\\') {
			return error('ZIP path traversal rejected: ${fname}')
		}
		mut next_pos := hdr_end + comp_sz
		// Handle GP bit 3 data descriptor when Central Directory is absent.
		if (flags & 0x0008) != 0 && comp_sz == 0 && uncomp_sz == 0 {
			mut dd_off := -1
			for s := int(hdr_end); s + 16 <= raw.len; s++ {
				if raw[s] == 0x50 && raw[s + 1] == 0x4b && raw[s + 2] == 0x07 && raw[s + 3] == 0x08 {
					dd_off = s
					break
				}
			}
			if dd_off < 0 {
				return error('ZIP GP bit 3 entry missing data descriptor and Central Directory: ${fname}')
			}
			comp_sz = u64(binary.little_endian_u32(raw[dd_off + 8..dd_off + 12]))
			uncomp_sz = u64(binary.little_endian_u32(raw[dd_off + 12..dd_off + 16]))
			if hdr_end + comp_sz != u64(dd_off) {
				return error('ZIP data descriptor size mismatch for ${fname}')
			}
			next_pos = u64(dd_off) + 16
		}
		total_comp, total_uncomp = validate_zip_entry_sizes(comp_sz, uncomp_sz, total_comp, total_uncomp, limits)!
		if comp_sz > raw_len - hdr_end {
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

const doc_bomb_ns_per_mib = i64(500 * 1_000_000)

struct DocInflateBudget {
mut:
	out              []u8
	total            u64
	limit            u64
	compressed_len   u64
	max_ratio        f64
	deadline_ns      i64
	exceeded         bool
	ratio_exceeded   bool
	timeout_exceeded bool
}

fn doc_inflate_budget_cb(chunk []u8, userdata voidptr) int {
	mut b := unsafe { &DocInflateBudget(userdata) }
	if b.exceeded || b.ratio_exceeded || b.timeout_exceeded {
		return 0
	}
	if b.deadline_ns > 0 && time.sys_mono_now() >= b.deadline_ns {
		b.timeout_exceeded = true
		return 0
	}
	chunk_len := u64(chunk.len)
	if chunk_len > b.limit || b.total > b.limit - chunk_len {
		b.exceeded = true
		return 0
	}
	b.total += chunk_len
	if b.max_ratio > 0.0 && b.total > 4096 {
		denom := if b.compressed_len > 0 { f64(b.compressed_len) } else { 1.0 }
		if f64(b.total) / denom > b.max_ratio {
			b.ratio_exceeded = true
			return 0
		}
	}
	b.out << chunk
	return chunk.len
}

fn ascii_starts_with_ci(src string, pos int, pat string) bool {
	if pos < 0 || pos + pat.len > src.len {
		return false
	}
	for k := 0; k < pat.len; k++ {
		mut c := src[pos + k]
		if c >= `A` && c <= `Z` {
			c += 32
		}
		if c != pat[k] {
			return false
		}
	}
	return true
}

fn strip_markup_tags(src string) string {
	mut sb := strings.new_builder(src.len)
	mut in_tag := false
	mut skip_block := false
	mut i := 0
	for i < src.len {
		if !in_tag && src[i] == `<` {
			if ascii_starts_with_ci(src, i, '<script') || ascii_starts_with_ci(src, i, '<style') {
				skip_block = true
			} else if ascii_starts_with_ci(src, i, '</script') || ascii_starts_with_ci(src, i, '</style') {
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

fn doc_bomb_deadline_ns(max_uncompressed_bytes u64) i64 {
	budget_mib := i64((max_uncompressed_bytes + 1024 * 1024 - 1) / (1024 * 1024))
	return i64(time.sys_mono_now()) + (if budget_mib > 0 { budget_mib } else { i64(1) }) * doc_bomb_ns_per_mib
}

fn is_rfc1950_zlib_header(data []u8) bool {
	if data.len < 6 {
		return false
	}
	if data[0] == 0x1f && data[1] == 0x8b {
		return false
	}
	return (data[0] & 0x0f) == 8 && (data[0] >> 4) <= 7 && (data[1] & 0x20) == 0
		&& (u32(data[0]) * 256 + u32(data[1])) % 31 == 0
}

fn decode_zip_xml_entry(fname string, method u16, payload []u8, total_out u64, limits DocExtractLimits, deadline_ns i64) !(string, u64) {
	max_total := u64(limits.max_uncompressed_bytes)
	if total_out > max_total {
		return error('ZIP bomb guard: decompressed XML size ${total_out} exceeds ${limits.max_uncompressed_bytes}')
	}
	rem := max_total - total_out
	mut xml_bytes := []u8{}
	if method == 0 {
		if u64(payload.len) > rem {
			return error('ZIP bomb guard: stored XML size ${total_out + u64(payload.len)} exceeds ${limits.max_uncompressed_bytes}')
		}
		xml_bytes = payload.clone()
	} else if method == 8 {
		if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
			return error('ZIP bomb guard: XML inflate exceeded cumulative CPU time budget for ${fname}')
		}
		mut budget := DocInflateBudget{
			limit:          rem
			compressed_len: u64(payload.len)
			max_ratio:      limits.max_zip_ratio
			deadline_ns:    deadline_ns
		}
		res := deflate.decompress_raw_with_callback(payload, doc_inflate_budget_cb, voidptr(&budget)) or {
			if budget.timeout_exceeded {
				return error('ZIP bomb guard: XML inflate exceeded cumulative CPU time budget for ${fname}')
			}
			if budget.ratio_exceeded {
				return error('ZIP bomb guard: decompressed XML ratio exceeds ${limits.max_zip_ratio:.1f}x for ${fname}')
			}
			if budget.exceeded {
				return error('ZIP bomb guard: decompressed XML size exceeds ${limits.max_uncompressed_bytes} for ${fname}')
			}
			return error('ZIP Deflate decompression failed for ${fname}: ${err}')
		}
		if budget.timeout_exceeded {
			return error('ZIP bomb guard: XML inflate exceeded cumulative CPU time budget for ${fname}')
		}
		if budget.ratio_exceeded {
			return error('ZIP bomb guard: decompressed XML ratio exceeds ${limits.max_zip_ratio:.1f}x for ${fname}')
		}
		if budget.exceeded {
			return error('ZIP bomb guard: decompressed XML size exceeds ${limits.max_uncompressed_bytes} for ${fname}')
		}
		if res.consumed != payload.len {
			return error('ZIP bomb guard: trailing garbage after DEFLATE stream for ${fname}')
		}
		xml_bytes = budget.out
	} else {
		return error('unsupported: ZIP compression method ${method} for ${fname}')
	}
	out_len := u64(xml_bytes.len)
	new_total := total_out + out_len
	if new_total > max_total {
		return error('ZIP bomb guard: decompressed XML size ${new_total} exceeds ${limits.max_uncompressed_bytes}')
	}
	denom := if payload.len > 0 { f64(payload.len) } else { 1.0 }
	ratio := f64(out_len) / denom
	if out_len > 4096 && ratio > limits.max_zip_ratio {
		return error('ZIP bomb guard: decompressed XML ratio ${ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
	}
	xml_str := xml_bytes.bytestr()
	check_xxe_payload(xml_str)!
	return strip_markup_tags(decode_xml_text_utf16_aware(xml_str)), new_total
}

fn extract_zip_xml_text(raw []u8, limits DocExtractLimits) !string {
	mut sb := strings.new_builder(512)
	mut total_out := u64(0)
	deadline_ns := doc_bomb_deadline_ns(u64(limits.max_uncompressed_bytes))
	raw_len := u64(raw.len)
	cd_entries, has_cd := parse_zip_central_directory(raw, limits)!
	if has_cd {
		for e in cd_entries {
			if !e.fname.to_lower().ends_with('.xml') || e.comp_sz == 0 {
				continue
			}
			lp := int(e.lh_offset)
			fname_len := u64(binary.little_endian_u16(raw[lp + 26..lp + 28]))
			extra_len := u64(binary.little_endian_u16(raw[lp + 28..lp + 30]))
			data_start := e.lh_offset + 30 + fname_len + extra_len
			if data_start < e.lh_offset || data_start > raw_len || e.comp_sz > raw_len - data_start {
				return error('ZIP entry data out of bounds for ${e.fname}')
			}
			clean, next_total := decode_zip_xml_entry(e.fname, e.method, raw[int(data_start)..int(data_start + e.comp_sz)], total_out, limits, deadline_ns)!
			total_out = next_total
			if clean.len > 0 {
				if sb.len > 0 {
					sb.write_u8(`\n`)
				}
				sb.write_string(clean)
			}
		}
		return sb.str()
	}
	mut pos := u64(0)
	for pos + 30 <= raw_len {
		p := int(pos)
		if raw[p] != 0x50 || raw[p + 1] != 0x4b || raw[p + 2] != 0x03 || raw[p + 3] != 0x04 {
			break
		}
		method := binary.little_endian_u16(raw[p + 8..p + 10])
		comp_sz := u64(binary.little_endian_u32(raw[p + 18..p + 22]))
		fname_len := u64(binary.little_endian_u16(raw[p + 26..p + 28]))
		extra_len := u64(binary.little_endian_u16(raw[p + 28..p + 30]))
		data_start := pos + 30 + fname_len + extra_len
		if data_start < pos || data_start > raw_len || comp_sz > raw_len - data_start {
			break
		}
		fname := raw[p + 30..int(pos + 30 + fname_len)].bytestr()
		if fname.to_lower().ends_with('.xml') && comp_sz > 0 {
			clean, next_total := decode_zip_xml_entry(fname, method, raw[int(data_start)..int(data_start + comp_sz)], total_out, limits, deadline_ns)!
			total_out = next_total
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

fn extract_pdf_bt_strings(src string, mut out_parts []string) {
	mut pos := 0
	for {
		bt := src.index_after('BT', pos) or { break }
		et := src.index_after('ET', bt + 2) or { break }
		block := src[bt + 2..et]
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
}

fn parse_pdf_stream_length(dict string) ?int {
	mut search := 0
	for search < dict.len {
		idx := dict.index_after('/Length', search) or { return none }
		mut p := idx + 7
		if p >= dict.len || (dict[p] != ` ` && dict[p] != `\t` && dict[p] != `\r` && dict[p] != `\n`) {
			search = p
			continue
		}
		for p < dict.len && (dict[p] == ` ` || dict[p] == `\t` || dict[p] == `\r` || dict[p] == `\n`) {
			p++
		}
		start := p
		for p < dict.len && dict[p] >= `0` && dict[p] <= `9` {
			p++
		}
		if p == start || p - start > 9 {
			search = p
			continue
		}
		mut q := p
		for q < dict.len && (dict[q] == ` ` || dict[q] == `\t`) {
			q++
		}
		if q < dict.len && dict[q] >= `0` && dict[q] <= `9` {
			return none
		}
		return dict[start..p].int()
	}
	return none
}

fn pdf_eol_only_span(raw []u8, from int, to int) bool {
	if from == to {
		return true
	}
	if to - from == 1 {
		return raw[from] == `\n` || raw[from] == `\r`
	}
	if to - from == 2 {
		return raw[from] == `\r` && raw[from + 1] == `\n`
	}
	return false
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
	// Extract literal strings inside uncompressed BT ... ET blocks.
	mut out_parts := []string{}
	extract_pdf_bt_strings(s, mut out_parts)
	// Decompress /FlateDecode PDF streams (with strict bomb caps) and scan for BT ... ET.
	mut total_decomp := u64(0)
	deadline_ns := doc_bomb_deadline_ns(u64(limits.max_uncompressed_bytes))
	mut spos := 0
	for {
		st_idx := s.index_after('stream', spos) or { break }
		if st_idx > 3 && s[st_idx - 3..st_idx] == 'end' {
			spos = st_idx + 6
			continue
		}
		mut data_start := st_idx + 6
		if data_start < raw.len && raw[data_start] == `\r` {
			data_start++
		}
		if data_start < raw.len && raw[data_start] == `\n` {
			data_start++
		} else {
			spos = st_idx + 6
			continue
		}
		end_idx := s.index_after('endstream', data_start) or { break }
		dict_start := if st_idx > 512 { st_idx - 512 } else { 0 }
		dict := s[dict_start..st_idx]
		mut data_end := end_idx
		if pdf_len := parse_pdf_stream_length(dict) {
			if pdf_len >= 0 && data_start + pdf_len <= end_idx
				&& pdf_eol_only_span(raw, data_start + pdf_len, end_idx) {
				data_end = data_start + pdf_len
			} else {
				if data_end > data_start && raw[data_end - 1] == `\n` {
					data_end--
				}
				if data_end > data_start && raw[data_end - 1] == `\r` {
					data_end--
				}
			}
		} else {
			if data_end > data_start && raw[data_end - 1] == `\n` {
				data_end--
			}
			if data_end > data_start && raw[data_end - 1] == `\r` {
				data_end--
			}
		}
		if dict.contains('/Filter') {
			is_img_stream := dict.contains('/Subtype /Image') || dict.contains('/DCTDecode')
				|| dict.contains('/JPXDecode') || dict.contains('/CCITTFaxDecode')
				|| dict.contains('/JBIG2Decode')
			if dict.contains('/FlateDecode') && !is_img_stream {
				comp_slice := raw[data_start..data_end]
				max_total := u64(limits.max_uncompressed_bytes)
				if total_decomp > max_total {
					return error('PDF bomb guard: decompressed size ${total_decomp} exceeds ${limits.max_uncompressed_bytes}')
				}
				rem := max_total - total_decomp
				if deadline_ns > 0 && time.sys_mono_now() >= deadline_ns {
					return error('PDF bomb guard: FlateDecode exceeded cumulative CPU time budget')
				}
				if !is_rfc1950_zlib_header(comp_slice) {
					return error('PDF FlateDecode decompression failed: invalid zlib header')
				}
				mut budget := DocInflateBudget{
					limit:          rem
					compressed_len: u64(comp_slice.len)
					max_ratio:      limits.max_zip_ratio
					deadline_ns:    deadline_ns
				}
				res := deflate.decompress_with_callback_and_consumed(comp_slice, doc_inflate_budget_cb, voidptr(&budget)) or {
					if budget.timeout_exceeded {
						return error('PDF bomb guard: FlateDecode exceeded cumulative CPU time budget')
					}
					if budget.ratio_exceeded {
						return error('PDF bomb guard: stream ratio exceeds ${limits.max_zip_ratio:.1f}x')
					}
					if budget.exceeded {
						return error('PDF bomb guard: decompressed size exceeds ${limits.max_uncompressed_bytes}')
					}
					return error('PDF FlateDecode decompression failed: ${err}')
				}
				if budget.timeout_exceeded {
					return error('PDF bomb guard: FlateDecode exceeded cumulative CPU time budget')
				}
				if budget.ratio_exceeded {
					return error('PDF bomb guard: stream ratio exceeds ${limits.max_zip_ratio:.1f}x')
				}
				if budget.exceeded {
					return error('PDF bomb guard: decompressed size exceeds ${limits.max_uncompressed_bytes}')
				}
				if res.consumed != comp_slice.len {
					return error('PDF bomb guard: trailing garbage after FlateDecode stream')
				}
				decomp := budget.out
				total_decomp += u64(decomp.len)
				if total_decomp > max_total {
					return error('PDF bomb guard: decompressed size ${total_decomp} exceeds ${limits.max_uncompressed_bytes}')
				}
				denom := if comp_slice.len > 0 { f64(comp_slice.len) } else { 1.0 }
				ratio := f64(decomp.len) / denom
				if decomp.len > 4096 && ratio > limits.max_zip_ratio {
					return error('PDF bomb guard: stream ratio ${ratio:.1f}x exceeds ${limits.max_zip_ratio:.1f}x')
				}
				extract_pdf_bt_strings(decomp.bytestr(), mut out_parts)
			} else if !is_img_stream {
				return error('unsupported: PDF stream uses non-FlateDecode /Filter')
			}
		}
		spos = end_idx + 9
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
		text:          sanitize_media_placeholders(text)
		page_count:    pages
		scanned_pages: scanned
		needs_ocr:     needs_ocr
		warnings:      warns
	}
}

fn append_indirect_injection_warning(text string, existing []string) []string {
	mut out := existing.clone()
	if text.len == 0 {
		return out
	}
	td := score_indirect_injection_dominance(text, '', default_trigger_dominance_config())
	if td.trigger_detected {
		out << 'indirect_injection_trigger_detected'
	}
	return out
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
		pdf_res := extract_pdf_text_and_scan_pages(raw, limits)!
		return DocExtractResult{
			doc_type:      pdf_res.doc_type
			text:          pdf_res.text
			page_count:    pdf_res.page_count
			scanned_pages: pdf_res.scanned_pages
			needs_ocr:     pdf_res.needs_ocr
			warnings:      append_indirect_injection_warning(pdf_res.text, pdf_res.warnings)
		}
	}
	if fl.ends_with('.docx') || fl.ends_with('.odt') || fl.ends_with('.pptx') || ml.contains('officedocument')
		|| ml.contains('opendocument') || (raw.len >= 4 && raw[0] == 0x50 && raw[1] == 0x4b && raw[2] == 0x03 && raw[3] == 0x04) {
		check_zip_bomb(raw, limits)!
		txt := extract_zip_xml_text(raw, limits)!
		dt := if fl.ends_with('.odt') {
			'odt'
		} else if fl.ends_with('.pptx') {
			'pptx'
		} else {
			'docx'
		}
		clean := sanitize_media_placeholders(txt)
		return DocExtractResult{
			doc_type:   dt
			text:       clean
			page_count: 1
			warnings:   append_indirect_injection_warning(clean, []string{})
		}
	}
	if fl.ends_with('.html') || fl.ends_with('.htm') || fl.ends_with('.xml') || ml.contains('html') || ml.contains('xml') {
		s := raw.bytestr()
		check_xxe_payload(s)!
		clean := sanitize_media_placeholders(strip_markup_tags(s))
		return DocExtractResult{
			doc_type:   if fl.ends_with('.xml') || ml.contains('xml') { 'xml' } else { 'html' }
			text:       clean
			page_count: 1
			warnings:   append_indirect_injection_warning(clean, []string{})
		}
	}
	clean_txt := sanitize_media_placeholders(raw.bytestr().trim_space())
	return DocExtractResult{
		doc_type:   'text'
		text:       clean_txt
		page_count: 1
		warnings:   append_indirect_injection_warning(clean_txt, []string{})
	}
}
