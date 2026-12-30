module multimodal

import json2
import math
import os
import sync
import sys
import time

// ============================================================================
// D2-11b: Real Audio Backend Layer (TTS + ASR)
//
// Loads and validates an explicitly configured local backend, runs real
// inference (no synthetic/tone/noise fallbacks), and hands the decoded PCM
// samples to encode_riff_wav_pcm16 for TTS.
//
// Configuration (default is unloaded => default-DENY):
//   TTS:
//     ESV_TTS_BACKEND=espeak-ng | lfm3-omni
//     ESV_TTS_ESPEAK_BIN=/path/to/espeak-ng        (optional for espeak-ng)
//     ESV_TTS_DATA_DIR=/dir/containing/espeak-ng-data (optional)
//     ESV_TTS_MODEL_DIR=/path/to/lfm3-omni-checkpoint (required for lfm3-omni)
//     ESV_TTS_RUNTIME=/path/to/lfm3-omni-runner     (required for lfm3-omni)
//     ESV_TTS_VOICE=en-us                           (default backend voice)
//     ESV_TTS_FFMPEG_BIN=/path/to/ffmpeg            (optional resampler)
//   ASR:
//     ESV_ASR_BACKEND=whisper-cpp
//     ESV_ASR_MODEL=/path/to/ggml-whisper.bin       (required)
//     ESV_ASR_BIN=/path/to/whisper-cli              (optional, PATH lookup otherwise)
//     ESV_ASR_LANGUAGE=en                           (default)
//     ESV_ASR_THREADS=4
//     ESV_ASR_FFMPEG_BIN=/path/to/ffmpeg            (optional resampler)
//
// External LFM3-Omni runner contract (real inference when a runtime is supplied):
//   <runtime> --model-dir <checkpoint> --text-file <utf8 text> --voice <voice>
//             --sample-rate <Hz> --speed <scale> --out-wav <path>
//
// whisper.cpp is always fed a canonical mono 16 kHz PCM16 WAV produced from
// the decoded input WAV (resampled through ffmpeg when necessary).
// ============================================================================

const tts_max_text_bytes = 4096
// espeak-ng accepts approximately 80..450 wpm (default 175). The public speed
// range is aligned with that bank so validated values are never clamped.
const tts_speed_min = 0.5
const tts_speed_max = 2.5
const tts_sample_rate_min = 8000
const tts_sample_rate_max = 96000
const tts_max_output_seconds = 120.0
const tts_espeak_default_wpm = 175.0
const tts_espeak_min_wpm = 80
const tts_espeak_max_wpm = 450
const asr_sample_rate = 16000
const audio_config_max_bytes = 1024 * 1024
const audio_native_output_cap = 64 * 1024
const audio_native_cleanup_wait_ms = 2000
const audio_native_max_timeout_ms = i64(30000)

pub enum TtsBackendKind {
	unloaded
	espeak_ng
	lfm3_omni
}

pub enum AsrBackendKind {
	unloaded
	whisper_cpp
}

pub struct TtsBackendConfig {
pub:
	kind          TtsBackendKind
	model_dir     string
	executable    string
	data_dir      string
	default_voice string
	ffmpeg_exe    string
}

pub struct TtsBackend {
pub:
	kind           TtsBackendKind
	model_dir      string
	executable     string
	data_dir       string
	default_voice  string
	ffmpeg_exe     string
	config_path    string
	tokenizer_path string
	weights_path   string
	version        string
	config_key     string
}

pub struct AsrBackendConfig {
pub:
	kind             AsrBackendKind
	executable       string
	model_path       string
	default_language string
	threads          int
	ffmpeg_exe       string
}

pub struct AsrBackend {
pub:
	kind             AsrBackendKind
	executable       string
	model_path       string
	default_language string
	threads          int
	ffmpeg_exe       string
	config_key       string
}

struct AudioBackendRegistry {
mut:
	mu      sync.Mutex
	tts     TtsBackend
	asr     AsrBackend
	tts_cfg TtsBackendConfig
	asr_cfg AsrBackendConfig
}

const audio_backend_registry = &AudioBackendRegistry{}

fn audio_backend_registry_ref() &AudioBackendRegistry {
	return unsafe { audio_backend_registry }
}

struct AudioTempDir {
	path  string
	dev   u64
	inode u64
}

struct NativeCmdResult {
mut:
	code      int
	output    string
	timed_out bool
	overflow  bool
}

fn kill_native_process_group(pid int) {
	if pid > 0 {
		if sys.kill_pid(-pid, sys.sigkill) != 0 {
			sys.kill_pid(pid, sys.sigkill)
		}
	}
}

fn drain_native_fd(fd int, mut out []u8, overflow_in bool) (bool, bool) {
	mut overflow := overflow_in
	mut eof := false
	mut tmp := [4096]u8{}
	for {
		n := sys.read(fd, &tmp[0], u64(tmp.len))
		if n > 0 {
			if out.len + int(n) > audio_native_output_cap {
				return true, eof
			}
			out << tmp[..int(n)]
			continue
		}
		if n < 0 && sys.last_errno() == sys.eintr {
			continue
		}
		if n == 0 {
			eof = true
		}
		break
	}
	return overflow, eof
}

fn waitpid_nohang_eintr(pid int) (int, int) {
	for {
		w, status := sys.waitpid(pid, sys.wnohang)
		if w < 0 && sys.last_errno() == sys.eintr {
			continue
		}
		return w, status
	}
}

fn wait_status_is_stopped_or_continued(status int) bool {
	return (status & 0xFF) == 0x7F || status == 0xFFFF
}

fn wait_status_exit_code(status int) int {
	if wait_status_is_stopped_or_continued(status) {
		return -1
	}
	sig := status & 0x7F
	if sig == 0 {
		return int((status >> 8) & 0xFF)
	}
	return int(128 + sig)
}

fn poll_native_wait(fd int, wait_ms int) {
	w := if wait_ms < 1 { 1 } else { wait_ms }
	if fd >= 0 {
		_, _ = sys.poll_single(fd, sys.pollin, w)
		return
	}
	_ = sys.poll_sleep_ms(w)
}

// Launch native audio tools via posix_spawnp (zero fork() ENOMEM risk under large CUDA/RSS)
// in a dedicated process group so kill(-pid, SIGKILL) terminates grandchildren, merging
// stdout+stderr into one non-blocking pipe capped at audio_native_output_cap.
fn run_native_cmd(exe string, args []string, timeout_ms i64) !NativeCmdResult {
	if !os.is_executable(exe) {
		return error('native audio command launch failed')
	}
	eff_timeout_ms := if timeout_ms <= 0 || timeout_ms > audio_native_max_timeout_ms {
		audio_native_max_timeout_ms
	} else {
		timeout_ms
	}
	out_rc, out_rd, out_wr := sys.pipe()
	if out_rc != 0 {
		return error('native audio command launch failed')
	}
	defer {
		sys.close(out_rd)
	}
	out_flags := sys.fcntl_getfl(out_rd)
	if out_flags >= 0 {
		sys.fcntl_setfl(out_rd, out_flags | sys.o_nonblock)
	}
	env_strs := [
		'PATH=/usr/local/bin:/usr/bin:/bin',
		'LANG=C.UTF-8',
		'LC_ALL=C.UTF-8',
	]
	spawn_rc, pid := sys.posix_spawn_argv_pgroup(exe, args, env_strs, '/dev/null', out_wr, out_wr, [
		out_rd,
		out_wr,
	])
	sys.close(out_wr)
	if spawn_rc != 0 || pid <= 0 {
		return error('native audio command launch failed')
	}
	mut out := []u8{cap: 4096}
	mut overflow := false
	mut out_eof := false
	mut timed_out := false
	mut wait_failed := false
	mut reaped := false
	mut final_status := 0
	started := time.now()
	for {
		if !out_eof {
			overflow, out_eof = drain_native_fd(out_rd, mut out, overflow)
			if overflow {
				break
			}
		}
		w, status := waitpid_nohang_eintr(pid)
		if w == pid {
			if wait_status_is_stopped_or_continued(status) {
				elapsed := (time.now() - started).milliseconds()
				if elapsed >= eff_timeout_ms {
					timed_out = true
					break
				}
				rem := eff_timeout_ms - elapsed
				wait_ms := if rem < 10 { int(rem) } else { 10 }
				poll_native_wait(if out_eof { -1 } else { out_rd }, wait_ms)
				continue
			}
			reaped = true
			final_status = status
			if !out_eof {
				overflow, out_eof = drain_native_fd(out_rd, mut out, overflow)
			}
			break
		}
		if w < 0 {
			wait_failed = true
			break
		}
		elapsed := (time.now() - started).milliseconds()
		if elapsed >= eff_timeout_ms {
			timed_out = true
			break
		}
		rem := eff_timeout_ms - elapsed
		wait_ms := if rem < 50 { int(rem) } else { 50 }
		poll_native_wait(if out_eof { -1 } else { out_rd }, wait_ms)
	}
	if (overflow || timed_out || wait_failed) && !reaped {
		kill_native_process_group(pid)
		kill_started := time.now()
		for !reaped && (time.now() - kill_started).milliseconds() < i64(audio_native_cleanup_wait_ms) {
			w, status := waitpid_nohang_eintr(pid)
			if w == pid {
				if wait_status_is_stopped_or_continued(status) {
					kill_native_process_group(pid)
					poll_native_wait(-1, 2)
					continue
				}
				reaped = true
				final_status = status
				break
			}
			if w < 0 {
				kill_native_process_group(pid)
				return error('native audio command wait failed')
			}
			kill_native_process_group(pid)
			poll_native_wait(-1, 2)
		}
		if !out_eof {
			overflow, out_eof = drain_native_fd(out_rd, mut out, overflow)
		}
		if !reaped {
			w, status := waitpid_nohang_eintr(pid)
			if w == pid && !wait_status_is_stopped_or_continued(status) {
				reaped = true
				final_status = status
			} else if wait_failed {
				return error('native audio command wait failed')
			} else {
				return error('native audio command did not exit after SIGKILL')
			}
		}
	}
	if wait_failed {
		return error('native audio command wait failed')
	}
	code := wait_status_exit_code(final_status)
	if code < 0 {
		return error('native audio command exited with unexpected wait status')
	}
	if overflow {
		return NativeCmdResult{
			code:     -1
			output:   out.bytestr()
			overflow: true
		}
	}
	if timed_out {
		return NativeCmdResult{
			code:      -1
			output:    out.bytestr()
			timed_out: true
		}
	}
	return NativeCmdResult{
		code:   code
		output: out.bytestr()
	}
}

fn find_espeak_executable() !string {
	if p := os.find_abs_path_of_executable('espeak-ng') {
		return p
	}
	for cand in ['/usr/bin/espeak-ng', '/usr/local/bin/espeak-ng'] {
		if os.is_executable(cand) {
			return cand
		}
	}
	return error('espeak-ng TTS runtime not found on host')
}

fn find_whisper_executable() !string {
	for name in ['whisper-cli', 'whisper-cpp', 'whisper'] {
		if p := os.find_abs_path_of_executable(name) {
			return p
		}
	}
	for cand in ['/usr/local/bin/whisper-cli', '/usr/bin/whisper-cli', '/usr/local/bin/whisper',
		'/usr/bin/whisper'] {
		if os.is_executable(cand) {
			return cand
		}
	}
	return error('whisper.cpp ASR runtime not found on host')
}

fn resolve_audio_ffmpeg(explicit string) !string {
	p := explicit.trim_space()
	if p.len > 0 {
		if !os.is_executable(p) {
			return error('audio resampler runtime is not executable')
		}
		return p
	}
	return find_ffmpeg_executable()
}

fn create_audio_tmp_dir(tag string) !AudioTempDir {
	base := os.temp_dir()
	for attempt in 0 .. 16 {
		name := 'esv_${tag}_${os.getpid()}_${time.now().unix_nano()}_${attempt}'
		dir := os.join_path(base, name)
		os.mkdir(dir, os.MkdirParams{ mode: 0o700 }) or {
			if _ := os.lstat(dir) {
				continue
			}
			return error('failed to create audio temp dir')
		}
		st := os.lstat(dir) or { return error('failed to verify audio temp dir') }
		if st.get_filetype() != .directory || st.uid != u32(os.getuid()) || (st.mode & 0o077) != 0 {
			return error('audio temp dir verification failed')
		}
		return AudioTempDir{
			path:  dir
			dev:   st.dev
			inode: st.inode
		}
	}
	return error('failed to allocate unique audio temp dir')
}

fn remove_audio_tree(dir string, expected_dev u64, expected_inode u64) ! {
	st := os.lstat(dir) or { return error('temp entry stat failed') }
	if st.get_filetype() != .directory || st.dev != expected_dev || st.inode != expected_inode
		|| st.uid != u32(os.getuid()) || (st.mode & 0o077) != 0 {
		return error('temp dir verification failed')
	}
	entries := os.ls(dir) or { return error('temp dir listing failed') }
	for name in entries {
		entry := os.join_path(dir, name)
		est := os.lstat(entry) or { return error('temp entry stat failed') }
		if est.get_filetype() == .directory {
			if est.uid != u32(os.getuid()) {
				return error('temp subdir ownership mismatch')
			}
			remove_audio_tree(entry, est.dev, est.inode)!
		} else {
			if est.uid != u32(os.getuid()) {
				return error('temp entry ownership mismatch')
			}
			os.rm(entry) or { return error('temp entry removal failed') }
		}
	}
	os.rmdir(dir) or { return error('temp dir removal failed') }
}

fn remove_audio_tmp_dir(tmp AudioTempDir) {
	remove_audio_tree(tmp.path, tmp.dev, tmp.inode) or {
		eprintln('[multimodal.audio] warning: verified temp dir cleanup failed')
	}
}

fn write_temp_file_exclusive(path string, data []u8) ! {
	mut f := os.open_file(path, 'wx', 0o600) or {
		return error('failed to create audio temp file')
	}
	f.write(data) or {
		f.close()
		return error('failed to write audio temp file')
	}
	f.close()
}

fn precreate_output_file(path string) ! {
	mut f := os.open_file(path, 'wx', 0o600) or {
		return error('failed to create audio output file')
	}
	f.close()
}

fn read_audio_artifact_bounded(path string, max_bytes u64, allow_empty bool) ![]u8 {
	return read_audio_file_bounded_ex(path, max_bytes, allow_empty, false)
}

// read_audio_shared_config_bounded reads a shared read-only model config.json
// without rejecting root-owned or group-writable (0664) shared model files,
// while still rejecting symlinks, non-regular files, and world-writable files.
fn read_audio_shared_config_bounded(path string, max_bytes u64) ![]u8 {
	return read_audio_file_bounded_ex(path, max_bytes, false, true)
}

fn read_audio_file_bounded_ex(path string, max_bytes u64, allow_empty bool, allow_shared_readonly bool) ![]u8 {
	fd := sys.open(path, sys.o_rdonly | sys.o_nofollow | sys.o_nonblock | sys.o_cloexec)
	if fd < 0 {
		return error('audio artifact unavailable')
	}
	defer {
		sys.close(fd)
	}
	fst := os.stat('/proc/self/fd/${fd}') or { return error('failed to verify audio artifact') }
	lst := os.lstat(path) or { return error('audio artifact missing') }
	if lst.get_filetype() != .regular || fst.get_filetype() != .regular {
		return error('audio artifact is not a regular file')
	}
	if fst.dev != lst.dev || fst.inode != lst.inode {
		return error('audio artifact changed during validation')
	}
	if allow_shared_readonly {
		if (fst.mode & 0o002) != 0 {
			return error('audio config permissions are world-writable')
		}
	} else {
		if fst.uid != u32(os.getuid()) {
			return error('audio artifact ownership mismatch')
		}
		if (fst.mode & 0o022) != 0 {
			return error('audio artifact permissions are unsafe')
		}
	}
	if fst.size > max_bytes {
		return error('audio artifact exceeds size limit')
	}
	if !allow_empty && fst.size == 0 {
		return error('audio artifact is empty')
	}
	mut out := []u8{cap: int(if fst.size > 0 { fst.size } else { 64 })}
	for {
		chunk, n := os.fd_read(fd, 65536)
		if n < 0 {
			return error('failed to read audio artifact')
		}
		if n == 0 {
			break
		}
		if u64(out.len + n) > max_bytes {
			return error('audio artifact exceeds size limit')
		}
		out << chunk.bytes()
	}
	if !allow_empty && out.len == 0 {
		return error('audio artifact is empty')
	}
	return out
}

fn validate_tts_text(text string) !string {
	t := text.trim_space()
	if t.len == 0 {
		return error('TTS input text is empty')
	}
	if t.len > tts_max_text_bytes {
		return error('TTS input text exceeds byte limit')
	}
	return t
}

fn validate_tts_speed(speed f64) !f64 {
	if math.is_nan(speed) || math.is_inf(speed, 0) || speed < tts_speed_min || speed > tts_speed_max {
		return error('TTS speed out of supported range')
	}
	return speed
}

fn validate_tts_sample_rate(rate int) !int {
	if rate < tts_sample_rate_min || rate > tts_sample_rate_max {
		return error('TTS sample_rate out of supported range')
	}
	return rate
}

fn is_ascii_alnum(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || (ch >= `0` && ch <= `9`)
}

fn validate_tts_voice_name(v string) !string {
	if v.len == 0 {
		return error('TTS voice name is empty')
	}
	if !is_ascii_alnum(v[0]) || v.contains('..') {
		return error('invalid TTS voice name')
	}
	for ch in v.bytes() {
		ok := is_ascii_alnum(ch) || ch == `-` || ch == `_` || ch == `+` || ch == `.`
		if !ok {
			return error('invalid TTS voice name')
		}
	}
	return v
}

fn resolve_tts_voice(voice string, backend_default string) !string {
	v := voice.trim_space()
	if v.len == 0 || v == 'lfm3' || v == 'default' {
		def := backend_default.trim_space()
		if def.len == 0 {
			return error('TTS backend has no default voice configured')
		}
		return validate_tts_voice_name(def)
	}
	return validate_tts_voice_name(v)
}

fn validate_asr_language(language string) !string {
	lang := language.trim_space()
	if lang.len == 0 {
		return error('ASR language is empty')
	}
	if !is_ascii_alnum(lang[0]) || lang.contains('..') {
		return error('invalid ASR language tag')
	}
	for ch in lang.bytes() {
		ok := is_ascii_alnum(ch) || ch == `-` || ch == `_`
		if !ok {
			return error('invalid ASR language tag')
		}
	}
	return lang
}

fn tts_kind_from_name(name string) !TtsBackendKind {
	n := name.trim_space().to_lower()
	return match n {
		'', 'none', 'off', 'unloaded', 'disabled' { .unloaded }
		'espeak', 'espeak-ng', 'espeak_ng' { .espeak_ng }
		'lfm3', 'lfm3-omni', 'lfm3_omni', 'lfm3omni' { .lfm3_omni }
		else {
			return error('unsupported: unknown TTS backend')
		}
	}
}

fn asr_kind_from_name(name string) !AsrBackendKind {
	n := name.trim_space().to_lower()
	return match n {
		'', 'none', 'off', 'unloaded', 'disabled' { .unloaded }
		'whisper', 'whisper-cpp', 'whisper_cpp', 'whispercpp' { .whisper_cpp }
		else {
			return error('unsupported: unknown ASR backend')
		}
	}
}

fn tts_config_key(cfg TtsBackendConfig) string {
	return '${int(cfg.kind)}|${cfg.model_dir}|${cfg.executable}|${cfg.data_dir}|${cfg.default_voice}|${cfg.ffmpeg_exe}'
}

fn asr_config_key(cfg AsrBackendConfig) string {
	return '${int(cfg.kind)}|${cfg.executable}|${cfg.model_path}|${cfg.default_language}|${cfg.threads}|${cfg.ffmpeg_exe}'
}

fn clear_tts_backend() {
	mut reg := audio_backend_registry_ref()
	reg.mu.@lock()
	reg.tts = TtsBackend{}
	reg.mu.unlock()
}

fn clear_asr_backend() {
	mut reg := audio_backend_registry_ref()
	reg.mu.@lock()
	reg.asr = AsrBackend{}
	reg.mu.unlock()
}

pub fn tts_backend_config_from_vars(backend string, model_dir string, espeak_bin string, runtime_bin string, data_dir string, voice string, ffmpeg_bin string) !TtsBackendConfig {
	mut requested := backend.trim_space()
	md := model_dir.trim_space()
	eb := espeak_bin.trim_space()
	if requested.len == 0 {
		if md.len > 0 {
			requested = 'lfm3-omni'
		} else if eb.len > 0 {
			requested = 'espeak-ng'
		}
	}
	kind := tts_kind_from_name(requested)!
	if kind == .unloaded {
		return TtsBackendConfig{}
	}
	mut default_voice := voice.trim_space()
	if default_voice.len == 0 {
		default_voice = if kind == .espeak_ng { 'en-us' } else { 'lfm3' }
	}
	return TtsBackendConfig{
		kind:          kind
		model_dir:     if kind == .lfm3_omni { md } else { '' }
		executable:    if kind == .espeak_ng { eb } else { runtime_bin.trim_space() }
		data_dir:      if kind == .espeak_ng { data_dir.trim_space() } else { '' }
		default_voice: default_voice
		ffmpeg_exe:    ffmpeg_bin.trim_space()
	}
}

pub fn asr_backend_config_from_vars(backend string, model_path string, bin string, language string, raw_threads string, ffmpeg_bin string) !AsrBackendConfig {
	mut requested := backend.trim_space()
	mp := model_path.trim_space()
	if requested.len == 0 && mp.len > 0 {
		requested = 'whisper-cpp'
	}
	kind := asr_kind_from_name(requested)!
	if kind == .unloaded {
		return AsrBackendConfig{}
	}
	mut threads := 4
	rt := raw_threads.trim_space()
	if rt.len > 0 {
		threads = rt.int()
	}
	return AsrBackendConfig{
		kind:             kind
		executable:       bin.trim_space()
		model_path:       mp
		default_language: language.trim_space()
		threads:          threads
		ffmpeg_exe:       ffmpeg_bin.trim_space()
	}
}

pub fn set_tts_backend_config(cfg TtsBackendConfig) {
	mut reg := audio_backend_registry_ref()
	reg.mu.@lock()
	reg.tts_cfg = cfg
	reg.mu.unlock()
}

pub fn current_tts_backend_config() TtsBackendConfig {
	reg := audio_backend_registry_ref()
	reg.mu.@lock()
	cfg := reg.tts_cfg
	reg.mu.unlock()
	return cfg
}

pub fn set_asr_backend_config(cfg AsrBackendConfig) {
	mut reg := audio_backend_registry_ref()
	reg.mu.@lock()
	reg.asr_cfg = cfg
	reg.mu.unlock()
}

pub fn current_asr_backend_config() AsrBackendConfig {
	reg := audio_backend_registry_ref()
	reg.mu.@lock()
	cfg := reg.asr_cfg
	reg.mu.unlock()
	return cfg
}

fn normalize_tts_backend_config(cfg TtsBackendConfig) TtsBackendConfig {
	if cfg.kind == .unloaded {
		return TtsBackendConfig{}
	}
	mut default_voice := cfg.default_voice.trim_space()
	if default_voice.len == 0 {
		default_voice = if cfg.kind == .espeak_ng { 'en-us' } else { 'lfm3' }
	}
	return TtsBackendConfig{
		kind:          cfg.kind
		model_dir:     if cfg.kind == .lfm3_omni { cfg.model_dir.trim_space() } else { '' }
		executable:    cfg.executable.trim_space()
		data_dir:      if cfg.kind == .espeak_ng { cfg.data_dir.trim_space() } else { '' }
		default_voice: default_voice
		ffmpeg_exe:    cfg.ffmpeg_exe.trim_space()
	}
}

fn normalize_asr_backend_config(cfg AsrBackendConfig) AsrBackendConfig {
	if cfg.kind == .unloaded {
		return AsrBackendConfig{}
	}
	return AsrBackendConfig{
		kind:             cfg.kind
		executable:       cfg.executable.trim_space()
		model_path:       cfg.model_path.trim_space()
		default_language: cfg.default_language.trim_space()
		threads:          if cfg.threads > 0 && cfg.threads <= 64 { cfg.threads } else { 4 }
		ffmpeg_exe:       cfg.ffmpeg_exe.trim_space()
	}
}

pub fn configure_tts_backend(cfg_in TtsBackendConfig) !bool {
	cfg := normalize_tts_backend_config(cfg_in)
	if cfg.kind == .unloaded {
		clear_tts_backend()
		return false
	}
	want_key := tts_config_key(cfg)
	reg := audio_backend_registry_ref()
	reg.mu.@lock()
	same := reg.tts.kind == cfg.kind && reg.tts.config_key == want_key
	reg.mu.unlock()
	if same {
		return true
	}
	load_tts_backend(cfg)!
	return true
}

pub fn configure_asr_backend(cfg_in AsrBackendConfig) !bool {
	cfg := normalize_asr_backend_config(cfg_in)
	if cfg.kind == .unloaded {
		clear_asr_backend()
		return false
	}
	want_key := asr_config_key(cfg)
	reg := audio_backend_registry_ref()
	reg.mu.@lock()
	same := reg.asr.kind == cfg.kind && reg.asr.config_key == want_key
	reg.mu.unlock()
	if same {
		return true
	}
	load_asr_backend(cfg)!
	return true
}

// configure_tts_backend_from_env applies the typed TtsBackendConfig injected
// by the composition root via set_tts_backend_config (zero os.getenv calls).
pub fn configure_tts_backend_from_env() !bool {
	return configure_tts_backend(current_tts_backend_config())
}

// configure_asr_backend_from_env applies the typed AsrBackendConfig injected
// by the composition root via set_asr_backend_config (zero os.getenv calls).
pub fn configure_asr_backend_from_env() !bool {
	return configure_asr_backend(current_asr_backend_config())
}

pub fn load_tts_backend(cfg TtsBackendConfig) !TtsBackend {
	mut backend := TtsBackend{}
	if cfg.kind == .espeak_ng {
		backend = validate_espeak_tts_backend(cfg)!
	} else if cfg.kind == .lfm3_omni {
		backend = validate_lfm3_omni_tts_backend(cfg)!
	} else {
		clear_tts_backend()
		return error('unsupported: TTS synthesis model backend is not loaded')
	}
	mut reg := audio_backend_registry_ref()
	reg.mu.@lock()
	reg.tts = backend
	reg.mu.unlock()
	return backend
}

pub fn load_asr_backend(cfg AsrBackendConfig) !AsrBackend {
	mut backend := AsrBackend{}
	if cfg.kind == .whisper_cpp {
		backend = validate_whisper_asr_backend(cfg)!
	} else {
		clear_asr_backend()
		return error('unsupported: ASR model backend is not loaded')
	}
	mut reg := audio_backend_registry_ref()
	reg.mu.@lock()
	reg.asr = backend
	reg.mu.unlock()
	return backend
}

fn current_tts_backend() TtsBackend {
	reg := audio_backend_registry_ref()
	reg.mu.@lock()
	backend := reg.tts
	reg.mu.unlock()
	return backend
}

fn current_asr_backend() AsrBackend {
	reg := audio_backend_registry_ref()
	reg.mu.@lock()
	backend := reg.asr
	reg.mu.unlock()
	return backend
}

fn validate_espeak_tts_backend(cfg TtsBackendConfig) !TtsBackend {
	mut exe := cfg.executable.trim_space()
	if exe.len == 0 {
		exe = find_espeak_executable()!
	}
	if !os.is_executable(exe) {
		return error('espeak-ng TTS runtime is not executable')
	}
	data_dir := cfg.data_dir.trim_space()
	if data_dir.len > 0 {
		has_parent_layout := os.is_dir(os.join_path(data_dir, 'espeak-ng-data'))
		has_direct_layout := os.is_dir(data_dir) && os.is_file(os.join_path(data_dir, 'phondata'))
		if !has_parent_layout && !has_direct_layout {
			return error('ESV_TTS_DATA_DIR does not contain espeak-ng-data')
		}
	}
	ffmpeg_exe := resolve_audio_ffmpeg(cfg.ffmpeg_exe)!
	mut args := []string{}
	if data_dir.len > 0 {
		args << '--path=' + data_dir
	}
	args << '--version'
	res := run_native_cmd(exe, args, 10000)!
	if res.timed_out {
		return error('espeak-ng TTS runtime validation timed out')
	}
	if res.overflow {
		return error('espeak-ng TTS runtime validation output exceeded limit')
	}
	if res.code != 0 {
		return error('espeak-ng TTS runtime validation failed')
	}
	if !res.output.to_lower().contains('espeak') {
		return error('espeak-ng TTS runtime validation returned unexpected output')
	}
	voice_raw := if cfg.default_voice.trim_space().len > 0 {
		cfg.default_voice.trim_space()
	} else {
		'en-us'
	}
	voice := validate_tts_voice_name(voice_raw)!
	return TtsBackend{
		kind:          .espeak_ng
		executable:    exe
		data_dir:      data_dir
		default_voice: voice
		ffmpeg_exe:    ffmpeg_exe
		version:       res.output.trim_space()
		config_key:    tts_config_key(cfg)
	}
}

fn validate_lfm3_omni_tts_backend(cfg TtsBackendConfig) !TtsBackend {
	model_dir := cfg.model_dir.trim_space()
	if model_dir.len == 0 {
		return error('LFM3-Omni TTS checkpoint not found: set ESV_TTS_MODEL_DIR to a local checkpoint directory')
	}
	if !os.is_dir(model_dir) {
		return error('LFM3-Omni TTS checkpoint directory not found')
	}
	config_path := os.join_path(model_dir, 'config.json')
	if !os.is_file(config_path) {
		return error('LFM3-Omni TTS checkpoint incomplete: missing config.json')
	}
	mut tokenizer_path := ''
	for cand in ['tokenizer.json', 'tokenizer.model', 'tokenizer_config.json'] {
		p := os.join_path(model_dir, cand)
		if os.is_file(p) {
			tokenizer_path = p
			break
		}
	}
	if tokenizer_path.len == 0 {
		return error('LFM3-Omni TTS checkpoint incomplete: missing tokenizer files')
	}
	mut weights_path := ''
	for cand in ['model.safetensors', 'model.safetensors.index.json', 'weights.safetensors',
		'model.gguf', 'ggml-model.gguf', 'model.bin'] {
		p := os.join_path(model_dir, cand)
		if os.is_file(p) && os.file_size(p) > 0 {
			weights_path = p
			break
		}
	}
	if weights_path.len == 0 {
		return error('LFM3-Omni TTS checkpoint incomplete: missing non-empty weight file')
	}
	raw_cfg := read_audio_shared_config_bounded(config_path, audio_config_max_bytes)!
	parsed := json2.decode[json2.Any](raw_cfg.bytestr()) or {
		return error('LFM3-Omni config.json is not valid JSON')
	}
	root := parsed.as_map()
	model_type := (root['model_type'] or { json2.Any('') }).str().trim_space().to_lower()
	if !(model_type.contains('lfm') || model_type.contains('omni') || model_type.contains('liquid')) {
		return error('LFM3-Omni checkpoint has unsupported model_type')
	}
	exe := cfg.executable.trim_space()
	if exe.len == 0 {
		return error('LFM3-Omni TTS inference runtime is not configured')
	}
	if !os.is_executable(exe) {
		return error('LFM3-Omni TTS inference runtime is not executable')
	}
	ffmpeg_exe := resolve_audio_ffmpeg(cfg.ffmpeg_exe)!
	voice_raw := if cfg.default_voice.trim_space().len > 0 {
		cfg.default_voice.trim_space()
	} else {
		'lfm3'
	}
	voice := validate_tts_voice_name(voice_raw)!
	return TtsBackend{
		kind:           .lfm3_omni
		model_dir:      model_dir
		executable:     exe
		default_voice:  voice
		ffmpeg_exe:     ffmpeg_exe
		config_path:    config_path
		tokenizer_path: tokenizer_path
		weights_path:   weights_path
		config_key:     tts_config_key(cfg)
	}
}

fn validate_whisper_asr_backend(cfg AsrBackendConfig) !AsrBackend {
	model_path := cfg.model_path.trim_space()
	if model_path.len == 0 {
		return error('ASR Whisper checkpoint not found: set ESV_ASR_MODEL to a local whisper.cpp model file')
	}
	if !os.is_file(model_path) || os.file_size(model_path) == 0 {
		return error('ASR Whisper checkpoint not found or empty')
	}
	mut exe := cfg.executable.trim_space()
	if exe.len == 0 {
		exe = find_whisper_executable()!
	}
	if !os.is_executable(exe) {
		return error('ASR Whisper runtime is not executable')
	}
	ffmpeg_exe := resolve_audio_ffmpeg(cfg.ffmpeg_exe)!
	threads := if cfg.threads > 0 && cfg.threads <= 64 { cfg.threads } else { 4 }
	lang_raw := if cfg.default_language.trim_space().len > 0 {
		cfg.default_language.trim_space()
	} else {
		'en'
	}
	lang := validate_asr_language(lang_raw)!
	return AsrBackend{
		kind:             .whisper_cpp
		executable:       exe
		model_path:       model_path
		default_language: lang
		threads:          threads
		ffmpeg_exe:       ffmpeg_exe
		config_key:       asr_config_key(cfg)
	}
}

fn validate_audio_output(samples []f32, sample_rate int, max_seconds f64) ![]f32 {
	if samples.len == 0 {
		return error('decoded audio has no samples')
	}
	if f64(samples.len) / f64(sample_rate) > max_seconds {
		return error('decoded audio exceeds duration limit')
	}
	return samples
}

fn decode_wav_to_samples_at_rate(raw []u8, requested_rate int, ffmpeg_exe string, tmp_dir string, stem string) ![]f32 {
	wav := parse_riff_wav(raw)!
	if wav.sample_rate == requested_rate {
		return validate_audio_output(wav.samples, requested_rate, tts_max_output_seconds)
	}
	in_path := os.join_path(tmp_dir, '${stem}_in.wav')
	out_path := os.join_path(tmp_dir, '${stem}_out.wav')
	write_temp_file_exclusive(in_path, raw)!
	precreate_output_file(out_path)!
	res := run_native_cmd(ffmpeg_exe, [
		'-y',
		'-nostdin',
		'-hide_banner',
		'-loglevel',
		'error',
		'-i',
		in_path,
		'-ar',
		'${requested_rate}',
		'-ac',
		'1',
		'-f',
		'wav',
		out_path,
	], 30000)!
	if res.timed_out {
		return error('audio resampling timed out')
	}
	if res.overflow {
		return error('audio resampling output exceeded limit')
	}
	if res.code != 0 {
		return error('audio resampling failed')
	}
	out_bytes := read_audio_artifact_bounded(out_path, wav_max_output_bytes, false)!
	resampled := parse_riff_wav(out_bytes)!
	if resampled.sample_rate != requested_rate {
		return error('audio resampling produced unexpected sample rate')
	}
	return validate_audio_output(resampled.samples, requested_rate, tts_max_output_seconds)
}

fn synthesize_espeak_tts(backend TtsBackend, text string, voice_in string, sample_rate int, speed f64) ![]f32 {
	voice := resolve_tts_voice(voice_in, backend.default_voice)!
	tmp := create_audio_tmp_dir('tts')!
	defer {
		remove_audio_tmp_dir(tmp)
	}
	text_path := os.join_path(tmp.path, 'input.txt')
	write_temp_file_exclusive(text_path, text.bytes())!
	raw_path := os.join_path(tmp.path, 'espeak_raw.wav')
	precreate_output_file(raw_path)!
	wpm := int(tts_espeak_default_wpm * speed + 0.5)
	if wpm < tts_espeak_min_wpm || wpm > tts_espeak_max_wpm {
		return error('TTS speed out of espeak-ng range')
	}
	mut args := []string{}
	if backend.data_dir.len > 0 {
		args << '--path=' + backend.data_dir
	}
	args << '-v'
	args << voice
	args << '-s'
	args << '${wpm}'
	args << '-f'
	args << text_path
	args << '-w'
	args << raw_path
	res := run_native_cmd(backend.executable, args, 20000)!
	if res.timed_out {
		return error('espeak-ng TTS synthesis timed out')
	}
	if res.overflow {
		return error('espeak-ng TTS synthesis output exceeded limit')
	}
	if res.code != 0 {
		return error('espeak-ng TTS synthesis backend failed')
	}
	if !os.is_file(raw_path) {
		return error('espeak-ng TTS synthesis produced no WAV output')
	}
	raw := read_audio_artifact_bounded(raw_path, wav_max_output_bytes, false)!
	return decode_wav_to_samples_at_rate(raw, sample_rate, backend.ffmpeg_exe, tmp.path, 'espeak_resampled')!
}

fn synthesize_lfm3_omni_tts(backend TtsBackend, text string, voice_in string, sample_rate int, speed f64) ![]f32 {
	voice := resolve_tts_voice(voice_in, backend.default_voice)!
	tmp := create_audio_tmp_dir('tts')!
	defer {
		remove_audio_tmp_dir(tmp)
	}
	text_path := os.join_path(tmp.path, 'input.txt')
	write_temp_file_exclusive(text_path, text.bytes())!
	out_path := os.join_path(tmp.path, 'lfm3_out.wav')
	precreate_output_file(out_path)!
	args := [
		'--model-dir',
		backend.model_dir,
		'--text-file',
		text_path,
		'--voice',
		voice,
		'--sample-rate',
		'${sample_rate}',
		'--speed',
		'${speed:.4f}',
		'--out-wav',
		out_path,
	]
	res := run_native_cmd(backend.executable, args, audio_native_max_timeout_ms)!
	if res.timed_out {
		return error('LFM3-Omni TTS inference timed out')
	}
	if res.overflow {
		return error('LFM3-Omni TTS inference output exceeded limit')
	}
	if res.code != 0 {
		return error('LFM3-Omni TTS inference backend failed')
	}
	if !os.is_file(out_path) {
		return error('LFM3-Omni TTS runtime produced no WAV output')
	}
	raw := read_audio_artifact_bounded(out_path, wav_max_output_bytes, false)!
	return decode_wav_to_samples_at_rate(raw, sample_rate, backend.ffmpeg_exe, tmp.path, 'lfm3_resampled')!
}

fn audio_voiced_frame_count(samples []f32, frame_len int, hop int) int {
	if samples.len == 0 {
		return 0
	}
	total := if samples.len >= frame_len { 1 + (samples.len - frame_len) / hop } else { 1 }
	mut voiced := 0
	for f in 0 .. total {
		start := f * hop
		mut acc := 0.0
		mut n := 0
		for i in 0 .. frame_len {
			idx := start + i
			if idx < samples.len {
				acc += f64(samples[idx]) * f64(samples[idx])
				n++
			}
		}
		rms := if n > 0 { math.sqrt(acc / f64(n)) } else { 0.0 }
		if rms > 0.001 {
			voiced++
		}
	}
	return voiced
}

fn sanitize_asr_transcript(text string) string {
	return sanitize_media_placeholders(text).trim_space()
}

fn transcribe_with_whisper_backend(backend AsrBackend, raw []u8, lang_in string, duration_sec f64, voiced_frames int, total_frames int, input_sample_rate int, include_mel bool) !AudioAsrResult {
	lang := validate_asr_language(if lang_in.trim_space().len > 0 {
		lang_in
	} else {
		backend.default_language
	})!
	tmp := create_audio_tmp_dir('asr')!
	defer {
		remove_audio_tmp_dir(tmp)
	}
	samples_16k := decode_wav_to_samples_at_rate(raw, asr_sample_rate, backend.ffmpeg_exe,
		tmp.path, 'asr_resampled')!
	canonical_wav := encode_riff_wav_pcm16(samples_16k, asr_sample_rate)
	wav_path := os.join_path(tmp.path, 'input.wav')
	write_temp_file_exclusive(wav_path, canonical_wav)!
	out_prefix := os.join_path(tmp.path, 'transcript')
	txt_path := out_prefix + '.txt'
	precreate_output_file(txt_path)!
	res := run_native_cmd(backend.executable, [
		'-m',
		backend.model_path,
		'-f',
		wav_path,
		'-l',
		lang,
		'-otxt',
		'-of',
		out_prefix,
		'-t',
		'${backend.threads}',
	], audio_native_max_timeout_ms)!
	if res.timed_out {
		return error('whisper.cpp ASR transcription timed out')
	}
	if res.overflow {
		return error('whisper.cpp ASR transcription output exceeded limit')
	}
	if res.code != 0 {
		return error('whisper.cpp ASR transcription backend failed')
	}
	txt_bytes := read_audio_artifact_bounded(txt_path, wav_max_transcript_bytes, true)!
	mut mel_frames := 0
	mut mel_rms := 0.0
	if include_mel {
		canonical_wav_view := WavAudio{
			sample_rate:     16000
			channels:        1
			bits_per_sample: 16
			samples:         samples_16k
		}
		dmel := compute_slaney_log_mel_dmel(canonical_wav_view, 80, 256, 128)!
		mel_frames = dmel.num_frames
		mel_rms = dmel.rms_energy
	}
	return AudioAsrResult{
		text:          sanitize_asr_transcript(txt_bytes.bytestr())
		language:      lang
		duration_sec:  duration_sec
		sample_rate:   input_sample_rate
		voiced_frames: voiced_frames
		total_frames:  total_frames
		mel_frames:    mel_frames
		mel_rms:       mel_rms
	}
}
