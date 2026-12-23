// Audio TTS/ASR backend unit tests: real probes, fail-closed bounds, and security invariants.
// Scope: multimodal audio synthesis/transcription backend layer.
module multimodal

import math
import os
import time

fn test_asr_transcript_media_placeholders_sanitized() {
	clean := sanitize_asr_transcript('  hello <|esv_media_0|> world <|esv_media_41|>  ')
	assert !clean.contains('<|esv_media_')
	assert clean.starts_with('hello')
	assert clean.ends_with('world')
	assert clean.contains('hello')
	assert clean.contains('world')

	malformed := sanitize_asr_transcript('before <|esv_media_abc|> after')
	assert !malformed.contains('<|esv_media_')
	assert malformed.contains('before')
	assert malformed.contains('after')

	empty := sanitize_asr_transcript('   <|esv_media_7|>   ')
	assert empty.len == 0
}

fn test_tts_speed_range_aligned_with_espeak() {
	validate_tts_speed(0.5) or {
		assert false, 'speed 0.5 must be accepted'
		return
	}
	validate_tts_speed(2.5) or {
		assert false, 'speed 2.5 must be accepted'
		return
	}
	if _ := validate_tts_speed(4.0) {
		assert false, 'speed 4.0 exceeds espeak-ng capability and must be rejected'
	}
	if _ := validate_tts_speed(0.25) {
		assert false, 'speed 0.25 exceeds espeak-ng capability and must be rejected'
	}
	if _ := validate_tts_speed(math.nan()) {
		assert false, 'NaN speed must be rejected'
	}
	if _ := validate_tts_speed(math.inf(1)) {
		assert false, 'Inf speed must be rejected'
	}
}

fn test_run_native_cmd_timeout_overflow_and_drain() {
	// Drain both merged streams and report exit code 0.
	drained := run_native_cmd('/bin/sh', ['-c', 'printf abc; printf def 1>&2; exit 0'], 3000)!
	assert drained.code == 0
	assert !drained.timed_out && !drained.overflow
	assert drained.output.contains('abc')
	assert drained.output.contains('def')

	// Timeout path kills the process group and returns within a bounded window.
	start := time.now()
	timed := run_native_cmd('/bin/sh', ['-c', 'sleep 10'], 150)!
	elapsed_ms := (time.now() - start).milliseconds()
	assert timed.timed_out
	assert timed.code == -1
	assert elapsed_ms < 4000

	// Output beyond the native cap is killed and bounded, never buffered whole.
	overflowed := run_native_cmd('/bin/sh', [
		'-c',
		'i=0; while [ \$i -lt 20000 ]; do printf 0123456789; i=\$((i+1)); done',
	], 5000)!
	assert overflowed.overflow
	assert overflowed.code == -1
	assert overflowed.output.len <= audio_native_output_cap

	// Launch failure is a clean fixed error, never raw paths/child output.
	if res := run_native_cmd('/definitely/not/an/audio/tool', [], 500) {
		assert false, 'missing executable must fail: ${res}'
	} else {
		assert !err.msg().contains('/definitely')
	}
}

fn test_audio_temp_files_exclusive_fd_verified_and_recursive_cleanup() {
	tmp := create_audio_tmp_dir('test_sec')!
	st := os.lstat(tmp.path)!
	assert st.get_filetype() == .directory
	assert st.uid == u32(os.getuid())
	assert (st.mode & 0o077) == 0

	path := os.join_path(tmp.path, 'artifact.bin')
	write_temp_file_exclusive(path, 'abcdef'.bytes())!
	fst := os.lstat(path)!
	assert fst.get_filetype() == .regular
	assert fst.uid == u32(os.getuid())
	assert (fst.mode & 0o077) == 0
	// Exclusive create must refuse an existing file.
	if _ := write_temp_file_exclusive(path, 'again'.bytes()) {
		assert false
	}
	// Bounded read verifies regular file, ownership/mode, size and content.
	read := read_audio_artifact_bounded(path, 6, false)!
	assert read.bytestr() == 'abcdef'
	if _ := read_audio_artifact_bounded(path, 5, false) {
		assert false, 'oversize artifact must be rejected before full read'
	}

	// Symlink is rejected by O_NOFOLLOW and never followed.
	link := os.join_path(tmp.path, 'link.bin')
	os.symlink(path, link)!
	if _ := read_audio_artifact_bounded(link, 64, false) {
		assert false, 'symlink artifact must be rejected'
	}
	// Empty file is rejected unless explicitly allowed.
	empty := os.join_path(tmp.path, 'empty.bin')
	precreate_output_file(empty)!
	if _ := read_audio_artifact_bounded(empty, 64, false) {
		assert false, 'empty artifact must be rejected'
	}
	empty_bytes := read_audio_artifact_bounded(empty, 64, true)!
	assert empty_bytes.len == 0

	// Precreate refuses existing files and symlinks.
	if _ := precreate_output_file(empty) {
		assert false, 'precreate must be exclusive'
	}
	if _ := precreate_output_file(link) {
		assert false, 'precreate must not accept a symlink path'
	}

	// Recursive cleanup removes nested owned directories and entries.
	nested := os.join_path(tmp.path, 'nested')
	os.mkdir(nested, os.MkdirParams{ mode: 0o700 })!
	nested_file := os.join_path(nested, 'inner.bin')
	write_temp_file_exclusive(nested_file, 'inner'.bytes())!
	remove_audio_tmp_dir(tmp)
	assert !os.exists(tmp.path)

	// Unverified permissions cause loud cleanup refusal (no silent delete).
	bad := create_audio_tmp_dir('test_badperm')!
	os.chmod(bad.path, 0o755)!
	remove_audio_tmp_dir(bad)
	assert os.exists(bad.path)
	os.chmod(bad.path, 0o700)!
	remove_audio_tmp_dir(bad)
	assert !os.exists(bad.path)
}

fn test_audio_registry_default_deny_and_unload_clears_stale_backend() {
	for k in ['ESV_TTS_BACKEND', 'ESV_TTS_MODEL_DIR', 'ESV_TTS_ESPEAK_BIN', 'ESV_ASR_BACKEND',
		'ESV_ASR_MODEL', 'ESV_ASR_BIN'] {
		os.unsetenv(k)
	}
	assert !(configure_tts_backend_from_env()!)
	assert current_tts_backend().kind == .unloaded
	assert !(configure_asr_backend_from_env()!)
	assert current_asr_backend().kind == .unloaded
	if _ := synthesize_tts_lfm3_wav('hello', '', 16000, 1.0) {
		assert false, 'TTS must default-deny without a backend'
	} else {
		assert err.msg().contains('unsupported')
	}
	if res := transcribe_audio_wav([], '') {
		assert false, 'ASR must default-deny without a backend: ${res}'
	} else {
		assert err.msg().contains('unsupported')
	}

	// Load espeak when present, then unload via env and ensure stale registry is cleared.
	if os.is_executable('/usr/bin/espeak-ng') && os.is_dir('/usr/lib/x86_64-linux-gnu/espeak-ng-data') {
		os.setenv('ESV_TTS_BACKEND', 'espeak-ng', true)
		os.setenv('ESV_TTS_DATA_DIR', '/usr/lib/x86_64-linux-gnu/espeak-ng-data', true)
		assert configure_tts_backend_from_env()!
		assert current_tts_backend().kind == .espeak_ng
		os.unsetenv('ESV_TTS_BACKEND')
		os.unsetenv('ESV_TTS_DATA_DIR')
		assert !(configure_tts_backend_from_env()!)
		assert current_tts_backend().kind == .unloaded
		if _ := synthesize_tts_lfm3_wav('hello', '', 16000, 1.0) {
			assert false
		} else {
			assert err.msg().contains('unsupported')
		}
	}
}

fn test_canonical_asr_resample_sample_rate_and_mel_caps() {
	// Build a 22050 Hz mono PCM16 WAV so resampling to canonical 16 kHz is exercised.
	mut samples := []f32{len: 22050 * 2}
	for i in 0 .. samples.len {
		samples[i] = f32(math.sin(2.0 * math.pi * 440.0 * f64(i) / 22050.0) * 0.2)
	}
	wav := encode_riff_wav_pcm16(samples, 22050)
	assert wav.len > 100

	ffmpeg_bin := find_ffmpeg_executable() or {
		// Resolve through PATH/standard prefixes; fail closed only when the ASR
		// resampler is genuinely absent from the host.
		assert false, 'ffmpeg is required for ASR resampling tests (PATH or standard location): ${err.msg()}'
		return
	}
	tmp := create_audio_tmp_dir('test_asr')!
	defer {
		remove_audio_tmp_dir(tmp)
	}
	script := os.join_path(tmp.path, 'fake_whisper.sh')
	script_body := '#!/bin/sh\nwhile [ "\$#" -gt 0 ]; do if [ "\$1" = "-of" ]; then OF="\$2"; shift 2; else shift; fi; done\nprintf "%s" " hello <|esv_media_3|> world " > "\$OF.txt"\n'
	os.write_file(script, script_body)!
	os.chmod(script, 0o700)!
	model := os.join_path(tmp.path, 'model.bin')
	os.write_file(model, 'fake-model-for-arg-validation')!
	os.setenv('ESV_ASR_BACKEND', 'whisper-cpp', true)
	os.setenv('ESV_ASR_MODEL', model, true)
	os.setenv('ESV_ASR_BIN', script, true)
	os.setenv('ESV_ASR_FFMPEG_BIN', ffmpeg_bin, true)
	res := transcribe_audio_wav_with_options(wav, '', true)!
	assert res.text == 'hello  world'
	assert res.sample_rate == 22050
	assert res.mel_frames > 0 && res.mel_frames <= slaney_max_frames
	assert res.mel_rms > 0.0
	// Without include_mel no diagnostic frames are reported.
	res_no_mel := transcribe_audio_wav_with_options(wav, '', false)!
	assert res_no_mel.mel_frames == 0
	assert res_no_mel.mel_rms == 0.0
	os.unsetenv('ESV_ASR_BACKEND')
	os.unsetenv('ESV_ASR_MODEL')
	os.unsetenv('ESV_ASR_BIN')
	os.unsetenv('ESV_ASR_FFMPEG_BIN')
}

fn test_slaney_mel_bounded_frames_fft_and_timeout() {
	// Long input: analysis must cap at slaney_max_frames and finish quickly via FFT.
	mut samples := []f32{len: 16000 * 20}
	for i in 0 .. samples.len {
		samples[i] = f32(math.sin(2.0 * math.pi * 440.0 * f64(i) / 16000.0))
	}
	wav := WavAudio{
		sample_rate:     16000
		channels:        1
		bits_per_sample: 16
		samples:         samples
	}
	start := time.now()
	dmel := compute_slaney_log_mel_dmel(wav, 80, 256, 128)!
	elapsed := (time.now() - start).milliseconds()
	assert dmel.num_frames == slaney_max_frames
	assert dmel.log_mel.len == slaney_max_frames * 80
	assert dmel.dmel_codes.len == dmel.log_mel.len
	assert dmel.rms_energy > 0.0
	assert elapsed < 1500

	// Non-power-of-two FFT and oversized band/FFT requests are rejected fail-closed.
	if _ := compute_slaney_log_mel_dmel(wav, 80, 100, 50) {
		assert false, 'non-power-of-two n_fft must be rejected'
	}
	if _ := compute_slaney_log_mel_dmel(wav, slaney_max_n_mels + 1, 256, 128) {
		assert false, 'oversized n_mels must be rejected'
	}
	if _ := compute_slaney_log_mel_dmel(wav, 80, slaney_max_fft * 2, 128) {
		assert false, 'oversized n_fft must be rejected'
	}
}

fn test_fft_power_matches_direct_dft_oracle() {
	n := 64
	mut windowed := []f64{len: n}
	for i in 0 .. n {
		windowed[i] = math.sin(2.0 * math.pi * 3.0 * f64(i) / f64(n)) + 0.25 * math.cos(2.0 * math.pi * 11.0 * f64(i) / f64(n))
	}
	got := fft_power_spectrum(windowed, n, n / 2 + 1)
	for k in 0 .. (n / 2 + 1) {
		mut re := 0.0
		mut im := 0.0
		for j in 0 .. n {
			ang := 2.0 * math.pi * f64(k * j) / f64(n)
			re += windowed[j] * math.cos(ang)
			im -= windowed[j] * math.sin(ang)
		}
		want := (re * re + im * im) / f64(n)
		assert math.abs(got[k] - want) < 1e-6
	}
}

fn test_load_tts_and_asr_backend_entrypoints() {
	// Explicit invalid-kind configurations fail closed through the public loaders.
	if _ := load_tts_backend(TtsBackendConfig{ kind: .unloaded }) {
		assert false, 'unloaded TTS config must be rejected'
	} else {
		assert err.msg().contains('unsupported')
	}
	if _ := load_asr_backend(AsrBackendConfig{ kind: .unloaded }) {
		assert false, 'unloaded ASR config must be rejected'
	} else {
		assert err.msg().contains('unsupported')
	}
	// Real espeak-ng validation when the host runtime is present.
	if os.is_executable('/usr/bin/espeak-ng') && os.is_dir('/usr/lib/x86_64-linux-gnu/espeak-ng-data') {
		tts := load_tts_backend(TtsBackendConfig{
			kind:          .espeak_ng
			executable:    '/usr/bin/espeak-ng'
			data_dir:      '/usr/lib/x86_64-linux-gnu/espeak-ng-data'
			default_voice: 'en-us'
		})!
		assert tts.kind == .espeak_ng
		assert tts.executable == '/usr/bin/espeak-ng'
	}
	// Real whisper backend validation using a fake executable/model and a valid ffmpeg path.
	tmp := create_audio_tmp_dir('test_load')!
	defer {
		remove_audio_tmp_dir(tmp)
	}
	model := os.join_path(tmp.path, 'model.bin')
	os.write_file(model, 'model')!
	fake_bin := os.join_path(tmp.path, 'fake_bin')
	os.write_file(fake_bin, '#!/bin/sh\nexit 0\n')!
	os.chmod(fake_bin, 0o700)!
	ffmpeg := find_ffmpeg_executable() or { '/bin/true' }
	asr := load_asr_backend(AsrBackendConfig{
		kind:       .whisper_cpp
		executable: fake_bin
		model_path: model
		threads:    2
		ffmpeg_exe: ffmpeg
	})!
	assert asr.kind == .whisper_cpp
	assert asr.model_path == model
	assert asr.threads == 2
	assert asr.ffmpeg_exe == ffmpeg
}
