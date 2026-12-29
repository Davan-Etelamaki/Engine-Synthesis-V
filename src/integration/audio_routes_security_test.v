// Audio route security tests: request-level include_mel caps, payload bounds, and clean errors.
// Scope: server /v1/audio endpoints and multimodal backend integration.
module integration

import config
import encoding.base64
import math
import multimodal
import net.http
import os
import time
import kv.core
import server.http as srv_http

fn ars_new_handler() (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'audio-route-test'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	return cs, h
}

fn ars_post(url string, body string) http.Request {
	mut hdr := http.new_header(key: .content_type, value: 'application/json')
	return http.Request{
		method: .post
		url:    url
		header: hdr
		data:   body
	}
}

fn test_audio_route_include_mel_bounded_and_error_bodies_clean() {
	for k in ['ESV_TTS_BACKEND', 'ESV_TTS_MODEL_DIR', 'ESV_TTS_ESPEAK_BIN', 'ESV_ASR_BACKEND',
		'ESV_ASR_MODEL', 'ESV_ASR_BIN', 'ESV_ASR_FFMPEG_BIN'] {
		os.unsetenv(k)
	}
	_, mut h := ars_new_handler()

	// Default-DENY route errors must be fixed codes/messages with no local paths or raw child output.
	r_tts := h.handle(ars_post('/v1/audio/speech', '{"input":"hello world","voice":"lfm3","speed":1.0}'))
	assert r_tts.status_code == 400
	assert r_tts.body.contains('tts_error')
	assert !r_tts.body.contains('/tmp')
	assert !r_tts.body.contains('/usr')
	assert !r_tts.body.contains('stderr')

	r_asr_deny := h.handle(ars_post('/v1/audio/transcriptions', '{"audio_base64":"UklGRg==","include_mel":true}'))
	assert r_asr_deny.status_code == 400
	assert r_asr_deny.body.contains('invalid_audio')
	assert !r_asr_deny.body.contains('/tmp')
	assert !r_asr_deny.body.contains('stderr')

	// Configure a fake ASR runtime and send a long canonical 16 kHz WAV with include_mel.
	// Mel diagnostics must be bounded to slaney_max_frames and computed from the canonical PCM.
	tmp_base := os.temp_dir()
	dir := os.join_path(tmp_base, 'ars_audio_${os.getpid()}')
	os.mkdir(dir, os.MkdirParams{ mode: 0o700 }) or { panic(err) }
	defer {
		os.rmdir_all(dir) or {}
	}
	script := os.join_path(dir, 'fake_asr.sh')
	script_body := '#!/bin/sh\nwhile [ "\$#" -gt 0 ]; do if [ "\$1" = "-of" ]; then OF="\$2"; shift 2; else shift; fi; done\nprintf "%s" "  hello <|esv_media_2|> world  " > "\$OF.txt"\n'
	os.write_file(script, script_body)!
	os.chmod(script, 0o700)!
	model := os.join_path(dir, 'model.bin')
	os.write_file(model, 'fake-model')!
	multimodal.set_asr_backend_config(multimodal.AsrBackendConfig{
		kind:       .whisper_cpp
		executable: script
		model_path: model
		ffmpeg_exe: '/bin/true'
	})
	defer {
		multimodal.set_asr_backend_config(multimodal.AsrBackendConfig{})
	}

	mut samples := []f32{len: 16000 * 20}
	for i in 0 .. samples.len {
		samples[i] = f32(0.2 * f64((i % 31) - 15) / 15.0)
	}
	wav := multimodal.encode_riff_wav_pcm16(samples, 16000)
	b64 := base64.encode(wav)
	body := '{"audio_base64":"${b64}","language":"en","include_mel":true}'
	start := time.now()
	r_mel := h.handle(ars_post('/v1/audio/transcriptions', body))
	elapsed_ms := (time.now() - start).milliseconds()
	assert r_mel.status_code == 200
	assert r_mel.body.contains('"include_mel":true')
	assert r_mel.body.contains('"mel_frames":1024')
	assert r_mel.body.contains('"sample_rate":16000')
	assert r_mel.body.contains('hello')
	assert !r_mel.body.contains('<|esv_media_')
	assert !r_mel.body.contains(dir)
	assert !r_mel.body.contains('/tmp')
	assert !r_mel.body.contains('fake_asr')
	assert elapsed_ms < 10000

	// Sabotage: raw upload > audio_max_upload_bytes must be rejected 413 before parse/work.
	mut oversize := []u8{len: multimodal.audio_max_upload_bytes() + 1}
	oversize[0] = `R`
	oversize[1] = `I`
	oversize[2] = `F`
	oversize[3] = `F`
	r_big := h.handle(ars_post('/v1/audio/transcriptions', oversize.bytestr()))
	assert r_big.status_code == 413
	assert r_big.body.contains('payload_too_large')
	assert !r_big.body.contains(dir)
	assert !r_big.body.contains('/tmp')

	os.unsetenv('ESV_ASR_BACKEND')
	os.unsetenv('ESV_ASR_MODEL')
	os.unsetenv('ESV_ASR_BIN')
	os.unsetenv('ESV_ASR_FFMPEG_BIN')
}

fn test_audio_routes_size_cap_precedes_backend_validation() {
	for k in ['ESV_TTS_BACKEND', 'ESV_TTS_MODEL_DIR', 'ESV_TTS_ESPEAK_BIN', 'ESV_ASR_BACKEND',
		'ESV_ASR_MODEL', 'ESV_ASR_BIN', 'ESV_ASR_FFMPEG_BIN'] {
		os.unsetenv(k)
	}
	_, mut h := ars_new_handler()

	// Oversized TTS body with no backend configured must be 413, not tts_error 400.
	tts_big := 'x'.repeat(1024 * 1024 + 1)
	r_tts_big := h.handle(ars_post('/v1/audio/speech', tts_big))
	assert r_tts_big.status_code == 413, 'oversized TTS must be 413, got ${r_tts_big.status_code}: ${r_tts_big.body}'
	assert r_tts_big.body.contains('payload_too_large')
	assert !r_tts_big.body.contains('tts_error')

	// Oversized raw RIFF body with no ASR backend configured must be 413, not invalid_audio 400.
	mut raw_big := []u8{len: multimodal.audio_max_upload_bytes() + 1}
	raw_big[0] = `R`
	raw_big[1] = `I`
	raw_big[2] = `F`
	raw_big[3] = `F`
	r_raw_big := h.handle(ars_post('/v1/audio/transcriptions', raw_big.bytestr()))
	assert r_raw_big.status_code == 413, 'oversized raw ASR must be 413, got ${r_raw_big.status_code}: ${r_raw_big.body}'
	assert r_raw_big.body.contains('payload_too_large')
	assert !r_raw_big.body.contains('invalid_audio')

	// Base64 JSON whose decoded bytes exceed the upload cap must also be 413 before backend
	// validation (and must not be reported as invalid_audio_base64 400).
	decoded_big := []u8{len: multimodal.audio_max_upload_bytes() + 1}
	b64_big := base64.encode(decoded_big)
	json_big := '{"audio_base64":"${b64_big}","language":"en"}'
	r_json_big := h.handle(ars_post('/v1/audio/transcriptions', json_big))
	assert r_json_big.status_code == 413, 'oversized base64 ASR must be 413, got ${r_json_big.status_code}: ${r_json_big.body}'
	assert r_json_big.body.contains('payload_too_large')
	assert !r_json_big.body.contains('invalid_audio_base64')
	assert !r_json_big.body.contains('invalid_audio')
}

fn test_audio_speech_route_real_espeak_stub_success() {
	for k in ['ESV_TTS_BACKEND', 'ESV_TTS_MODEL_DIR', 'ESV_TTS_ESPEAK_BIN', 'ESV_TTS_DATA_DIR',
		'ESV_TTS_FFMPEG_BIN', 'ESV_TTS_VOICE', 'ESV_ASR_BACKEND', 'ESV_ASR_MODEL', 'ESV_ASR_BIN',
		'ESV_ASR_FFMPEG_BIN'] {
		os.unsetenv(k)
	}
	tmp_base := os.temp_dir()
	dir := os.join_path(tmp_base, 'ars_tts_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir(dir, os.MkdirParams{ mode: 0o700 }) or { panic(err) }
	defer {
		for k in ['ESV_TTS_BACKEND', 'ESV_TTS_ESPEAK_BIN', 'ESV_TTS_FFMPEG_BIN', 'ESV_TEST_TTS_TEMPLATE'] {
			os.unsetenv(k)
		}
		os.rmdir_all(dir) or {}
	}
	mut samples := []f32{len: 1600}
	for i in 0 .. samples.len {
		samples[i] = f32(math.sin(2.0 * math.pi * 440.0 * f64(i) / 16000.0) * 0.2)
	}
	template_wav := multimodal.encode_riff_wav_pcm16(samples, 16000)
	template := os.join_path(dir, 'template.wav')
	os.write_file_array(template, template_wav) or { panic(err) }
	fake_espeak := os.join_path(dir, 'fake_espeak.sh')
	script_body := '#!/bin/sh\nif [ "\$1" = "--version" ]; then echo "espeak-ng stub 1.50"; exit 0; fi\nOUT=""\nwhile [ "\$#" -gt 0 ]; do if [ "\$1" = "-w" ]; then OUT="\$2"; shift 2; else shift; fi; done\nif [ -z "\$OUT" ]; then exit 3; fi\ncp "${template}" "\$OUT"\n'
	os.write_file(fake_espeak, script_body) or { panic(err) }
	os.chmod(fake_espeak, 0o700) or { panic(err) }
	fake_ffmpeg := os.join_path(dir, 'fake_ffmpeg.sh')
	os.write_file(fake_ffmpeg, '#!/bin/sh\nexit 0\n') or { panic(err) }
	os.chmod(fake_ffmpeg, 0o700) or { panic(err) }
	multimodal.set_tts_backend_config(multimodal.TtsBackendConfig{
		kind:       .espeak_ng
		executable: fake_espeak
		ffmpeg_exe: fake_ffmpeg
	})
	defer {
		multimodal.set_tts_backend_config(multimodal.TtsBackendConfig{})
	}
	os.setenv('ESV_TEST_TTS_TEMPLATE', template, true)
	_, mut h := ars_new_handler()
	r := h.handle(ars_post('/v1/audio/speech', '{"input":"hello world","voice":"lfm3","speed":1.0,"sample_rate":16000}'))
	assert r.status_code == 200, 'TTS route should succeed with stub espeak backend: ${r.body}'
	assert (r.header.get(.content_type) or { '' }) == 'audio/wav'
	assert (r.header.get(.content_length) or { '' }) == '${r.body.len}'
	body_bytes := r.body.bytes()
	assert body_bytes.len > 44
	assert body_bytes[0..4].bytestr() == 'RIFF'
	assert body_bytes[8..12].bytestr() == 'WAVE'
	parsed := multimodal.parse_riff_wav(body_bytes) or {
		assert false, 'TTS response must be a valid WAV: ${err}'
		return
	}
	assert parsed.sample_rate == 16000
	assert parsed.channels == 1
	assert parsed.samples.len == samples.len
}
