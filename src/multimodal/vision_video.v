module multimodal

import cuda
import math
import os
import time

// Sniff magic bytes of allowed video containers before invoking ffmpeg.
// Rejects HLS/M3U8, ffconcat playlists, and unrecognized formats.
pub fn sniff_video_container_demuxer(raw []u8) !(string, string) {
	if raw.len < 4 {
		return error('video container payload too small (${raw.len} bytes)')
	}
	// Explicitly reject playlist / text-based demuxer smuggling (HLS/M3U8, ffconcat).
	if raw.len >= 7 && raw[0] == `#` && raw[1] == `E` && raw[2] == `X` && raw[3] == `T`
		&& raw[4] == `M` && raw[5] == `3` && raw[6] == `U` {
		return error('blocked playlist container (HLS/M3U8)')
	}
	if raw.len >= 8 && raw[0] == `f` && raw[1] == `f` && raw[2] == `c` && raw[3] == `o`
		&& raw[4] == `n` && raw[5] == `c` && raw[6] == `a` && raw[7] == `t` {
		return error('blocked playlist container (ffconcat)')
	}
	// ISO BMFF (MP4 / MOV / M4V): bytes 4..8 == "ftyp"
	if raw.len >= 12 && raw[4] == `f` && raw[5] == `t` && raw[6] == `y` && raw[7] == `p` {
		return 'mov', 'mov,mp4,m4a,3gp,3g2,mj2'
	}
	// Matroska / WebM EBML header: 0x1A 0x45 0xDF 0xA3
	if raw[0] == 0x1A && raw[1] == 0x45 && raw[2] == 0xDF && raw[3] == 0xA3 {
		return 'matroska', 'matroska,webm'
	}
	// AVI: "RIFF" .... "AVI "
	if raw.len >= 12 && raw[0] == `R` && raw[1] == `I` && raw[2] == `F` && raw[3] == `F`
		&& raw[8] == `A` && raw[9] == `V` && raw[10] == `I` && raw[11] == ` ` {
		return 'avi', 'avi'
	}
	// Ogg container: "OggS"
	if raw[0] == `O` && raw[1] == `g` && raw[2] == `g` && raw[3] == `S` {
		return 'ogg', 'ogg'
	}
	// MPEG-TS: sync byte 0x47 at packet stride 188
	if raw[0] == 0x47 && (raw.len < 189 || raw[188] == 0x47) {
		return 'mpegts', 'mpegts'
	}
	// Animated GIF: GIF87a / GIF89a
	if raw.len >= 6 && raw[0] == `G` && raw[1] == `I` && raw[2] == `F` && raw[3] == `8`
		&& (raw[4] == `7` || raw[4] == `9`) && raw[5] == `a` {
		return 'gif', 'gif'
	}
	return error('unrecognized or disallowed video container magic bytes')
}

// Detect video containers (MP4/MOV/WebM/MKV/AVI/MPEG-TS/Ogg/animated GIF) by MIME type or magic header.
pub fn is_video_container(mime string, raw []u8) bool {
	if _, _ := sniff_video_container_demuxer(raw) {
		return true
	}
	ml := mime.trim_space().to_lower()
	if ml.starts_with('video/') || ml == 'image/gif' {
		return true
	}
	return false
}

fn find_ffmpeg_executable() !string {
	if p := os.find_abs_path_of_executable('ffmpeg') {
		return p
	}
	for cand in ['/usr/bin/ffmpeg', '/usr/local/bin/ffmpeg'] {
		if os.is_executable(cand) {
			return cand
		}
	}
	return error('ffmpeg executable not found on host; install ffmpeg or pass video as frame URL array')
}

fn find_ffprobe_executable() !string {
	if p := os.find_abs_path_of_executable('ffprobe') {
		return p
	}
	for cand in ['/usr/bin/ffprobe', '/usr/local/bin/ffprobe'] {
		if os.is_executable(cand) {
			return cand
		}
	}
	return error('ffprobe executable not found on host')
}

pub struct VideoProbeInfo {
pub:
	width        int
	height       int
	duration_sec f64
	fps          f64
}

pub fn parse_ffprobe_output(text string) !VideoProbeInfo {
	mut w := 0
	mut h := 0
	mut dur := 0.0
	mut fps := 0.0
	for raw_line in text.split_into_lines() {
		line := raw_line.trim_space()
		if line.len == 0 {
			continue
		}
		eq := line.index('=') or { continue }
		key := line[..eq].trim_space()
		val := line[eq + 1..].trim_space()
		if val.len == 0 || val == 'N/A' {
			continue
		}
		match key {
			'width' {
				if w == 0 {
					w = val.int()
				}
			}
			'height' {
				if h == 0 {
					h = val.int()
				}
			}
			'duration' {
				d := val.f64()
				if d > 0.0 && !math.is_nan(d) && !math.is_inf(d, 0) && dur <= 0.0 {
					dur = d
				}
			}
			'r_frame_rate' {
				if fps <= 0.0 {
					if slash := val.index('/') {
						num := val[..slash].f64()
						den := val[slash + 1..].f64()
						if num > 0.0 && den > 0.0 {
							fps = num / den
						}
					} else {
						f := val.f64()
						if f > 0.0 {
							fps = f
						}
					}
				}
			}
			else {}
		}
	}
	if w <= 0 || h <= 0 {
		preview := if text.len > 200 { text[..200] } else { text }
		return error('ffprobe returned invalid video dimensions: ${w}x${h} (out_len=${text.len}, out=${preview})')
	}
	if u64(w) > max_image_dim || u64(h) > max_image_dim || u64(w) * u64(h) > max_image_pixels {
		return error('ffprobe video dimensions exceed safe bounds: ${w}x${h}')
	}
	return VideoProbeInfo{
		width:        w
		height:       h
		duration_sec: dur
		fps:          fps
	}
}

// Compute adaptive FPS so long videos are sampled uniformly across their full duration
// within the `max_frames` budget instead of truncating early.
pub fn compute_adaptive_video_fps(requested_fps f32, duration_sec f64, max_frames int) f32 {
	eff_req := if requested_fps > 0.0 && requested_fps <= 60.0 { requested_fps } else { f32(2.0) }
	limit := if max_frames > 0 && max_frames <= 64 { max_frames } else { 32 }
	if duration_sec > 0.0 && !math.is_nan(duration_sec) && !math.is_inf(duration_sec, 0) {
		est_frames := f64(eff_req) * duration_sec
		if est_frames > f64(limit) {
			capped := f64(limit) / duration_sec
			if capped < 0.05 {
				return f32(0.05)
			}
			return f32(capped)
		}
	}
	return eff_req
}

const ffmpeg_default_timeout_ms = i64(30000)

// Launch a child process via posix_spawnp (zero fork() ENOMEM risk under large CUDA arenas),
// drain BOTH stdout and stderr non-blockingly via poll(), enforce max_stdout_bytes and a
// wall-clock deadline, and SIGKILL on timeout or stdout overflow.
pub fn run_process_posix_spawn_stdout(bin string, args []string, timeout_ms i64, max_stdout_bytes int) !(int, []u8, string) {
	mut out_fds := [2]i32{}
	if C.pipe(&out_fds[0]) != 0 {
		return error('posix_spawnp stdout pipe() failed')
	}
	out_rd := out_fds[0]
	out_wr := out_fds[1]
	mut err_fds := [2]i32{}
	if C.pipe(&err_fds[0]) != 0 {
		C.close(out_rd)
		C.close(out_wr)
		return error('posix_spawnp stderr pipe() failed')
	}
	err_rd := err_fds[0]
	err_wr := err_fds[1]
	defer {
		C.close(out_rd)
		C.close(err_rd)
	}
	out_flags := C.fcntl(out_rd, C.F_GETFL, 0)
	if out_flags >= 0 {
		C.fcntl(out_rd, C.F_SETFL, out_flags | C.O_NONBLOCK)
	}
	err_flags := C.fcntl(err_rd, C.F_GETFL, 0)
	if err_flags >= 0 {
		C.fcntl(err_rd, C.F_SETFL, err_flags | C.O_NONBLOCK)
	}

	mut actions := C.posix_spawn_file_actions_t{}
	if C.posix_spawn_file_actions_init(&actions) != 0 {
		C.close(out_wr)
		C.close(err_wr)
		return error('posix_spawn_file_actions_init failed')
	}
	defer {
		C.posix_spawn_file_actions_destroy(&actions)
	}
	dev_null := '/dev/null'
	_ = C.posix_spawn_file_actions_addopen(&actions, 0, dev_null.str, C.O_RDONLY, u32(0))
	_ = C.posix_spawn_file_actions_adddup2(&actions, out_wr, 1)
	_ = C.posix_spawn_file_actions_adddup2(&actions, err_wr, 2)
	_ = C.posix_spawn_file_actions_addclose(&actions, out_rd)
	_ = C.posix_spawn_file_actions_addclose(&actions, out_wr)
	_ = C.posix_spawn_file_actions_addclose(&actions, err_rd)
	_ = C.posix_spawn_file_actions_addclose(&actions, err_wr)

	mut argv_strs := []string{cap: args.len + 1}
	argv_strs << bin
	for a in args {
		argv_strs << a
	}
	mut c_argv := []&char{len: argv_strs.len + 1, init: unsafe { nil }}
	for i, s in argv_strs {
		c_argv[i] = &char(s.str)
	}

	env_map := os.environ()
	mut env_strs := []string{cap: env_map.len}
	for k, v in env_map {
		env_strs << '${k}=${v}'
	}
	mut c_envp := []&char{len: env_strs.len + 1, init: unsafe { nil }}
	for i, s in env_strs {
		c_envp[i] = &char(s.str)
	}

	mut pid := i32(0)
	spawn_rc := C.posix_spawnp(&pid, &char(bin.str), &actions, unsafe { nil }, c_argv.data, c_envp.data)
	C.close(out_wr)
	C.close(err_wr)
	if spawn_rc != 0 || pid <= 0 {
		return error('posix_spawnp(${bin}) failed (rc=${spawn_rc})')
	}

	eff_timeout_ms := if timeout_ms > 0 { timeout_ms } else { ffmpeg_default_timeout_ms }
	eff_max_out := if max_stdout_bytes > 0 { max_stdout_bytes } else { 64 * 1024 * 1024 }
	start_ms := time.now().unix_milli()
	mut out_buf := []u8{}
	mut err_buf := []u8{}
	mut tmp := [16384]u8{}
	mut status := i32(0)
	mut out_eof := false
	mut err_eof := false

	for {
		if !out_eof {
			for {
				n := C.read(out_rd, &tmp[0], u64(tmp.len))
				if n > 0 {
					if out_buf.len + int(n) > eff_max_out {
						_ = C.kill(pid, C.SIGKILL)
						_ = C.waitpid(pid, &status, 0)
						return error('process ${bin} stdout exceeded ${eff_max_out} byte limit (killed with SIGKILL)')
					}
					for i := 0; i < int(n); i++ {
						out_buf << tmp[i]
					}
					continue
				}
				if n == 0 {
					out_eof = true
				}
				break
			}
		}
		if !err_eof {
			for {
				n := C.read(err_rd, &tmp[0], u64(tmp.len))
				if n > 0 {
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
					continue
				}
				if n == 0 {
					err_eof = true
				}
				break
			}
		}

		w := C.waitpid(pid, &status, C.WNOHANG)
		if w == pid {
			if !out_eof {
				for {
					n := C.read(out_rd, &tmp[0], u64(tmp.len))
					if n <= 0 {
						break
					}
					if out_buf.len + int(n) > eff_max_out {
						return error('process ${bin} stdout exceeded ${eff_max_out} byte limit')
					}
					for i := 0; i < int(n); i++ {
						out_buf << tmp[i]
					}
				}
			}
			if !err_eof {
				for {
					n := C.read(err_rd, &tmp[0], u64(tmp.len))
					if n <= 0 {
						break
					}
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
				}
			}
			rc := if (status & 0x7F) == 0 { int((status >> 8) & 0xFF) } else { int(128 + (status & 0x7F)) }
			return rc, out_buf, err_buf.bytestr().trim_space()
		}
		if w < 0 {
			return error('waitpid(${pid}) failed')
		}

		elapsed_ms := time.now().unix_milli() - start_ms
		if elapsed_ms >= eff_timeout_ms {
			_ = C.kill(pid, C.SIGKILL)
			_ = C.waitpid(pid, &status, 0)
			return error('process ${bin} timed out after ${eff_timeout_ms}ms (killed with SIGKILL)')
		}
		rem_ms := eff_timeout_ms - elapsed_ms
		wait_slice := if rem_ms < 25 { i32(rem_ms) } else { i32(25) }
		mut pfds := [2]C.pollfd{}
		pfds[0] = C.pollfd{
			fd:     if out_eof { i32(-1) } else { out_rd }
			events: i16(C.POLLIN)
		}
		pfds[1] = C.pollfd{
			fd:     if err_eof { i32(-1) } else { err_rd }
			events: i16(C.POLLIN)
		}
		_ = C.poll(&pfds[0], u64(2), wait_slice)
	}
	return error('unreachable')
}

pub fn probe_video_container(in_path string, demuxer string, fmt_whitelist string) !VideoProbeInfo {
	ffprobe_bin := find_ffprobe_executable()!
	rc, out_bytes, err_msg := run_process_posix_spawn_stdout(ffprobe_bin, [
		'-hide_banner',
		'-loglevel',
		'error',
		'-protocol_whitelist',
		'file,pipe',
		'-format_whitelist',
		fmt_whitelist,
		'-f',
		demuxer,
		'-select_streams',
		'v:0',
		'-show_entries',
		'stream=width,height,r_frame_rate,duration:format=duration',
		'-of',
		'default=noprint_wrappers=1',
		in_path,
	], ffmpeg_default_timeout_ms, 65536)!
	if rc != 0 {
		return error('ffprobe failed (rc=${rc}): ${err_msg}')
	}
	return parse_ffprobe_output(out_bytes.bytestr())
}

// Launch a child process via posix_spawnp (zero fork() ENOMEM risk under large CUDA arenas),
// drain stderr non-blockingly via poll(), enforce a wall-clock deadline, and SIGKILL on timeout.
fn run_process_posix_spawn(bin string, args []string, timeout_ms i64) !(int, string) {
	mut pipe_fds := [2]i32{}
	if C.pipe(&pipe_fds[0]) != 0 {
		return error('posix_spawnp pipe() failed')
	}
	rd_fd := pipe_fds[0]
	wr_fd := pipe_fds[1]
	defer {
		C.close(rd_fd)
	}
	// Set read end non-blocking so parent drains stderr without blocking.
	flags := C.fcntl(rd_fd, C.F_GETFL, 0)
	if flags >= 0 {
		C.fcntl(rd_fd, C.F_SETFL, flags | C.O_NONBLOCK)
	}

	mut actions := C.posix_spawn_file_actions_t{}
	if C.posix_spawn_file_actions_init(&actions) != 0 {
		C.close(wr_fd)
		return error('posix_spawn_file_actions_init failed')
	}
	defer {
		C.posix_spawn_file_actions_destroy(&actions)
	}
	dev_null := '/dev/null'
	_ = C.posix_spawn_file_actions_addopen(&actions, 0, dev_null.str, C.O_RDONLY, u32(0))
	_ = C.posix_spawn_file_actions_addopen(&actions, 1, dev_null.str, C.O_WRONLY, u32(0))
	_ = C.posix_spawn_file_actions_adddup2(&actions, wr_fd, 2)
	_ = C.posix_spawn_file_actions_addclose(&actions, rd_fd)
	_ = C.posix_spawn_file_actions_addclose(&actions, wr_fd)

	mut argv_strs := []string{cap: args.len + 1}
	argv_strs << bin
	for a in args {
		argv_strs << a
	}
	mut c_argv := []&char{len: argv_strs.len + 1, init: unsafe { nil }}
	for i, s in argv_strs {
		c_argv[i] = &char(s.str)
	}

	env_map := os.environ()
	mut env_strs := []string{cap: env_map.len}
	for k, v in env_map {
		env_strs << '${k}=${v}'
	}
	mut c_envp := []&char{len: env_strs.len + 1, init: unsafe { nil }}
	for i, s in env_strs {
		c_envp[i] = &char(s.str)
	}

	mut pid := i32(0)
	spawn_rc := C.posix_spawnp(&pid, &char(bin.str), &actions, unsafe { nil }, c_argv.data, c_envp.data)
	C.close(wr_fd)
	if spawn_rc != 0 || pid <= 0 {
		return error('posix_spawnp(${bin}) failed (rc=${spawn_rc})')
	}

	eff_timeout_ms := if timeout_ms > 0 { timeout_ms } else { ffmpeg_default_timeout_ms }
	start_ms := time.now().unix_milli()
	mut err_buf := []u8{}
	mut tmp := [1024]u8{}
	mut status := i32(0)
	mut rd_eof := false

	for {
		// Drain any available stderr bytes (bounded to 16 KiB).
		if !rd_eof {
			for {
				n := C.read(rd_fd, &tmp[0], u64(tmp.len))
				if n > 0 {
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
					continue
				}
				if n == 0 {
					rd_eof = true
				}
				break
			}
		}

		w := C.waitpid(pid, &status, C.WNOHANG)
		if w == pid {
			// Final non-blocking stderr drain after child exit.
			if !rd_eof {
				for {
					n := C.read(rd_fd, &tmp[0], u64(tmp.len))
					if n <= 0 {
						break
					}
					if err_buf.len < 16384 {
						take := if err_buf.len + int(n) <= 16384 { int(n) } else { 16384 - err_buf.len }
						for i := 0; i < take; i++ {
							err_buf << tmp[i]
						}
					}
				}
			}
			rc := if (status & 0x7F) == 0 { int((status >> 8) & 0xFF) } else { int(128 + (status & 0x7F)) }
			return rc, err_buf.bytestr().trim_space()
		}
		if w < 0 {
			return error('waitpid(${pid}) failed')
		}

		elapsed_ms := time.now().unix_milli() - start_ms
		if elapsed_ms >= eff_timeout_ms {
			_ = C.kill(pid, C.SIGKILL)
			_ = C.waitpid(pid, &status, 0)
			return error('process ${bin} timed out after ${eff_timeout_ms}ms (killed with SIGKILL)')
		}
		rem_ms := eff_timeout_ms - elapsed_ms
		wait_slice := if rem_ms < 25 { i32(rem_ms) } else { i32(25) }
		mut pfd := C.pollfd{
			fd:     if rd_eof { i32(-1) } else { rd_fd }
			events: i16(C.POLLIN)
		}
		_ = C.poll(&pfd, u64(1), wait_slice)
	}
	return error('unreachable')
}

// Extract up to `max_frames` raw RGB24 frames directly over ffmpeg stdout pipe (zero temp PNG files)
// using hardened posix_spawnp + ffprobe adaptive FPS capping. Returns (frames, effective_fps).
pub fn extract_video_container_frames_with_fps(mime string, raw []u8, fps f32, max_frames int) !([]DecodedImage, f32) {
	if raw.len < 8 {
		return error('video container payload too small (${raw.len} bytes)')
	}
	demuxer, fmt_whitelist := sniff_video_container_demuxer(raw)!
	ffmpeg_bin := find_ffmpeg_executable()!
	req_fps := if fps > 0.0 && fps <= 60.0 { fps } else { f32(2.0) }
	limit := if max_frames > 0 && max_frames <= 64 { max_frames } else { 32 }

	tmp_dir := os.join_path(os.temp_dir(), 'esv_vid_${os.getpid()}_${time.now().unix_nano()}')
	os.mkdir_all(tmp_dir) or { return error('failed to create video temp dir: ${err}') }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	ext := match demuxer {
		'matroska' { if mime.contains('webm') { '.webm' } else { '.mkv' } }
		'gif' { '.gif' }
		'avi' { '.avi' }
		'mpegts' { '.ts' }
		'ogg' { '.ogg' }
		else { '.mp4' }
	}
	in_path := os.join_path(tmp_dir, 'input${ext}')
	os.write_file_array(in_path, raw) or { return error('failed to write video temp file: ${err}') }

	probe := probe_video_container(in_path, demuxer, fmt_whitelist)!
	eff_fps := compute_adaptive_video_fps(req_fps, probe.duration_sec, limit)

	frame_bytes_u64 := u64(probe.width) * u64(probe.height) * 3
	max_out_u64 := frame_bytes_u64 * u64(limit) + 4096
	if frame_bytes_u64 == 0 || max_out_u64 > u64(512 * 1024 * 1024) {
		return error('video RGB24 pipe buffer exceeds 512 MiB cap (${probe.width}x${probe.height} x ${limit})')
	}
	frame_bytes := int(frame_bytes_u64)

	rc, raw_rgb_stream, err_msg := run_process_posix_spawn_stdout(ffmpeg_bin, [
		'-nostdin',
		'-hide_banner',
		'-loglevel',
		'error',
		'-protocol_whitelist',
		'file,pipe',
		'-format_whitelist',
		fmt_whitelist,
		'-f',
		demuxer,
		'-i',
		in_path,
		'-vf',
		'fps=${eff_fps}',
		'-frames:v',
		'${limit}',
		'-f',
		'rawvideo',
		'-pix_fmt',
		'rgb24',
		'pipe:1',
	], ffmpeg_default_timeout_ms, int(max_out_u64))!
	if rc != 0 {
		return error('ffmpeg RGB24 pipe decode failed (rc=${rc}): ${err_msg}')
	}

	num_frames := raw_rgb_stream.len / frame_bytes
	if num_frames == 0 {
		return error('ffmpeg extracted 0 RGB24 frames from video container')
	}
	mut frames := []DecodedImage{cap: num_frames}
	for i := 0; i < num_frames; i++ {
		off := i * frame_bytes
		frames << DecodedImage{
			mime:     'image/raw-rgb'
			width:    probe.width
			height:   probe.height
			channels: 3
			rgb:      raw_rgb_stream[off..off + frame_bytes].clone()
		}
	}
	return frames, eff_fps
}

// Extract up to `max_frames` RGB frames from a video container using hardened posix_spawnp RGB24 pipe.
fn extract_video_container_frames(mime string, raw []u8, fps f32, max_frames int) ![]DecodedImage {
	frames, _ := extract_video_container_frames_with_fps(mime, raw, fps, max_frames)!
	return frames
}

// Native video frame-pair encoder (temporal_patch_size = 2) with <t s> timestamps,
// 3D temporal-patch LRU cache, and video_token_id = 248057.
pub fn (mut ve VisionEncoder) encode_video_frames_gpu(frame_urls []string, fps f32) !EncodedVideoTokens {
	if frame_urls.len == 0 {
		return error('encode_video_frames_gpu requires at least one frame URL')
	}
	eff_fps := if fps > 0.0 { fps } else { f32(2.0) }
	tp := if ve.vcfg.temporal_patch_size > 0 { ve.vcfg.temporal_patch_size } else { 2 }
	video_tok_id := if ve.vcfg.video_token_id > 0 { ve.vcfg.video_token_id } else { 248057 }

	// Single URL pointing to a video container (MP4/WebM/MKV/AVI/GIF) -> check 3D video LRU cache,
	// else extract raw RGB24 frames via hardened ffprobe + ffmpeg stdout pipe.
	if frame_urls.len == 1 {
		mime0, raw0 := fetch_image_bytes(frame_urls[0])!
		if is_video_container(mime0, raw0) {
			vid_hash := video_container_hash(raw0, eff_fps, 32)
			if cached_vid := ve.cache.get_video_embeds(vid_hash) {
				return cached_vid
			}
			decoded_frames, actual_fps := extract_video_container_frames_with_fps(mime0, raw0, eff_fps, 32)!
			num_pairs := (decoded_frames.len + tp - 1) / tp
			mut frames := []EncodedImageTokens{cap: num_pairs}
			mut timestamps := []f32{cap: num_pairs}
			mut ts_tags := []string{cap: num_pairs}
			mut total_tokens := 0
			for p := 0; p < num_pairs; p++ {
				idx_a := p * tp
				idx_b := if idx_a + 1 < decoded_frames.len { idx_a + 1 } else { idx_a }
				img_a := decoded_frames[idx_a]
				img_b := decoded_frames[idx_b]
				hash_a := fnv1a_hash_bytes(img_a.rgb)
				hash_b := fnv1a_hash_bytes(img_b.rgb)
				pair_hash := video_pair_hash(hash_a, hash_b)
				ts := f32(idx_a) / actual_fps
				timestamps << ts
				ts_tags << format_video_timestamp_tag(ts)
				if cached := ve.cache.get_embeds(pair_hash) {
					frames << cached
					total_tokens += cached.num_tokens
					continue
				}
				if !cuda.is_cuda_enabled() {
					return error('VisionEncoder.encode_video_frames_gpu requires CUDA build (container pair ${p} not in cache)')
				}
				if !ve.vidx.has_vision() {
					return error('model has no vision tower tensors')
				}
				ve.gpu_mu.lock()
				stream := ve.gpu_stream
				patches_f16, grid_t, grid_h, grid_w := preprocess_qwen3_vl_frame_pair(img_a, img_b, ve.vcfg)
				d_patches := cuda.malloc_device(u64(patches_f16.len) * 2) or {
					ve.gpu_mu.unlock()
					return err
				}
				if cuda.memcpy_async(d_patches, patches_f16.data, u64(patches_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
					cuda.free_device(d_patches)
					ve.gpu_mu.unlock()
					return error('H2D copy failed for video container frame-pair patches')
				}
				enc := ve.encode_device_patches_gpu(d_patches, grid_t, grid_h, grid_w, pair_hash, stream) or {
					cuda.free_device(d_patches)
					ve.gpu_mu.unlock()
					return err
				}
				cuda.free_device(d_patches)
				ve.gpu_mu.unlock()
				ve.cache.insert_embeds(pair_hash, enc)
				frames << enc
				total_tokens += enc.num_tokens
			}
			res := EncodedVideoTokens{
				frames:         frames
				timestamps_sec: timestamps
				total_tokens:   total_tokens
				video_token_id: video_tok_id
				timestamp_tags: ts_tags
			}
			ve.cache.insert_video_embeds(vid_hash, res)
			return res
		}
	}

	num_pairs := (frame_urls.len + tp - 1) / tp
	mut frames := []EncodedImageTokens{cap: num_pairs}
	mut timestamps := []f32{cap: num_pairs}
	mut ts_tags := []string{cap: num_pairs}
	mut total_tokens := 0
	mut seq_hashes := []u64{cap: num_pairs}

	for p := 0; p < num_pairs; p++ {
		idx_a := p * tp
		idx_b := if idx_a + 1 < frame_urls.len { idx_a + 1 } else { idx_a }
		mime_a, raw_a := fetch_image_bytes(frame_urls[idx_a])!
		mime_b, raw_b := if idx_b == idx_a {
			mime_a, raw_a
		} else {
			fetch_image_bytes(frame_urls[idx_b])!
		}
		hash_a := fnv1a_hash_bytes(raw_a)
		hash_b := fnv1a_hash_bytes(raw_b)
		pair_hash := video_pair_hash(hash_a, hash_b)
		seq_hashes << pair_hash

		ts := f32(idx_a) / eff_fps
		timestamps << ts
		ts_tags << format_video_timestamp_tag(ts)

		if cached := ve.cache.get_embeds(pair_hash) {
			frames << cached
			total_tokens += cached.num_tokens
			continue
		}

		if !cuda.is_cuda_enabled() {
			return error('VisionEncoder.encode_video_frames_gpu requires CUDA build (pair ${p} not in cache)')
		}
		if !ve.vidx.has_vision() {
			return error('model has no vision tower tensors')
		}

		ve.gpu_mu.lock()
		stream := ve.gpu_stream
		img_a := decode_image_bytes_with_stream(mime_a, raw_a, 0, 0, stream) or {
			ve.gpu_mu.unlock()
			return err
		}
		img_b := if idx_b == idx_a {
			img_a
		} else {
			decode_image_bytes_with_stream(mime_b, raw_b, 0, 0, stream) or {
				ve.gpu_mu.unlock()
				return err
			}
		}
		patches_f16, grid_t, grid_h, grid_w := preprocess_qwen3_vl_frame_pair(img_a, img_b, ve.vcfg)

		d_patches := cuda.malloc_device(u64(patches_f16.len) * 2) or {
			ve.gpu_mu.unlock()
			return err
		}
		if cuda.memcpy_async(d_patches, patches_f16.data, u64(patches_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
			cuda.free_device(d_patches)
			ve.gpu_mu.unlock()
			return error('H2D copy failed for video frame-pair patches')
		}
		enc := ve.encode_device_patches_gpu(d_patches, grid_t, grid_h, grid_w, pair_hash, stream) or {
			cuda.free_device(d_patches)
			ve.gpu_mu.unlock()
			return err
		}
		cuda.free_device(d_patches)
		ve.gpu_mu.unlock()
		ve.cache.insert_embeds(pair_hash, enc)
		frames << enc
		total_tokens += enc.num_tokens
	}

	res := EncodedVideoTokens{
		frames:         frames
		timestamps_sec: timestamps
		total_tokens:   total_tokens
		video_token_id: video_tok_id
		timestamp_tags: ts_tags
	}
	ve.cache.insert_video_embeds(video_sequence_hash(seq_hashes, eff_fps), res)
	return res
}

