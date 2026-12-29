module exlr8

import cuda
import loader.fitq

// EXLR8 GPU decode helpers. These wrap the CUDA trellis/native dequant
// kernels exposed by src/cuda/ffi_codec_sealkv.v and are used by the model
// preload/forward paths (see model.exlr8_weights) to decode trellis tiles and
// native store units on the device instead of duplicating the codec on CPU.

fn exlr8_gpu_codebook_id(cb Exlr8Codebook) int {
	return match cb {
		.mcg { 6 }
		.mul1 { 7 }
		.pmcgx { 8 }
		.pmul1x { 9 }
		.q7x { 10 }
		.mcg_f16 { 11 }
		.mul1_f16 { 12 }
		.pmcgx_f16 { 13 }
		.pmul1x_f16 { 14 }
	}
}

// exlr8_gpu_bits_code maps a tile K4 width and codebook to the kernel's
// bits_code convention: K for 16-bit codebooks, 100+2K for pair codebooks,
// and 200+K4 for q7x.
fn exlr8_gpu_bits_code(k4 int, cb Exlr8Codebook) !int {
	if exlr8_codebook_is_quad(cb) {
		if k4 != 3 && k4 != 4 && k4 != 5 {
			return error('EXLR8: q7x has no width K${f64(k4) / 4.0}')
		}
		return 200 + k4
	}
	if exlr8_codebook_is_pair(cb) {
		if k4 <= 0 || k4 % 2 != 0 {
			return error('EXLR8: pair codebook needs an even K4 width, got ${k4}')
		}
		return 100 + k4 / 2
	}
	if k4 <= 0 || k4 % 4 != 0 {
		return error('EXLR8: 16-bit codebook needs a K4 multiple of 4, got ${k4}')
	}
	return k4 / 4
}

fn exlr8_gpu_num_tiles(raw []u8, k4 int) !int {
	tb := exlr8_tile_bytes(k4)
	if tb <= 0 || raw.len == 0 || raw.len % tb != 0 {
		return error('EXLR8: tile run length ${raw.len} is not a positive multiple of ${tb} bytes')
	}
	return raw.len / tb
}

// exlr8_gpu_tile_dequant_f32 decodes raw trellis tiles into f32 values in
// stream order (n*256 values, not placed into a matrix).
pub fn exlr8_gpu_tile_dequant_f32(raw []u8, k4 int, cb Exlr8Codebook, stream cuda.Stream) ![]f32 {
	if !cuda.is_cuda_enabled() {
		return error('EXLR8 GPU decode requires a CUDA build')
	}
	exlr8_codebook_check_width(k4, cb)!
	n := exlr8_gpu_num_tiles(raw, k4)!
	bits_code := exlr8_gpu_bits_code(k4, cb)!
	cb_id := exlr8_gpu_codebook_id(cb)
	d_in := cuda.malloc_device(u64(raw.len))!
	defer {
		cuda.free_device(d_in)
	}
	d_out := cuda.malloc_device(u64(n) * 256 * 4)!
	defer {
		cuda.free_device(d_out)
	}
	rc := cuda.memcpy_sync(d_in, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('EXLR8 GPU H2D tile copy failed: rc=${rc}')
	}
	mut rc2 := 0
	$if cuda ? {
		rc2 = cuda.exlr8_tile_dequant_f32(d_in, i32(n), i32(bits_code), i32(cb_id), f32(1.0),
			d_out, stream)
	}
	if rc2 != 0 {
		return error('EXLR8 GPU tile dequant f32 failed: rc=${rc2}')
	}
	src := cuda.stream_synchronize(stream)
	if src != 0 {
		return error('EXLR8 GPU tile dequant sync failed: rc=${src}')
	}
	mut out := []f32{len: n * 256}
	rc3 := cuda.memcpy_sync(out.data, d_out, u64(out.len) * 4, cuda.cuda_memcpy_device_to_host)
	if rc3 != 0 {
		return error('EXLR8 GPU D2H tile copy failed: rc=${rc3}')
	}
	return out
}

// exlr8_gpu_tile_dequant_f16 decodes raw trellis tiles into IEEE f16 bits in
// stream order.
pub fn exlr8_gpu_tile_dequant_f16(raw []u8, k4 int, cb Exlr8Codebook, stream cuda.Stream) ![]u16 {
	if !cuda.is_cuda_enabled() {
		return error('EXLR8 GPU decode requires a CUDA build')
	}
	exlr8_codebook_check_width(k4, cb)!
	n := exlr8_gpu_num_tiles(raw, k4)!
	bits_code := exlr8_gpu_bits_code(k4, cb)!
	cb_id := exlr8_gpu_codebook_id(cb)
	d_in := cuda.malloc_device(u64(raw.len))!
	defer {
		cuda.free_device(d_in)
	}
	d_out := cuda.malloc_device(u64(n) * 256 * 2)!
	defer {
		cuda.free_device(d_out)
	}
	rc := cuda.memcpy_sync(d_in, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('EXLR8 GPU H2D tile copy failed: rc=${rc}')
	}
	mut rc2 := 0
	$if cuda ? {
		// EXLR8 tiles use the global scale path (no per-tile f16 scale table).
		rc2 = cuda.exlr8_tile_dequant_f16(d_in, i32(n), i32(bits_code), i32(cb_id),
			voidptr(unsafe { nil }), f32(1.0), d_out, stream)
	}
	if rc2 != 0 {
		return error('EXLR8 GPU tile dequant f16 failed: rc=${rc2}')
	}
	src := cuda.stream_synchronize(stream)
	if src != 0 {
		return error('EXLR8 GPU tile dequant sync failed: rc=${src}')
	}
	mut out := []u16{len: n * 256}
	rc3 := cuda.memcpy_sync(out.data, d_out, u64(out.len) * 2, cuda.cuda_memcpy_device_to_host)
	if rc3 != 0 {
		return error('EXLR8 GPU D2H tile copy failed: rc=${rc3}')
	}
	return out
}

// exlr8_gpu_native_unit_dequant_f16 decodes one native mxfp4/fp8b32 expert
// unit to f16 in HF row-major orientation: gate/up (128,H), down (H,128).
// store: 0=mxfp4, 1=fp8b32; proj: 0=gate, 1=up, 2=down.
pub fn exlr8_gpu_native_unit_dequant_f16(raw []u8, store int, proj int, hidden_dim int, stream cuda.Stream) ![]u16 {
	if !cuda.is_cuda_enabled() {
		return error('EXLR8 GPU decode requires a CUDA build')
	}
	if store != 0 && store != 1 {
		return error('EXLR8 GPU native decode: invalid native store id ${store}')
	}
	if proj < 0 || proj > 2 {
		return error('EXLR8 GPU native decode: invalid projection ${proj}')
	}
	if hidden_dim <= 0 || hidden_dim % 128 != 0 {
		return error('EXLR8 GPU native decode: hidden_dim ${hidden_dim} must be a positive multiple of 128')
	}
	want := if store == 0 {
		// mxfp4: 128*H/2 code bytes + 128*(H/32) scale bytes for gate/up,
		// H*64 code bytes + H*4 scale bytes for down.
		u64(68) * u64(hidden_dim)
	} else {
		// fp8b32: 128*H code bytes + (128/32)*(H/32) scale bytes (or transposed).
		u64(128) * u64(hidden_dim) + u64(hidden_dim / 8)
	}
	out_elems := u64(hidden_dim) * u64(128)
	if out_elems > u64(0x7fffffff) {
		return error('EXLR8 GPU native decode: hidden_dim ${hidden_dim} exceeds output limit')
	}
	if u64(raw.len) != want {
		return error('EXLR8 GPU native decode: unit bytes ${raw.len} != ${want}')
	}
	d_in := cuda.malloc_device(u64(raw.len))!
	defer {
		cuda.free_device(d_in)
	}
	d_out := cuda.malloc_device(u64(hidden_dim) * 128 * 2)!
	defer {
		cuda.free_device(d_out)
	}
	rc := cuda.memcpy_sync(d_in, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('EXLR8 GPU native H2D failed: rc=${rc}')
	}
	mut rc2 := 0
	$if cuda ? {
		rc2 = cuda.exlr8_native_unit_dequant_f16(d_in, i32(store), i32(proj), i32(hidden_dim),
			d_out, stream)
	}
	if rc2 != 0 {
		return error('EXLR8 GPU native dequant failed: rc=${rc2}')
	}
	src := cuda.stream_synchronize(stream)
	if src != 0 {
		return error('EXLR8 GPU native dequant sync failed: rc=${src}')
	}
	mut out := []u16{len: int(out_elems)}
	rc3 := cuda.memcpy_sync(out.data, d_out, u64(out.len) * 2, cuda.cuda_memcpy_device_to_host)
	if rc3 != 0 {
		return error('EXLR8 GPU native D2H failed: rc=${rc3}')
	}
	return out
}

// exlr8_gpu_decode_tiles decodes n contiguous trellis tiles to f32 in placed
// 16x16 (input,output) row-major order, matching exlr8_decode_tiles.
fn exlr8_gpu_decode_tiles(raw []u8, k4 int, cb Exlr8Codebook, stream cuda.Stream) ![]f32 {
	if exlr8_codebook_is_f16(cb) {
		// *-f16 codebooks yield exact f16 values, so the f16 tile kernel is
		// bit-exact with the f32 kernel followed by widening; use it to avoid
		// the larger f32 traffic for these codebooks.
		stream_bits := exlr8_gpu_tile_dequant_f16(raw, k4, cb, stream)!
		mut out := []f32{len: stream_bits.len}
		for t in 0 .. stream_bits.len / 256 {
			for j in 0 .. 256 {
				out[t * 256 + exlr8_tile_perm_index(j)] = fitq.fitq_f16_to_f32(stream_bits[t * 256 + j])
			}
		}
		return out
	}
	stream_vals := exlr8_gpu_tile_dequant_f32(raw, k4, cb, stream)!
	mut out := []f32{len: stream_vals.len}
	for t in 0 .. stream_vals.len / 256 {
		for j in 0 .. 256 {
			out[t * 256 + exlr8_tile_perm_index(j)] = stream_vals[t * 256 + j]
		}
	}
	return out
}

// exlr8_gpu_available reports whether CUDA kernels can be used for EXLR8
// decode. Non-CUDA builds keep the CPU reference paths.
pub fn exlr8_gpu_available() bool {
	return cuda.is_cuda_enabled() && cuda.device_count() > 0
}

fn exlr8_gpu_null_stream() cuda.Stream {
	return cuda.Stream(unsafe { nil })
}

// exlr8_gpu_tiles_out_major is the GPU-backed equivalent of
// exlr8_tiles_out_major: raw trellis tiles decoded by the CUDA tile kernel
// and assembled into a (rows, cols) row-major matrix.
pub fn exlr8_gpu_tiles_out_major(raw []u8, k4 int, rows int, cols int, cb Exlr8Codebook) ![]f32 {
	if !cuda.is_cuda_enabled() {
		return error('EXLR8 GPU decode requires a CUDA build')
	}
	if rows <= 0 || cols <= 0 || rows % 16 != 0 || cols % 16 != 0 {
		return error('EXLR8: tiles_out_major dims ${rows}x${cols} must be positive multiples of 16')
	}
	ktiles := rows / 16
	ntiles := cols / 16
	tb := exlr8_tile_bytes(k4)
	total_elems := u64(rows) * u64(cols)
	if total_elems > u64(0x7fffffff) {
		return error('EXLR8: tiles_out_major dims ${rows}x${cols} exceed INT_MAX')
	}
	expected_bytes := u64(ktiles) * u64(ntiles) * u64(tb)
	if u64(raw.len) != expected_bytes {
		return error('EXLR8: tiles_out_major bytes ${raw.len} != ${expected_bytes}')
	}
	vals := exlr8_gpu_decode_tiles(raw, k4, cb, exlr8_gpu_null_stream())!
	mut out := []f32{len: int(total_elems)}
	for kt in 0 .. ktiles {
		for nt in 0 .. ntiles {
			base := (kt * ntiles + nt) * 256
			for rr in 0 .. 16 {
				for cc in 0 .. 16 {
					out[(kt * 16 + rr) * cols + nt * 16 + cc] = vals[base + rr * 16 + cc]
				}
			}
		}
	}
	return out
}

// exlr8_gpu_tiles_in_major is the GPU-backed equivalent of
// exlr8_tiles_in_major for down halves and input-side dense entries.
pub fn exlr8_gpu_tiles_in_major(raw []u8, k4 int, cols int, cb Exlr8Codebook) ![]f32 {
	if !cuda.is_cuda_enabled() {
		return error('EXLR8 GPU decode requires a CUDA build')
	}
	if cols <= 0 || cols % 128 != 0 {
		return error('EXLR8: tiles_in_major cols ${cols} must be a positive multiple of 128')
	}
	blocks := cols / 128
	tb := exlr8_tile_bytes(k4)
	total_elems := u64(128) * u64(cols)
	if total_elems > u64(0x7fffffff) {
		return error('EXLR8: tiles_in_major cols ${cols} exceeds INT_MAX')
	}
	expected_bytes := u64(blocks) * u64(64) * u64(tb)
	if u64(raw.len) != expected_bytes {
		return error('EXLR8: tiles_in_major bytes ${raw.len} != ${expected_bytes}')
	}
	vals := exlr8_gpu_decode_tiles(raw, k4, cb, exlr8_gpu_null_stream())!
	mut out := []f32{len: int(total_elems)}
	for b in 0 .. blocks {
		for r in 0 .. 8 {
			for c in 0 .. 8 {
				base := (b * 64 + r * 8 + c) * 256
				for rr in 0 .. 16 {
					for cc in 0 .. 16 {
						out[(r * 16 + rr) * cols + b * 128 + c * 16 + cc] = vals[base + rr * 16 + cc]
					}
				}
			}
		}
	}
	return out
}

