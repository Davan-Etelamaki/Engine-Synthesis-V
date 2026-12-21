module main

import dl
import os
import stbi

type FnWebPEncodeLosslessRGB = fn (rgb &u8, width int, height int, stride int, output &&u8) u64
type FnWebPFree = fn (ptr voidptr)

// Minimal 5x7 uppercase/lowercase/digit/punctuation bitmap font (7 rows, bits 4..0 = left..right).
fn glyph_5x7(ch u8) [7]u8 {
	match ch {
		`A`, `a` { return [u8(0x0E), 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]! }
		`B`, `b` { return [u8(0x1E), 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E]! }
		`C`, `c` { return [u8(0x0E), 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E]! }
		`D`, `d` { return [u8(0x1C), 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C]! }
		`E`, `e` { return [u8(0x1F), 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F]! }
		`F`, `f` { return [u8(0x1F), 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10]! }
		`G`, `g` { return [u8(0x0E), 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F]! }
		`H`, `h` { return [u8(0x11), 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11]! }
		`I`, `i` { return [u8(0x0E), 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E]! }
		`J`, `j` { return [u8(0x07), 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C]! }
		`K`, `k` { return [u8(0x11), 0x12, 0x14, 0x18, 0x14, 0x12, 0x11]! }
		`L`, `l` { return [u8(0x10), 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F]! }
		`M`, `m` { return [u8(0x11), 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11]! }
		`N`, `n` { return [u8(0x11), 0x19, 0x15, 0x13, 0x11, 0x11, 0x11]! }
		`O`, `o` { return [u8(0x0E), 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]! }
		`P`, `p` { return [u8(0x1E), 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10]! }
		`Q`, `q` { return [u8(0x0E), 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D]! }
		`R`, `r` { return [u8(0x1E), 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11]! }
		`S`, `s` { return [u8(0x0F), 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E]! }
		`T`, `t` { return [u8(0x1F), 0x04, 0x04, 0x04, 0x04, 0x04, 0x04]! }
		`U`, `u` { return [u8(0x11), 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]! }
		`V`, `v` { return [u8(0x11), 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04]! }
		`W`, `w` { return [u8(0x11), 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11]! }
		`X`, `x` { return [u8(0x11), 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11]! }
		`Y`, `y` { return [u8(0x11), 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04]! }
		`Z`, `z` { return [u8(0x1F), 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F]! }
		`0` { return [u8(0x0E), 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E]! }
		`1` { return [u8(0x04), 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E]! }
		`2` { return [u8(0x0E), 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F]! }
		`3` { return [u8(0x1E), 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E]! }
		`4` { return [u8(0x02), 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02]! }
		`5` { return [u8(0x1F), 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E]! }
		`6` { return [u8(0x0E), 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E]! }
		`7` { return [u8(0x1F), 0x01, 0x02, 0x04, 0x08, 0x08, 0x08]! }
		`8` { return [u8(0x0E), 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E]! }
		`9` { return [u8(0x0E), 0x11, 0x11, 0x0F, 0x01, 0x01, 0x0E]! }
		`.` { return [u8(0x00), 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C]! }
		`:` { return [u8(0x00), 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00]! }
		`-` { return [u8(0x00), 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00]! }
		`_` { return [u8(0x00), 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F]! }
		`=` { return [u8(0x00), 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00]! }
		`(` { return [u8(0x02), 0x04, 0x08, 0x08, 0x08, 0x04, 0x02]! }
		`)` { return [u8(0x08), 0x04, 0x02, 0x02, 0x02, 0x04, 0x08]! }
		`*` { return [u8(0x00), 0x04, 0x15, 0x0E, 0x15, 0x04, 0x00]! }
		`#` { return [u8(0x0A), 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A]! }
		`%` { return [u8(0x19), 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13]! }
		else { return [u8(0x00), 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]! }
	}
}

struct Canvas {
mut:
	w   int
	h   int
	rgb []u8
}

fn new_canvas(w int, h int, r u8, g u8, b u8) Canvas {
	mut buf := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		buf[i * 3] = r
		buf[i * 3 + 1] = g
		buf[i * 3 + 2] = b
	}
	return Canvas{
		w:   w
		h:   h
		rgb: buf
	}
}

fn (mut c Canvas) fill_rect(x0 int, y0 int, rw int, rh int, r u8, g u8, b u8) {
	for dy := 0; dy < rh; dy++ {
		y := y0 + dy
		if y < 0 || y >= c.h {
			continue
		}
		for dx := 0; dx < rw; dx++ {
			x := x0 + dx
			if x < 0 || x >= c.w {
				continue
			}
			off := (y * c.w + x) * 3
			c.rgb[off] = r
			c.rgb[off + 1] = g
			c.rgb[off + 2] = b
		}
	}
}

fn (mut c Canvas) draw_text(x0 int, y0 int, text string, scale int, r u8, g u8, b u8) {
	mut cx := x0
	for ch in text {
		rows := glyph_5x7(ch)
		for ry := 0; ry < 7; ry++ {
			bits := rows[ry]
			for rx := 0; rx < 5; rx++ {
				if ((bits >> (4 - rx)) & 1) != 0 {
					c.fill_rect(cx + rx * scale, y0 + ry * scale, scale, scale, r, g, b)
				}
			}
		}
		cx += 6 * scale
	}
}

fn write_webp_lossless(path string, c Canvas) ! {
	mut handle := unsafe { nil }
	for lib in ['libwebp.so.7', 'libwebp.so', '/usr/lib/x86_64-linux-gnu/libwebp.so.7'] {
		h := dl.open(lib, dl.rtld_lazy)
		if h != unsafe { nil } {
			handle = h
			break
		}
	}
	if handle == unsafe { nil } {
		return error('libwebp.so.7 not found')
	}
	defer {
		dl.close(handle)
	}
	enc_sym := dl.sym(handle, 'WebPEncodeLosslessRGB')
	free_sym := dl.sym(handle, 'WebPFree')
	if enc_sym == unsafe { nil } || free_sym == unsafe { nil } {
		return error('WebPEncodeLosslessRGB or WebPFree missing from libwebp')
	}
	encode_fn := unsafe { FnWebPEncodeLosslessRGB(enc_sym) }
	free_fn := unsafe { FnWebPFree(free_sym) }
	mut out_ptr := unsafe { &u8(nil) }
	out_len := encode_fn(&u8(c.rgb.data), c.w, c.h, c.w * 3, &out_ptr)
	if out_len == 0 || out_ptr == unsafe { nil } {
		return error('WebPEncodeLosslessRGB failed')
	}
	defer {
		free_fn(voidptr(out_ptr))
	}
	mut bytes := []u8{len: int(out_len)}
	unsafe {
		vmemcpy(bytes.data, out_ptr, int(out_len))
	}
	os.write_file_array(path, bytes)!
}

fn main() {
	out_dir := if os.args.len > 1 { os.args[1] } else { '/tmp/esv_vision_fixtures' }
	os.mkdir_all(out_dir) or {
		eprintln('mkdir ${out_dir} failed: ${err}')
		exit(1)
	}

	// 1. 1600x900 6-card telemetry dashboard -> dash.png, dash.jpg, dash.webp
	mut dash := new_canvas(1600, 900, 18, 22, 32)
	dash.draw_text(60, 36, 'ENGINE SYNTHESIS TELEMETRY', 6, 240, 244, 252)
	cards := [
		['CPU LOAD', '47.3%'],
		['GPU TEMP', '68 C'],
		['ERROR CODE', 'ERR_4092'],
		['ACTIVE NODE', 'SM89_HOST-UBUNTU'],
		['VERSION', 'V4.8.11-RC2'],
		['SECRET KEY', 'ZEBRA-9182'],
	]
	for idx, card in cards {
		col := idx % 2
		row := idx / 2
		x := 60 + col * 760
		y := 130 + row * 245
		dash.fill_rect(x, y, 710, 210, 34, 42, 58)
		dash.fill_rect(x, y, 710, 10, 56, 189, 248)
		dash.draw_text(x + 30, y + 36, card[0], 5, 160, 210, 250)
		dash.draw_text(x + 30, y + 112, card[1], 7, 255, 255, 255)
	}
	stbi.stbi_write_png(os.join_path(out_dir, 'dash.png'), dash.w, dash.h, 3, dash.rgb.data, dash.w * 3) or {
		eprintln('write dash.png failed: ${err}')
		exit(1)
	}
	stbi.stbi_write_jpg(os.join_path(out_dir, 'dash.jpg'), dash.w, dash.h, 3, dash.rgb.data, 95) or {
		eprintln('write dash.jpg failed: ${err}')
		exit(1)
	}
	write_webp_lossless(os.join_path(out_dir, 'dash.webp'), dash) or {
		eprintln('write dash.webp failed: ${err}')
		exit(1)
	}

	// 2. Multi-image pair (640x360)
	mut ma := new_canvas(640, 360, 20, 30, 50)
	ma.fill_rect(30, 30, 580, 300, 35, 55, 95)
	ma.draw_text(70, 90, 'IMAGE ONE', 6, 180, 220, 255)
	ma.draw_text(70, 185, 'ALPHA-771', 8, 255, 255, 255)
	stbi.stbi_write_png(os.join_path(out_dir, 'multi_a.png'), ma.w, ma.h, 3, ma.rgb.data, ma.w * 3) or {
		eprintln('write multi_a.png failed: ${err}')
		exit(1)
	}

	mut mb := new_canvas(640, 360, 45, 20, 40)
	mb.fill_rect(30, 30, 580, 300, 85, 35, 75)
	mb.draw_text(70, 90, 'IMAGE TWO', 6, 255, 200, 235)
	mb.draw_text(70, 185, 'OMEGA-994', 8, 255, 255, 255)
	stbi.stbi_write_png(os.join_path(out_dir, 'multi_b.png'), mb.w, mb.h, 3, mb.rgb.data, mb.w * 3) or {
		eprintln('write multi_b.png failed: ${err}')
		exit(1)
	}

	// 3. 4 distinct video frames (640x360)
	vframes := [
		['FRAME 1', 'RED-101', '210', '45', '45'],
		['FRAME 2', 'GREEN-202', '40', '180', '75'],
		['FRAME 3', 'BLUE-303', '45', '110', '220'],
		['FRAME 4', 'YELLOW-404', '215', '195', '30'],
	]
	for i, vf in vframes {
		mut c := new_canvas(640, 360, 18, 20, 28)
		c.fill_rect(0, 0, 640, 40, u8(vf[2].int()), u8(vf[3].int()), u8(vf[4].int()))
		c.fill_rect(40, 80, 560, 220, 36, 40, 52)
		c.draw_text(80, 110, vf[0], 6, 200, 220, 255)
		c.draw_text(80, 195, vf[1], 8, 255, 255, 255)
		stbi.stbi_write_png(os.join_path(out_dir, 'vid_f${i}.png'), c.w, c.h, 3, c.rgb.data, c.w * 3) or {
			eprintln('write vid_f${i}.png failed: ${err}')
			exit(1)
		}
	}

	// 4. Check A: 512x256 RGBA transparent PNG with dark bold text ALPHA-PNG-42
	mut alpha_buf := []u8{len: 512 * 256 * 4, init: u8(0)}
	alpha_text := 'ALPHA-PNG-42'
	alpha_scale := 5
	ax0 := (512 - alpha_text.len * 6 * alpha_scale) / 2
	ay0 := (256 - 7 * alpha_scale) / 2
	for idx, ch in alpha_text {
		rows := glyph_5x7(ch)
		for ry := 0; ry < 7; ry++ {
			bits := rows[ry]
			for rx := 0; rx < 5; rx++ {
				if ((bits >> (4 - rx)) & 1) != 0 {
					for dy := 0; dy < alpha_scale; dy++ {
						y := ay0 + ry * alpha_scale + dy
						if y < 0 || y >= 256 {
							continue
						}
						for dx := 0; dx < alpha_scale; dx++ {
							x := ax0 + idx * 6 * alpha_scale + rx * alpha_scale + dx
							if x < 0 || x >= 512 {
								continue
							}
							off := (y * 512 + x) * 4
							alpha_buf[off] = 10
							alpha_buf[off + 1] = 10
							alpha_buf[off + 2] = 10
							alpha_buf[off + 3] = 255
						}
					}
				}
			}
		}
	}
	stbi.stbi_write_png(os.join_path(out_dir, 'alpha_dark.png'), 512, 256, 4, alpha_buf.data, 512 * 4) or {
		eprintln('write alpha_dark.png failed: ${err}')
		exit(1)
	}

	// 5. Checks B & D: Banner PNGs (ZEBRA-111 red, TIGER-222 green, WHALE-333 blue)
	banners := [
		['banner_zebra.png', 'ZEBRA-111', '185', '25', '25'],
		['banner_tiger.png', 'TIGER-222', '25', '145', '45'],
		['banner_whale.png', 'WHALE-333', '25', '65', '185'],
	]
	for bn in banners {
		mut bc := new_canvas(640, 240, u8(bn[2].int()), u8(bn[3].int()), u8(bn[4].int()))
		b_scale := 9
		bx0 := (640 - bn[1].len * 6 * b_scale) / 2
		by0 := (240 - 7 * b_scale) / 2
		bc.draw_text(bx0, by0, bn[1], b_scale, 255, 255, 255)
		stbi.stbi_write_png(os.join_path(out_dir, bn[0]), bc.w, bc.h, 3, bc.rgb.data, bc.w * 3) or {
			eprintln('write ${bn[0]} failed: ${err}')
			exit(1)
		}
	}

	// 6. Check C: 2560x1440 dark-theme code screenshot with 40 lines of readable bitmap monospace text
	mut code_img := new_canvas(2560, 1440, 22, 24, 30)
	for i := 1; i <= 40; i++ {
		nnn := 100 + 7 * i
		idx2 := '${i:02d}'
		line := 'line_${idx2}: def compute_metric_${idx2}(x): return x * ${nnn}  # token=K${idx2}X9'
		code_img.draw_text(60, 48 + (i - 1) * 33, line, 2, 225, 230, 240)
	}
	stbi.stbi_write_png(os.join_path(out_dir, 'code_2560x1440.png'), code_img.w, code_img.h, 3, code_img.rgb.data, code_img.w * 3) or {
		eprintln('write code_2560x1440.png failed: ${err}')
		exit(1)
	}

	// 7. Check D: Distinct ~4500-5000 token prefixes P and Q
	mut pp := []string{cap: 195}
	mut pq := []string{cap: 195}
	for i := 1; i <= 195; i++ {
		id4 := '${i:04d}'
		pp << 'Sector alpha-${id4}: hydraulic pressure 14.29 bar, turbine rpm 3102, bearing temp 41.8 C, valve state open, audit ref P-${id4}.'
		pq << 'Ledger omega-${id4}: freight manifest container 88412, customs tariff 7.45 pct, harbor berth 19, seal intact, audit ref Q-${id4}.'
	}
	os.write_file(os.join_path(out_dir, 'prefix_p.txt'), pp.join('\n') + '\n') or {
		eprintln('write prefix_p.txt failed: ${err}')
		exit(1)
	}
	os.write_file(os.join_path(out_dir, 'prefix_q.txt'), pq.join('\n') + '\n') or {
		eprintln('write prefix_q.txt failed: ${err}')
		exit(1)
	}

	println('Generated vision & video fixtures in ${out_dir}')
}
