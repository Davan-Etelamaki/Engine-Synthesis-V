// Bounds-checked ELF64 section reader and fatbin v1 container scanner for
// es-cuda-inspect. Uses checked 64-bit arithmetic and a 16-byte overlap window
// so embedded CUDA device ELFs at arbitrary alignments are detected safely.
module main

import crypto.sha256
import strings

const elf_machine_cuda = u16(190)
const elf_sht_symtab = u32(2)
const elf_sht_strtab = u32(3)
const elf_sht_cuda_compat = u32(0x70000086)

const ar_magic = '!<arch>\n'

struct ArMember {
	name string
	data []u8
}

const fatbin_magic_u32 = u32(0xba55ed50)
const fatbin_version_v1 = u16(1)
const fatbin_header_size_v1 = u16(16)
const fatbin_kind_elf = u16(2)
const fatbin_scan_window = 4096
const fatbin_scan_overlap = 16

const u64_max_val = ~u64(0)
const max_int_val = u64(0x7fffffff)

struct EmbeddedCubin {
	arch       string
	arch_num   u32
	compressed bool
	elf_offset int
	elf_len    int
}

struct ElfSectionHdr {
	name_off u32
	name     string
	sh_type  u32
	sh_flags u64
	sh_off   u64
	sh_size  u64
	sh_link  u32
	sh_info  u32
	sh_ent   u64
}

@[inline]
fn checked_add_u64(a u64, b u64) ?u64 {
	if a > u64_max_val - b {
		return none
	}
	return a + b
}

@[inline]
fn checked_mul_u64(a u64, b u64) ?u64 {
	if a != 0 && b > u64_max_val / a {
		return none
	}
	return a * b
}

@[inline]
fn elf_range_ok(buf_len int, off u64, size u64) bool {
	if buf_len < 0 {
		return false
	}
	end := checked_add_u64(off, size) or { return false }
	return end <= u64(buf_len) && off <= max_int_val && size <= max_int_val
}

@[inline]
fn elf_u16_at(buf []u8, off u64) ?u16 {
	if !elf_range_ok(buf.len, off, 2) {
		return none
	}
	return read_u16_le(buf, int(off))
}

@[inline]
fn elf_u32_at(buf []u8, off u64) ?u32 {
	if !elf_range_ok(buf.len, off, 4) {
		return none
	}
	return read_u32_le(buf, int(off))
}

@[inline]
fn elf_u64_at(buf []u8, off u64) ?u64 {
	if !elf_range_ok(buf.len, off, 8) {
		return none
	}
	return read_u64_le(buf, int(off))
}

fn elf_cstr_bounded(buf []u8, tbl_off u64, tbl_size u64, name_off u32) !string {
	if !elf_range_ok(buf.len, tbl_off, tbl_size) {
		return error('string table out of bounds')
	}
	if u64(name_off) >= tbl_size {
		return error('string table offset ${name_off} exceeds size ${tbl_size}')
	}
	start := int(tbl_off + u64(name_off))
	limit := int(tbl_off + tbl_size)
	mut end := start
	for end < limit && buf[end] != 0 {
		end++
	}
	if end >= limit {
		return error('unterminated string table entry at offset ${name_off}')
	}
	return buf[start..end].bytestr()
}

fn nv_arch_from_num(sm_num u32, e_flags u32) string {
	if sm_num == 0 {
		return ''
	}
	if sm_num == 120 && (e_flags & u32(0xff)) == u32(0x02) {
		return 'sm_120a'
	}
	return 'sm_${sm_num}'
}

fn is_ar_archive(buf []u8) bool {
	if buf.len < 8 {
		return false
	}
	return buf[0..8].bytestr() == ar_magic
}

fn extract_ar_members(buf []u8) ![]ArMember {
	if !is_ar_archive(buf) {
		return error('not a POSIX ar archive')
	}
	mut pos := u64(8)
	mut long_names := ''
	mut members := []ArMember{}
	for pos < u64(buf.len) {
		if !elf_range_ok(buf.len, pos, 60) {
			return error('truncated ar member header at offset ${pos}')
		}
		h := int(pos)
		if buf[h + 58] != 0x60 || buf[h + 59] != 0x0a {
			return error('invalid ar member header magic at offset ${pos}')
		}
		raw_name := buf[h..h + 16].bytestr()
		raw_size := buf[h + 48..h + 58].bytestr().trim_space()
		sz_i := raw_size.i64()
		if raw_size.len == 0 || sz_i < 0 || sz_i.str() != raw_size {
			return error('invalid ar member size `${raw_size}` at offset ${pos}')
		}
		sz := u64(sz_i)
		data_off := checked_add_u64(pos, 60) or { return error('ar member offset overflow') }
		if !elf_range_ok(buf.len, data_off, sz) {
			return error('truncated ar member payload at offset ${data_off}')
		}
		payload := buf[int(data_off)..int(data_off + sz)]
		name_trim := raw_name.trim_right(' ')
		if name_trim == '//' {
			long_names = payload.bytestr()
		} else if name_trim != '/' && name_trim != '/SYM64/' && name_trim != '__.SYMDEF' {
			mut mname := name_trim.trim_right('/')
			if name_trim.starts_with('/') && name_trim.len > 1 {
				off_s := name_trim[1..].trim_right('/')
				loff := off_s.int()
				if loff >= 0 && off_s.str() == loff.str() && loff < long_names.len {
					mut end_l := loff
					for end_l < long_names.len && long_names[end_l] != `\n` && long_names[end_l] != `/` {
						end_l++
					}
					mname = long_names[loff..end_l]
				}
			}
			members << ArMember{
				name: mname
				data: payload
			}
		}
		mut next_pos := checked_add_u64(data_off, sz) or { return error('ar member advance overflow') }
		if (next_pos & 1) == 1 {
			next_pos = checked_add_u64(next_pos, 1) or { return error('ar padding overflow') }
		}
		pos = next_pos
	}
	return members
}

fn parse_nv_compat_is_arch_specific(buf []u8, sec_off u64, sec_size u64) ?bool {
	sec_end := checked_add_u64(sec_off, sec_size) or { return none }
	if !elf_range_ok(buf.len, sec_off, sec_size) {
		return none
	}
	mut off := sec_off
	for off + 4 <= sec_end {
		fmt := buf[int(off)]
		attr := buf[int(off + 1)]
		arg16 := read_u16_le(buf, int(off + 2))
		off += 4
		if fmt == u8(0x04) {
			val_sz := u64(arg16)
			if sec_end - off < val_sz {
				return none
			}
			padded := (val_sz + 3) & ~u64(3)
			off += if sec_end - off < padded { val_sz } else { padded }
		} else if fmt == u8(0x02) && attr == u8(0x09) {
			return (arg16 & 0xff) != 0
		} else if fmt != u8(0x01) && fmt != u8(0x02) && fmt != u8(0x03) {
			return none
		}
	}
	return none
}

fn refine_cubin_arch_from_compat(cubin []u8, sm_num u32, e_flags u32) string {
	if sm_num == 0 {
		return ''
	}
	if sm_num == 120 {
		secs, _ := read_elf64_sections(cubin) or { return nv_arch_from_num(sm_num, e_flags) }
		for s in secs {
			if s.sh_type == elf_sht_cuda_compat || s.name == '.nv.compat' {
				if is_a := parse_nv_compat_is_arch_specific(cubin, s.sh_off, s.sh_size) {
					return if is_a { 'sm_120a' } else { 'sm_120' }
				}
			}
		}
	}
	return nv_arch_from_num(sm_num, e_flags)
}

fn is_valid_elf64_header(buf []u8, off int, limit int) bool {
	if off < 0 || limit < off || limit - off < 64 || limit > buf.len {
		return false
	}
	return buf[off] == 0x7f && buf[off + 1] == `E` && buf[off + 2] == `L` && buf[off + 3] == `F`
		&& buf[off + 4] == 2 && buf[off + 5] == 1
}

fn is_fatbin_v1_sig8(buf []u8, off int, limit int) bool {
	if off < 0 || limit < off || limit - off < 8 || limit > buf.len {
		return false
	}
	return buf[off] == 0x50 && buf[off + 1] == 0xed && buf[off + 2] == 0x55 && buf[off + 3] == 0xba
		&& buf[off + 4] == 0x01 && buf[off + 5] == 0x00 && buf[off + 6] == 0x10 && buf[off + 7] == 0x00
}

fn scan_fatbin_v1_offsets(buf []u8, start int, end int) []int {
	mut offsets := []int{}
	if start < 0 || end <= start || end > buf.len || end - start < 16 {
		return offsets
	}
	mut win_start := start
	mut skip_until := start
	for win_start < end {
		mut win_end := win_start + fatbin_scan_window
		if win_end > end {
			win_end = end
		}
		mut scan_end := win_end + fatbin_scan_overlap
		if scan_end > end {
			scan_end = end
		}
		mut pos := if win_start > skip_until { win_start } else { skip_until }
		for pos + 16 <= scan_end {
			if is_fatbin_v1_sig8(buf, pos, scan_end) {
				fat_size := elf_u64_at(buf, u64(pos + 8)) or {
					pos++
					continue
				}
				total := checked_add_u64(u64(16), fat_size) or {
					pos++
					continue
				}
				if fat_size >= 40 && elf_range_ok(end, u64(pos), total) {
					offsets << pos
					next_pos := pos + int(total)
					if next_pos > skip_until {
						skip_until = next_pos
					}
					pos = next_pos
					continue
				}
			}
			pos++
		}
		if win_end >= end {
			break
		}
		win_start = win_end
	}
	return offsets
}

fn parse_fatbin_container_entries(buf []u8, fb_off int, limit int) ![]EmbeddedCubin {
	if !is_fatbin_v1_sig8(buf, fb_off, limit) || limit - fb_off < 16 {
		return error('invalid fatbin v1 container header at offset ${fb_off}')
	}
	magic := elf_u32_at(buf, u64(fb_off)) or { return error('truncated fatbin magic') }
	ver := elf_u16_at(buf, u64(fb_off + 4)) or { return error('truncated fatbin version') }
	hdr_sz := elf_u16_at(buf, u64(fb_off + 6)) or { return error('truncated fatbin header_size') }
	fat_sz := elf_u64_at(buf, u64(fb_off + 8)) or { return error('truncated fatbin size') }
	if magic != fatbin_magic_u32 || ver != fatbin_version_v1 || hdr_sz < fatbin_header_size_v1 {
		return error('unsupported fatbin header (ver=${ver}, hdr=${hdr_sz})')
	}
	container_sz := checked_add_u64(u64(hdr_sz), fat_sz) or {
		return error('fatbin size overflow')
	}
	if !elf_range_ok(limit, u64(fb_off), container_sz) {
		return error('truncated fatbin container (off=${fb_off}, size=${container_sz})')
	}
	mut cur := u64(fb_off) + u64(hdr_sz)
	fat_end := cur + fat_sz
	mut out := []EmbeddedCubin{}
	for cur < fat_end {
		if fat_end - cur < 40 {
			return error('truncated fatbin entry header at offset ${cur}')
		}
		kind := elf_u16_at(buf, cur) or { return error('truncated fatbin entry kind') }
		ent_hdr_sz := u64(elf_u32_at(buf, cur + 4) or { return error('truncated fatbin entry header size') })
		payload_sz := elf_u64_at(buf, cur + 8) or { return error('truncated fatbin payload size') }
		comp_sz := elf_u32_at(buf, cur + 16) or { return error('truncated fatbin compressed size') }
		arch_num := elf_u32_at(buf, cur + 28) or { return error('truncated fatbin arch') }
		flags := elf_u32_at(buf, cur + 40) or { u32(0) }
		uncomp_sz := if ent_hdr_sz >= 64 {
			elf_u64_at(buf, cur + 56) or { u64(0) }
		} else {
			u64(0)
		}
		if ent_hdr_sz < 40 {
			return error('invalid fatbin entry header size ${ent_hdr_sz}')
		}
		payload_off := checked_add_u64(cur, ent_hdr_sz) or {
			return error('fatbin entry offset overflow')
		}
		entry_end := checked_add_u64(payload_off, payload_sz) or {
			return error('fatbin entry size overflow')
		}
		if entry_end > fat_end {
			return error('truncated fatbin entry payload at offset ${payload_off}')
		}
		if kind == fatbin_kind_elf {
			compressed := comp_sz > 0 || uncomp_sz > 0 || (flags & u32(0xa000)) != 0
			mut arch_name := nv_arch_from_num(arch_num, 0)
			if !compressed {
				if payload_sz < 64 || !is_valid_elf64_header(buf, int(payload_off), int(entry_end)) {
					return error('embedded fatbin ELF entry is malformed at offset ${payload_off}')
				}
				e_mach := elf_u16_at(buf, payload_off + 18) or { return error('truncated embedded e_machine') }
				if e_mach != elf_machine_cuda {
					return error('embedded fatbin ELF e_machine=${e_mach} (expected 190)')
				}
				e_flags := elf_u32_at(buf, payload_off + 48) or { u32(0) }
				sm_from_ef := (e_flags >> 8) & u32(0xff)
				if sm_from_ef > 0 {
					arch_name = refine_cubin_arch_from_compat(buf[int(payload_off)..int(entry_end)], sm_from_ef, e_flags)
				}
			}
			out << EmbeddedCubin{
				arch:       arch_name
				arch_num:   arch_num
				compressed: compressed
				elf_offset: int(payload_off)
				elf_len:    int(payload_sz)
			}
		}
		cur = entry_end
	}
	return out
}

fn read_elf64_sections(buf []u8) !([]ElfSectionHdr, u32) {
	if !is_valid_elf64_header(buf, 0, buf.len) {
		return error('invalid ELF64 little-endian header')
	}
	e_flags := elf_u32_at(buf, 48) or { return error('truncated e_flags') }
	e_shoff := elf_u64_at(buf, 40) or { return error('truncated e_shoff') }
	e_shentsize := u64(elf_u16_at(buf, 58) or { return error('truncated e_shentsize') })
	e_shnum := u64(elf_u16_at(buf, 60) or { return error('truncated e_shnum') })
	e_shstrndx := u64(elf_u16_at(buf, 62) or { return error('truncated e_shstrndx') })
	if e_shnum == 0 {
		return []ElfSectionHdr{}, e_flags
	}
	if e_shoff == 0 || e_shentsize < 64 {
		return error('invalid section header table metadata')
	}
	sh_table_sz := checked_mul_u64(e_shentsize, e_shnum) or {
		return error('section header table size overflow')
	}
	if !elf_range_ok(buf.len, e_shoff, sh_table_sz) {
		return error('truncated section header table')
	}
	if e_shstrndx >= e_shnum {
		return error('invalid e_shstrndx ${e_shstrndx} >= ${e_shnum}')
	}
	shstr_hdr := e_shoff + e_shstrndx * e_shentsize
	shstr_off := elf_u64_at(buf, shstr_hdr + 24) or { return error('truncated shstrtab offset') }
	shstr_sz := elf_u64_at(buf, shstr_hdr + 32) or { return error('truncated shstrtab size') }
	if !elf_range_ok(buf.len, shstr_off, shstr_sz) {
		return error('truncated shstrtab payload')
	}
	mut secs := []ElfSectionHdr{cap: int(e_shnum)}
	for idx := u64(0); idx < e_shnum; idx++ {
		h := e_shoff + idx * e_shentsize
		name_off := elf_u32_at(buf, h) or { return error('truncated sh_name') }
		sh_type := elf_u32_at(buf, h + 4) or { return error('truncated sh_type') }
		sh_flags := elf_u64_at(buf, h + 8) or { return error('truncated sh_flags') }
		sh_off := elf_u64_at(buf, h + 24) or { return error('truncated sh_offset') }
		sh_size := elf_u64_at(buf, h + 32) or { return error('truncated sh_size') }
		sh_link := elf_u32_at(buf, h + 40) or { return error('truncated sh_link') }
		sh_info := elf_u32_at(buf, h + 44) or { return error('truncated sh_info') }
		sh_ent := elf_u64_at(buf, h + 56) or { return error('truncated sh_entsize') }
		name := elf_cstr_bounded(buf, shstr_off, shstr_sz, name_off) or {
			return error('section ${idx} name error: ${err}')
		}
		if sh_type != 8 && sh_size > 0 && !elf_range_ok(buf.len, sh_off, sh_size) {
			return error('section ${name} out of file bounds (off=${sh_off}, size=${sh_size})')
		}
		secs << ElfSectionHdr{
			name_off: name_off
			name:     name
			sh_type:  sh_type
			sh_flags: sh_flags
			sh_off:   sh_off
			sh_size:  sh_size
			sh_link:  sh_link
			sh_info:  sh_info
			sh_ent:   sh_ent
		}
	}
	return secs, e_flags
}

fn extract_fatbin_cubins_from_bytes(buf []u8) ![]EmbeddedCubin {
	if buf.len < 16 {
		return error('file smaller than 16 bytes')
	}
	if is_fatbin_v1_sig8(buf, 0, buf.len) {
		return parse_fatbin_container_entries(buf, 0, buf.len)
	}
	if !is_valid_elf64_header(buf, 0, buf.len) {
		return error('not a valid ELF64 or fatbin v1 container')
	}
	e_mach := elf_u16_at(buf, 18) or { return error('truncated e_machine') }
	e_flags := elf_u32_at(buf, 48) or { u32(0) }
	if e_mach == elf_machine_cuda {
		sm_num := (e_flags >> 8) & u32(0xff)
		return [
			EmbeddedCubin{
				arch:       refine_cubin_arch_from_compat(buf, sm_num, e_flags)
				arch_num:   sm_num
				compressed: false
				elf_offset: 0
				elf_len:    buf.len
			},
		]
	}
	secs, _ := read_elf64_sections(buf)!
	mut out := []EmbeddedCubin{}
	mut saw_fb_sec := false
	for s in secs {
		if s.name == '.nv_fatbin' || s.name == '__nv_relfatbin' || s.name.contains('nv_fatbin') {
			saw_fb_sec = true
			if s.sh_size == 0 || s.sh_type == 8 {
				continue
			}
			sec_end := int(s.sh_off + s.sh_size)
			offsets := scan_fatbin_v1_offsets(buf, int(s.sh_off), sec_end)
			if offsets.len == 0 {
				return error('section ${s.name} contains no valid fatbin v1 containers')
			}
			for fb_off in offsets {
				ents := parse_fatbin_container_entries(buf, fb_off, sec_end)!
				out << ents
			}
		}
	}
	if saw_fb_sec && out.len == 0 {
		return error('fatbin section present but contained no ELF cubin entries')
	}
	return out
}

struct FatbinHashSec {
	name    string
	sh_type u32
	sh_off  u64
	sh_size u64
}

@[inline]
fn is_fatbin_hash_section_name(name string) bool {
	return name == '.nv_fatbin' || name == '__nv_relfatbin'
		|| name.contains('nv_fatbin') || name == '.nvFatBinSegment'
}

@[inline]
fn is_fatbin_payload_section_name(name string) bool {
	return name == '.nv_fatbin' || name == '__nv_relfatbin' || name.contains('nv_fatbin')
}

fn sha256_write_u32_le(mut d sha256.Digest, v u32) ! {
	b := [u8(v & 0xff), u8((v >> 8) & 0xff), u8((v >> 16) & 0xff), u8((v >> 24) & 0xff)]
	d.write(b)!
}

fn sha256_write_u64_le(mut d sha256.Digest, v u64) ! {
	b := [
		u8(v & 0xff),
		u8((v >> 8) & 0xff),
		u8((v >> 16) & 0xff),
		u8((v >> 24) & 0xff),
		u8((v >> 32) & 0xff),
		u8((v >> 40) & 0xff),
		u8((v >> 48) & 0xff),
		u8((v >> 56) & 0xff),
	]
	d.write(b)!
}

fn digest_bytes_to_hex(digest []u8) string {
	hex_chars := '0123456789abcdef'
	mut sb := strings.new_builder(64)
	for b in digest {
		sb.write_u8(hex_chars[int(b >> 4)])
		sb.write_u8(hex_chars[int(b & 0x0f)])
	}
	return sb.str()
}

// Computes a deterministic SHA-256 over device fatbin ELF sections
// (.nv_fatbin*, __nv_relfatbin, .nvFatBinSegment) using canonical framing
// (section name, relative order among same-name sections, sh_type, sh_size,
// and raw section bytes) without leaking host section offsets or metadata.
// Returns `none` when no non-empty device fatbin section is present.
fn compute_fatbin_sections_sha256(buf []u8) ?string {
	if !is_valid_elf64_header(buf, 0, buf.len) {
		return none
	}
	e_mach := elf_u16_at(buf, 18) or { return none }
	if e_mach == elf_machine_cuda {
		return none
	}
	secs, _ := read_elf64_sections(buf) or { return none }
	mut matched := []FatbinHashSec{}
	mut has_payload_sec := false
	for s in secs {
		if !is_fatbin_hash_section_name(s.name) {
			continue
		}
		if s.sh_type != 8 && s.sh_size > 0 && !elf_range_ok(buf.len, s.sh_off, s.sh_size) {
			return none
		}
		if is_fatbin_payload_section_name(s.name) && s.sh_type != 8 && s.sh_size > 0 {
			has_payload_sec = true
		}
		matched << FatbinHashSec{
			name:    s.name
			sh_type: s.sh_type
			sh_off:  s.sh_off
			sh_size: s.sh_size
		}
	}
	if !has_payload_sec {
		return none
	}
	matched.sort_with_compare(fn (a &FatbinHashSec, b &FatbinHashSec) int {
		if a.name < b.name {
			return -1
		}
		if a.name > b.name {
			return 1
		}
		if a.sh_off < b.sh_off {
			return -1
		}
		if a.sh_off > b.sh_off {
			return 1
		}
		return 0
	})
	mut d := sha256.new()
	defer {
		unsafe { d.free() }
	}
	d.write('es-fatbin-v1\x00'.bytes()) or { return none }
	sha256_write_u32_le(mut d, u32(matched.len)) or { return none }
	mut prev_name := ''
	mut ord := u32(0)
	for ms in matched {
		if ms.name == prev_name {
			ord++
		} else {
			prev_name = ms.name
			ord = 0
		}
		sha256_write_u32_le(mut d, ord) or { return none }
		sha256_write_u32_le(mut d, u32(ms.name.len)) or { return none }
		d.write(ms.name.bytes()) or { return none }
		sha256_write_u32_le(mut d, ms.sh_type) or { return none }
		sha256_write_u64_le(mut d, ms.sh_size) or { return none }
		if ms.sh_type != 8 && ms.sh_size > 0 {
			d.write(buf[int(ms.sh_off)..int(ms.sh_off + ms.sh_size)]) or { return none }
		}
	}
	return digest_bytes_to_hex(d.sum([]))
}

fn object_cache_content_sha256(buf []u8) (string, string) {
	if fb_sha := compute_fatbin_sections_sha256(buf) {
		return 'fatbin', fb_sha
	}
	return 'full', digest_bytes_to_hex(sha256.sum(buf))
}
