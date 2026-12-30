module storage

import compress.zlib
import crypto.sha256
import encoding.hex
import os
import sys

pub const cdc_archive_magic = 'ESCDC001'
const cdc_archive_version = u32(2)
const cdc_archive_trailer_bytes = 36 // crc32c(4) + sha256(32)
const cdc_pack_min_header_bytes = 25 // gname_len(4) + gname(>=1) + raw_len(8) + comp_len(8) + pack_crc32c(4)
pub const cdc_default_min_chunk = 512 * 1024
pub const cdc_default_avg_chunk = 2 * 1024 * 1024
pub const cdc_default_max_chunk = 8 * 1024 * 1024
pub const cdc_default_max_decompressed_bytes = u64(256 * 1024 * 1024)
pub const cdc_max_entries = 65_536
pub const cdc_max_groups = 4_096
pub const cdc_max_unique_chunks = 262_144

pub struct CdcChunkConfig {
pub:
	min_bytes              int = cdc_default_min_chunk
	avg_bytes              int = cdc_default_avg_chunk
	max_bytes              int = cdc_default_max_chunk
	max_decompressed_bytes u64 = cdc_default_max_decompressed_bytes
}

pub struct CdcChunkSpan {
pub:
	offset int
	length int
}

pub struct CdcArchiveEntry {
pub:
	name  string
	group string
	data  []u8
}

pub struct CdcChunkRef {
pub:
	sha256_hex string
	sha256_raw [32]u8
	pack_idx   int
	pack_off   int
	raw_len    int
}

pub struct CdcEntryMeta {
pub:
	name       string
	group      string
	raw_size   u64
	chunk_idxs []int
}

pub struct CdcArchiveStats {
pub:
	entry_count   int
	pack_count    int
	total_chunks  int
	unique_chunks int
	dedup_chunks  int
	raw_bytes     u64
	dedup_bytes   u64
	dedup_saved   u64
	packed_bytes  u64
	archive_bytes u64
}

pub struct CdcEstimate {
pub:
	entry_count            int
	pack_count             int
	total_chunks           int
	unique_chunks          int
	dedup_chunks           int
	raw_bytes              u64
	dedup_bytes            u64
	dedup_saved_bytes      u64
	estimated_packed_bytes u64
}

pub struct CdcArchive {
pub:
	stats                  CdcArchiveStats
	packs                  [][]u8
	chunks                 []CdcChunkRef
	entries                []CdcEntryMeta
	max_decompressed_bytes u64 = cdc_default_max_decompressed_bytes
}

pub struct CdcSalvageResult {
pub:
	archive         CdcArchive
	trailer_valid   bool
	corrupt_packs   []int
	corrupt_entries []string
}

fn cdc_pack_crc32c(gname string, raw_len u64, comp_len u64, comp []u8) u32 {
	mut hdr := []u8{cap: 20 + gname.len}
	append_u32_le(mut hdr, u32(gname.len))
	hdr << gname.bytes()
	append_u64_le(mut hdr, raw_len)
	append_u64_le(mut hdr, comp_len)
	crc := sys.crc32c_update_ptr(0, hdr.data, hdr.len)
	return if comp.len == 0 { crc } else { sys.crc32c_update_ptr(crc, comp.data, comp.len) }
}

struct CdcChunkSink {
	limit u64
mut:
	out   []u8
	total u64
	hit   bool
}

fn cdc_decompress_cb(chunk []u8, userdata voidptr) int {
	mut sink := unsafe { &CdcChunkSink(userdata) }
	if chunk.len <= 0 {
		return 0
	}
	add := u64(chunk.len)
	if add > sink.limit || sink.total > sink.limit - add {
		sink.hit = true
		return 0
	}
	sink.out << chunk
	sink.total += add
	return chunk.len
}

fn zlib_decompress_bounded(compressed []u8, max_bytes u64) ![]u8 {
	if compressed.len == 0 {
		return []u8{}
	}
	if max_bytes == 0 || max_bytes > u64(0x7fffffff) {
		return error('cdc_archive: invalid decompression cap ${max_bytes}')
	}
	mut sink := &CdcChunkSink{
		limit: max_bytes
		out:   []u8{}
	}
	_ = zlib.decompress_with_callback(compressed, cdc_decompress_cb, sink) or {
		if sink.hit {
			return error('cdc_archive: pack exceeded decompression bomb cap ${max_bytes} B')
		}
		return error('cdc_archive: zlib decompression failed: ${err}')
	}
	if sink.hit {
		return error('cdc_archive: pack exceeded decompression bomb cap ${max_bytes} B')
	}
	return sink.out
}

fn init_cdc_gear_table() [256]u64 {
	mut tbl := [256]u64{}
	mut state := u64(0x9e3779b97f4a7c15)
	for i := 0; i < 256; i++ {
		state += u64(0x9e3779b97f4a7c15)
		mut z := state
		z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
		z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
		tbl[i] = z ^ (z >> 31)
	}
	return tbl
}

const cdc_gear_table = init_cdc_gear_table()

fn validate_cdc_config(cfg CdcChunkConfig) !CdcChunkConfig {
	eff_min := if cfg.min_bytes == 0 { cdc_default_min_chunk } else { cfg.min_bytes }
	eff_avg := if cfg.avg_bytes == 0 { cdc_default_avg_chunk } else { cfg.avg_bytes }
	eff_max := if cfg.max_bytes == 0 { cdc_default_max_chunk } else { cfg.max_bytes }
	eff_cap := if cfg.max_decompressed_bytes == 0 {
		cdc_default_max_decompressed_bytes
	} else {
		cfg.max_decompressed_bytes
	}
	if eff_min <= 0 || eff_avg < eff_min || eff_max < eff_avg {
		return error('cdc_archive: invalid chunk bounds min=${eff_min} avg=${eff_avg} max=${eff_max}')
	}
	if eff_cap > u64(0x7fffffff) {
		return error('cdc_archive: max_decompressed_bytes ${eff_cap} exceeds 2 GiB limit')
	}
	return CdcChunkConfig{
		min_bytes:              eff_min
		avg_bytes:              eff_avg
		max_bytes:              eff_max
		max_decompressed_bytes: eff_cap
	}
}

fn cdc_avg_mask(avg_bytes int) u64 {
	mut p := u64(1)
	target := u64(avg_bytes)
	for p < target && p < (u64(1) << 31) {
		p <<= 1
	}
	return p - u64(1)
}

fn validate_cdc_name(name string) ! {
	if name.len == 0 || name.contains('\x00') || name.contains('\\') || name.starts_with('/') {
		return error('cdc_archive: invalid entry name "${name}"')
	}
	for seg in name.split('/') {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('cdc_archive: traversal segment in entry name "${name}"')
		}
	}
}

fn resolve_cdc_group(entry CdcArchiveEntry) string {
	if entry.group.trim_space().len > 0 {
		return entry.group.trim_space()
	}
	if entry.name.contains('/') {
		return entry.name.all_before('/')
	}
	return 'default'
}

// cdc_chunk_bytes splits data into deterministic rolling-hash content-defined
// spans in [min_bytes, max_bytes] targeting avg_bytes.
pub fn cdc_chunk_bytes(data []u8, cfg CdcChunkConfig) ![]CdcChunkSpan {
	vcfg := validate_cdc_config(cfg)!
	if data.len == 0 {
		return []CdcChunkSpan{}
	}
	mask := cdc_avg_mask(vcfg.avg_bytes)
	mut spans := []CdcChunkSpan{}
	mut start := 0
	mut h := u64(0)
	for i := 0; i < data.len; i++ {
		h = (h << 1) + cdc_gear_table[data[i]]
		chunk_len := (i - start) + 1
		if chunk_len >= vcfg.max_bytes || (chunk_len >= vcfg.min_bytes && (h & mask) == 0) {
			spans << CdcChunkSpan{
				offset: start
				length: chunk_len
			}
			start = i + 1
			h = 0
		}
	}
	if start < data.len {
		spans << CdcChunkSpan{
			offset: start
			length: data.len - start
		}
	}
	return spans
}

struct CdcBuildState {
	cfg CdcChunkConfig
mut:
	group_order  []string
	group_raw    map[string][]u8
	chunk_by_sha map[string]int
	chunks       []CdcChunkRef
	entries      []CdcEntryMeta
	seen_names   map[string]bool
	total_chunks int
	dedup_chunks int
	raw_bytes    u64
	dedup_bytes  u64
	dedup_saved  u64
}

fn new_cdc_build_state(cfg CdcChunkConfig) !CdcBuildState {
	vcfg := validate_cdc_config(cfg)!
	return CdcBuildState{
		cfg:          vcfg
		group_order:  []string{}
		group_raw:    map[string][]u8{}
		chunk_by_sha: map[string]int{}
		chunks:       []CdcChunkRef{}
		entries:      []CdcEntryMeta{}
		seen_names:   map[string]bool{}
	}
}

fn (mut st CdcBuildState) release_buffers() {
	st.group_order.clear()
	st.group_raw.clear()
	st.chunk_by_sha.clear()
	st.chunks.clear()
	st.entries.clear()
	st.seen_names.clear()
}

fn (mut st CdcBuildState) add_entry(entry CdcArchiveEntry) ! {
	validate_cdc_name(entry.name)!
	if entry.name in st.seen_names {
		return error('cdc_archive: duplicate entry name "${entry.name}"')
	}
	if st.entries.len >= cdc_max_entries || st.seen_names.len >= cdc_max_entries {
		return error('cdc_archive: entry count exceeds limit ${cdc_max_entries}')
	}
	group := resolve_cdc_group(entry)
	validate_cdc_name(group)!
	spans := cdc_chunk_bytes(entry.data, st.cfg)!
	mut chunk_idxs := []int{cap: spans.len}
	for sp in spans {
		slice := entry.data[sp.offset..sp.offset + sp.length]
		digest := sha256.sum(slice)
		mut raw_sha := [32]u8{}
		for i := 0; i < 32; i++ {
			raw_sha[i] = digest[i]
		}
		sha_hex := hex.encode(digest)
		st.total_chunks++
		st.raw_bytes += u64(slice.len)
		if existing_idx := st.chunk_by_sha[sha_hex] {
			st.dedup_chunks++
			st.dedup_saved += u64(slice.len)
			chunk_idxs << existing_idx
			continue
		}
		if st.chunks.len >= cdc_max_unique_chunks || st.chunk_by_sha.len >= cdc_max_unique_chunks {
			return error('cdc_archive: unique chunk count exceeds limit ${cdc_max_unique_chunks}')
		}
		if group !in st.group_raw {
			if st.group_order.len >= cdc_max_groups || st.group_raw.len >= cdc_max_groups {
				return error('cdc_archive: group count exceeds limit ${cdc_max_groups}')
			}
			st.group_order << group
			st.group_raw[group] = []u8{}
		}
		pack_idx := st.group_order.index(group)
		mut pbuf := st.group_raw[group]
		pack_off := pbuf.len
		pbuf << slice
		st.group_raw[group] = pbuf
		new_idx := st.chunks.len
		st.chunk_by_sha[sha_hex] = new_idx
		st.chunks << CdcChunkRef{
			sha256_hex: sha_hex
			sha256_raw: raw_sha
			pack_idx:   pack_idx
			pack_off:   pack_off
			raw_len:    slice.len
		}
		st.dedup_bytes += u64(slice.len)
		chunk_idxs << new_idx
	}
	st.seen_names[entry.name] = true
	st.entries << CdcEntryMeta{
		name:       entry.name
		group:      group
		raw_size:   u64(entry.data.len)
		chunk_idxs: chunk_idxs
	}
}

fn (st &CdcBuildState) compress_packs() !([][]u8, u64) {
	mut packs := [][]u8{cap: st.group_order.len}
	mut packed_total := u64(0)
	for g in st.group_order {
		raw_pack := st.group_raw[g]
		if u64(raw_pack.len) > st.cfg.max_decompressed_bytes {
			return error('cdc_archive: group "${g}" uncompressed pack ${raw_pack.len} B exceeds bomb cap ${st.cfg.max_decompressed_bytes} B')
		}
		comp := zlib.compress(raw_pack) or {
			return error('cdc_archive: zlib compress failed for group "${g}": ${err}')
		}
		packs << comp
		packed_total += u64(comp.len)
	}
	return packs, packed_total
}

// ArchiveMeter performs dry-run rolling CDC + SHA-256 dedup + pack size estimation
// completely in memory without writing any files to disk.
pub struct ArchiveMeter {
mut:
	state CdcBuildState
}

pub fn new_archive_meter(cfg CdcChunkConfig) !ArchiveMeter {
	return ArchiveMeter{
		state: new_cdc_build_state(cfg)!
	}
}

pub fn (mut m ArchiveMeter) add(entry CdcArchiveEntry) ! {
	m.state.add_entry(entry)!
}

pub fn (m &ArchiveMeter) estimate() !CdcEstimate {
	_, packed_bytes := m.state.compress_packs()!
	return CdcEstimate{
		entry_count:            m.state.entries.len
		pack_count:             m.state.group_order.len
		total_chunks:           m.state.total_chunks
		unique_chunks:          m.state.chunks.len
		dedup_chunks:           m.state.dedup_chunks
		raw_bytes:              m.state.raw_bytes
		dedup_bytes:            m.state.dedup_bytes
		dedup_saved_bytes:      m.state.dedup_saved
		estimated_packed_bytes: packed_bytes
	}
}

fn serialize_cdc_archive(st &CdcBuildState, packs [][]u8) []u8 {
	mut buf := []u8{}
	buf << cdc_archive_magic.bytes()
	append_u32_le(mut buf, cdc_archive_version)
	append_u32_le(mut buf, u32(packs.len))
	for i := 0; i < packs.len; i++ {
		g := st.group_order[i]
		raw_len := u64(st.group_raw[g].len)
		comp := packs[i]
		comp_len := u64(comp.len)
		append_u32_le(mut buf, u32(g.len))
		buf << g.bytes()
		append_u64_le(mut buf, raw_len)
		append_u64_le(mut buf, comp_len)
		append_u32_le(mut buf, cdc_pack_crc32c(g, raw_len, comp_len, comp))
		buf << comp
	}
	append_u32_le(mut buf, u32(st.chunks.len))
	for ch in st.chunks {
		for b in ch.sha256_raw {
			buf << b
		}
		append_u32_le(mut buf, u32(ch.pack_idx))
		append_u32_le(mut buf, u32(ch.pack_off))
		append_u32_le(mut buf, u32(ch.raw_len))
	}
	append_u32_le(mut buf, u32(st.entries.len))
	for e in st.entries {
		append_u32_le(mut buf, u32(e.name.len))
		buf << e.name.bytes()
		append_u32_le(mut buf, u32(e.group.len))
		buf << e.group.bytes()
		append_u64_le(mut buf, e.raw_size)
		append_u32_le(mut buf, u32(e.chunk_idxs.len))
		for ci in e.chunk_idxs {
			append_u32_le(mut buf, u32(ci))
		}
	}
	crc := crc32c(buf)
	sha := sha256_bytes32(buf)
	append_u32_le(mut buf, crc)
	for b in sha {
		buf << b
	}
	return buf
}

// write_cdc_archive_atomic packs entries with rolling CDC, SHA-256 dedup, and
// name-grouped zlib compression, then writes with cold readback verification
// and atomic install/exchange (mode 0600).
pub fn write_cdc_archive_atomic(path string, entries []CdcArchiveEntry, cfg CdcChunkConfig) !CdcArchiveStats {
	if path.len == 0 {
		return error('write_cdc_archive_atomic: path must be non-empty')
	}
	mut st := new_cdc_build_state(cfg)!
	defer {
		st.release_buffers()
	}
	for e in entries {
		st.add_entry(e)!
	}
	comp_packs, packed_bytes := st.compress_packs()!
	buf := serialize_cdc_archive(&st, comp_packs)
	stats := CdcArchiveStats{
		entry_count:   st.entries.len
		pack_count:    comp_packs.len
		total_chunks:  st.total_chunks
		unique_chunks: st.chunks.len
		dedup_chunks:  st.dedup_chunks
		raw_bytes:     st.raw_bytes
		dedup_bytes:   st.dedup_bytes
		dedup_saved:   st.dedup_saved
		packed_bytes:  packed_bytes
		archive_bytes: u64(buf.len)
	}
	// Reclaim builder buffers prior to disk I/O and readback verification.
	st.release_buffers()
	parent := os.dir(path)
	if parent.len > 0 && !os.is_dir(parent) {
		os.mkdir_all(parent)!
	}
	tmp_path := unique_temp_path(path)
	fd := sys.open_mode(tmp_path, sys.o_rdwr | sys.o_creat | sys.o_excl | disk_open_safe_flags,
		u32(0o600))
	if fd < 0 {
		return error('write_cdc_archive_atomic: open failed for ${tmp_path} (errno=${sys.last_errno()})')
	}
	wn := pwrite_all(fd, buf.data, buf.len, 0)
	if wn != buf.len {
		if sys.close(fd) != 0 {
			eprintln('[cdc_archive] WARN: close failed on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'cdc_archive_tmp')
		return error('write_cdc_archive_atomic: short write ${wn}/${buf.len} on ${tmp_path}')
	}
	full_sha := sha256_bytes32(buf)
	verify_cold_readback_sha256(fd, u64(buf.len), full_sha, false, 'cdc_archive_tmp') or {
		if sys.close(fd) != 0 {
			eprintln('[cdc_archive] WARN: close failed after readback error on ${tmp_path} (errno=${sys.last_errno()})')
		}
		remove_tmp_checked(tmp_path, 'cdc_archive_tmp')
		return error('write_cdc_archive_atomic: ${err}')
	}
	if sys.close(fd) != 0 {
		remove_tmp_checked(tmp_path, 'cdc_archive_tmp')
		return error('write_cdc_archive_atomic: close failed on ${tmp_path} (errno=${sys.last_errno()})')
	}
	atomic_install_or_exchange_file(tmp_path, path, 'cdc_archive_tmp') or {
		if os.exists(tmp_path) {
			remove_tmp_checked(tmp_path, 'cdc_archive_tmp')
		}
		return error('write_cdc_archive_atomic: ${err}')
	}
	return stats
}

struct CdcParsedPacks {
	packs         [][]u8
	pack_ok       []bool
	corrupt_packs []int
	packed_bytes  u64
	next_pos      int
}

struct CdcPackFrame {
	gname        string
	declared_raw u64
	comp_len     u64
	declared_crc u32
	comp         []u8
	next_pos     int
}

fn read_cdc_pack_frame(body []u8, start_pos int, body_len int, pi int) !CdcPackFrame {
	mut pos := start_pos
	if body_len - pos < 4 {
		return error('read_cdc_archive_verified: truncated group length at pack ${pi}')
	}
	glen_u := read_u32_le(body, pos)
	pos += 4
	if glen_u == 0 || u64(glen_u) > u64(body_len - pos) || u64(body_len - pos) - u64(glen_u) < 20 {
		return error('read_cdc_archive_verified: truncated group metadata at pack ${pi}')
	}
	gname := body[pos..pos + int(glen_u)].bytestr()
	pos += int(glen_u)
	declared_raw := read_u64_le(body, pos)
	pos += 8
	comp_len := read_u64_le(body, pos)
	pos += 8
	declared_crc := read_u32_le(body, pos)
	pos += 4
	if comp_len > u64(body_len - pos) || comp_len > u64(0x7fffffff) {
		return error('read_cdc_archive_verified: truncated compressed pack ${pi}')
	}
	comp := body[pos..pos + int(comp_len)]
	return CdcPackFrame{
		gname:        gname
		declared_raw: declared_raw
		comp_len:     comp_len
		declared_crc: declared_crc
		comp:         comp
		next_pos:     pos + int(comp_len)
	}
}

fn scan_corrupt_cdc_packs_crc(body []u8, pack_count int) []int {
	mut pos := 16
	mut bad := []int{}
	for pi := 0; pi < pack_count; pi++ {
		fr := read_cdc_pack_frame(body, pos, body.len, pi) or {
			eprintln('[cdc_archive] WARN: CRC scan stopped at pack ${pi}: ${err}')
			break
		}
		pos = fr.next_pos
		if cdc_pack_crc32c(fr.gname, fr.declared_raw, fr.comp_len, fr.comp) != fr.declared_crc {
			bad << pi
		}
	}
	return bad
}

fn parse_cdc_packs(body []u8, start_pos int, body_len int, pack_count int, vcfg CdcChunkConfig, allow_corrupt bool) !CdcParsedPacks {
	mut pos := start_pos
	mut packs := [][]u8{cap: pack_count}
	mut pack_ok := []bool{len: pack_count, init: false}
	mut corrupt_packs := []int{}
	mut total_decompressed := u64(0)
	mut packed_bytes := u64(0)
	for pi := 0; pi < pack_count; pi++ {
		fr := read_cdc_pack_frame(body, pos, body_len, pi)!
		pos = fr.next_pos
		actual_crc := cdc_pack_crc32c(fr.gname, fr.declared_raw, fr.comp_len, fr.comp)
		if actual_crc != fr.declared_crc {
			if !allow_corrupt {
				bad := scan_corrupt_cdc_packs_crc(body, pack_count)
				return error('read_cdc_archive_verified: pack ${pi} CRC32C mismatch (corrupt_packs=${bad})')
			}
			corrupt_packs << pi
			packs << []u8{}
			continue
		}
		validate_cdc_name(fr.gname) or {
			if !allow_corrupt {
				return err
			}
			corrupt_packs << pi
			packs << []u8{}
			continue
		}
		if fr.declared_raw > vcfg.max_decompressed_bytes
			|| fr.declared_raw > vcfg.max_decompressed_bytes - total_decompressed {
			if !allow_corrupt {
				return error('read_cdc_archive_verified: pack ${pi} exceeds decompression bomb cap ${vcfg.max_decompressed_bytes} B')
			}
			corrupt_packs << pi
			packs << []u8{}
			continue
		}
		dec := zlib_decompress_bounded(fr.comp, vcfg.max_decompressed_bytes - total_decompressed) or {
			if !allow_corrupt {
				return err
			}
			corrupt_packs << pi
			packs << []u8{}
			continue
		}
		if u64(dec.len) != fr.declared_raw {
			if !allow_corrupt {
				return error('read_cdc_archive_verified: pack ${pi} decompressed len ${dec.len} != declared ${fr.declared_raw}')
			}
			corrupt_packs << pi
			packs << []u8{}
			continue
		}
		if fr.comp_len > ~u64(0) - packed_bytes {
			return error('read_cdc_archive_verified: packed_bytes overflow at pack ${pi}')
		}
		packed_bytes += fr.comp_len
		total_decompressed += u64(dec.len)
		packs << dec
		pack_ok[pi] = true
	}
	return CdcParsedPacks{
		packs:         packs
		pack_ok:       pack_ok
		corrupt_packs: corrupt_packs
		packed_bytes:  packed_bytes
		next_pos:      pos
	}
}

fn check_cdc_trailer(raw []u8) (bool, []u8) {
	body_len := raw.len - cdc_archive_trailer_bytes
	body := raw[..body_len]
	exp_crc := read_u32_le(raw, body_len)
	if crc32c(body) != exp_crc {
		return false, body
	}
	mut exp_sha := [32]u8{}
	for i := 0; i < 32; i++ {
		exp_sha[i] = raw[body_len + 4 + i]
	}
	return sha256_equal(sha256_bytes32(body), exp_sha), body
}

fn decode_cdc_archive_internal(path string, cfg CdcChunkConfig, allow_corrupt bool) !CdcSalvageResult {
	op := if allow_corrupt { 'salvage_cdc_archive' } else { 'read_cdc_archive_verified' }
	vcfg := validate_cdc_config(cfg)!
	raw := read_bytes_safe_nofollow(path)!
	if raw.len < 16 + cdc_archive_trailer_bytes {
		return error('${op}: archive truncated (${raw.len} B)')
	}
	trailer_ok, body := check_cdc_trailer(raw)
	body_len := body.len
	if !allow_corrupt && !trailer_ok {
		if body[..8].bytestr() == cdc_archive_magic && read_u32_le(body, 8) == cdc_archive_version {
			pc := read_u32_le(body, 12)
			if pc <= u32(cdc_max_groups)
				&& u64(pc) <= u64(body_len - 16) / u64(cdc_pack_min_header_bytes) {
				bad := scan_corrupt_cdc_packs_crc(body, int(pc))
				if bad.len > 0 {
					return error('${op}: archive trailer CRC32C/SHA-256 mismatch (corrupt_packs=${bad})')
				}
			}
		}
		return error('${op}: archive trailer CRC32C/SHA-256 mismatch')
	}
	if body[..8].bytestr() != cdc_archive_magic {
		return error('${op}: invalid magic')
	}
	ver := read_u32_le(body, 8)
	if ver != cdc_archive_version {
		return error('${op}: unsupported version ${ver}')
	}
	pack_count_u := read_u32_le(body, 12)
	if pack_count_u > u32(cdc_max_groups)
		|| u64(pack_count_u) > u64(body_len - 16) / u64(cdc_pack_min_header_bytes) {
		return error('${op}: invalid pack count ${pack_count_u}')
	}
	parsed_packs := parse_cdc_packs(body, 16, body_len, int(pack_count_u), vcfg, allow_corrupt)!
	packs := parsed_packs.packs
	pack_ok := parsed_packs.pack_ok
	mut pos := parsed_packs.next_pos
	if body_len - pos < 4 {
		return error('${op}: truncated chunk count')
	}
	chunk_count_u := read_u32_le(body, pos)
	pos += 4
	if chunk_count_u > u32(cdc_max_unique_chunks)
		|| u64(chunk_count_u) > u64(body_len - pos) / 44 {
		return error('${op}: invalid chunk count ${chunk_count_u}')
	}
	chunk_count := int(chunk_count_u)
	mut chunks := []CdcChunkRef{cap: chunk_count}
	mut chunk_ok := []bool{len: chunk_count, init: false}
	mut dedup_bytes := u64(0)
	mut unique_ok := 0
	for ci := 0; ci < chunk_count; ci++ {
		mut raw_sha := [32]u8{}
		copy(mut raw_sha[..], body[pos..pos + 32])
		pos += 32
		pidx_u := read_u32_le(body, pos)
		poff_u := read_u32_le(body, pos + 4)
		rlen_u := read_u32_le(body, pos + 8)
		pos += 12
		mut ok := u64(pidx_u) < u64(packs.len) && pack_ok[int(pidx_u)]
		mut pidx := 0
		mut poff := 0
		mut rlen := 0
		if ok {
			pidx = int(pidx_u)
			pack_len_u := u64(packs[pidx].len)
			if u64(poff_u) > pack_len_u || u64(rlen_u) > pack_len_u - u64(poff_u) {
				if !allow_corrupt {
					return error('${op}: chunk ${ci} out of pack bounds')
				}
				ok = false
			} else {
				poff = int(poff_u)
				rlen = int(rlen_u)
				slice := unsafe { packs[pidx][poff..poff + rlen] }
				if !sha256_equal(sha256_bytes32(slice), raw_sha) {
					if !allow_corrupt {
						return error('${op}: chunk ${ci} SHA-256 mismatch')
					}
					ok = false
				} else if u64(rlen_u) > vcfg.max_decompressed_bytes
					|| dedup_bytes > vcfg.max_decompressed_bytes - u64(rlen_u) {
					if !allow_corrupt {
						return error('${op}: chunk ${ci} exceeds decompression bomb cap ${vcfg.max_decompressed_bytes} B')
					}
					ok = false
				} else {
					dedup_bytes += u64(rlen_u)
				}
			}
		} else if !allow_corrupt {
			return error('${op}: chunk ${ci} out of pack bounds')
		}
		chunk_ok[ci] = ok
		if ok {
			unique_ok++
		}
		chunks << CdcChunkRef{
			sha256_hex: if ok { hex.encode(raw_sha[..]) } else { '' }
			sha256_raw: raw_sha
			pack_idx:   if ok { pidx } else { -1 }
			pack_off:   if ok { poff } else { 0 }
			raw_len:    if ok { rlen } else { 0 }
		}
	}
	if body_len - pos < 4 {
		return error('${op}: truncated entry count')
	}
	entry_count_u := read_u32_le(body, pos)
	pos += 4
	if entry_count_u > u32(cdc_max_entries) || u64(entry_count_u) > u64(body_len - pos) / 22 {
		return error('${op}: invalid entry count ${entry_count_u}')
	}
	mut entries := []CdcEntryMeta{}
	mut corrupt_entries := []string{}
	mut seen_names := map[string]bool{}
	mut total_chunks := 0
	mut raw_bytes := u64(0)
	max_logical_cap := if vcfg.max_decompressed_bytes < u64(0x7fffffff) {
		vcfg.max_decompressed_bytes
	} else {
		u64(0x7fffffff)
	}
	for ei := 0; ei < int(entry_count_u); ei++ {
		if body_len - pos < 4 {
			return error('${op}: truncated entry name len at ${ei}')
		}
		nlen_u := read_u32_le(body, pos)
		pos += 4
		if nlen_u == 0 || u64(nlen_u) > u64(body_len - pos)
			|| u64(body_len - pos) - u64(nlen_u) < 4 {
			return error('${op}: truncated entry name at ${ei}')
		}
		name := body[pos..pos + int(nlen_u)].bytestr()
		validate_cdc_name(name)!
		if name in seen_names {
			return error('cdc_archive: duplicate entry name "${name}"')
		}
		seen_names[name] = true
		pos += int(nlen_u)
		glen_u := read_u32_le(body, pos)
		pos += 4
		if glen_u == 0 || u64(glen_u) > u64(body_len - pos)
			|| u64(body_len - pos) - u64(glen_u) < 12 {
			return error('${op}: truncated entry group at ${ei}')
		}
		group := body[pos..pos + int(glen_u)].bytestr()
		validate_cdc_name(group)!
		pos += int(glen_u)
		declared_sz := read_u64_le(body, pos)
		pos += 8
		n_cidx_u := read_u32_le(body, pos)
		pos += 4
		if u64(n_cidx_u) > u64(body_len - pos) / 4 {
			return error('${op}: truncated entry chunk list at ${ei}')
		}
		mut cidxs := []int{cap: int(n_cidx_u)}
		mut calc_sz := u64(0)
		mut entry_ok := true
		for _ in 0 .. int(n_cidx_u) {
			cidx_u := read_u32_le(body, pos)
			pos += 4
			if u64(cidx_u) >= u64(chunks.len) || !chunk_ok[int(cidx_u)] {
				if !allow_corrupt {
					return error('${op}: entry "${name}" references invalid chunk ${cidx_u}')
				}
				entry_ok = false
				continue
			}
			cidx := int(cidx_u)
			chunk_len_u := u64(chunks[cidx].raw_len)
			if chunk_len_u > max_logical_cap || calc_sz > max_logical_cap - chunk_len_u {
				if !allow_corrupt {
					return error('${op}: entry "${name}" exceeds decompression bomb cap ${max_logical_cap} B')
				}
				entry_ok = false
				continue
			}
			calc_sz += chunk_len_u
			cidxs << cidx
		}
		if entry_ok && calc_sz != declared_sz {
			if !allow_corrupt {
				return error('${op}: entry "${name}" size mismatch (${calc_sz} != ${declared_sz})')
			}
			entry_ok = false
		}
		if entry_ok && (declared_sz > max_logical_cap || raw_bytes > max_logical_cap - declared_sz) {
			if !allow_corrupt {
				return error('${op}: total logical entry bytes exceed decompression bomb cap ${max_logical_cap} B')
			}
			entry_ok = false
		}
		if !entry_ok {
			corrupt_entries << name
			continue
		}
		total_chunks += cidxs.len
		raw_bytes += declared_sz
		entries << CdcEntryMeta{ name: name, group: group, raw_size: declared_sz, chunk_idxs: cidxs }
	}
	if pos != body_len {
		return error('${op}: trailing bytes in archive body (${body_len - pos} B)')
	}
	dedup_saved := if raw_bytes >= dedup_bytes { raw_bytes - dedup_bytes } else { u64(0) }
	return CdcSalvageResult{
		archive:         CdcArchive{
			stats:                  CdcArchiveStats{
				entry_count:   entries.len
				pack_count:    packs.len - parsed_packs.corrupt_packs.len
				total_chunks:  total_chunks
				unique_chunks: unique_ok
				dedup_chunks:  if total_chunks >= unique_ok { total_chunks - unique_ok } else { 0 }
				raw_bytes:     raw_bytes
				dedup_bytes:   dedup_bytes
				dedup_saved:   dedup_saved
				packed_bytes:  parsed_packs.packed_bytes
				archive_bytes: u64(raw.len)
			}
			packs:                  packs
			chunks:                 chunks
			entries:                entries
			max_decompressed_bytes: vcfg.max_decompressed_bytes
		}
		trailer_valid:   trailer_ok
		corrupt_packs:   parsed_packs.corrupt_packs
		corrupt_entries: corrupt_entries
	}
}

pub fn read_cdc_archive_verified(path string, cfg CdcChunkConfig) !CdcArchive {
	return decode_cdc_archive_internal(path, cfg, false)!.archive
}

pub fn (a &CdcArchive) extract_entry(name string) ![]u8 {
	cap_limit := if a.max_decompressed_bytes > 0 && a.max_decompressed_bytes < u64(0x7fffffff) {
		a.max_decompressed_bytes
	} else {
		u64(0x7fffffff)
	}
	for e in a.entries {
		if e.name != name {
			continue
		}
		if e.raw_size > cap_limit {
			return error('cdc_archive: entry "${name}" size ${e.raw_size} exceeds decompression bomb cap ${cap_limit} B')
		}
		mut out := []u8{cap: int(e.raw_size)}
		mut total := u64(0)
		for ci in e.chunk_idxs {
			if ci < 0 || ci >= a.chunks.len {
				return error('cdc_archive: entry "${name}" invalid chunk index ${ci}')
			}
			ch := a.chunks[ci]
			if ch.pack_idx < 0 || ch.pack_idx >= a.packs.len || ch.pack_off < 0 || ch.raw_len < 0
				|| ch.pack_off > a.packs[ch.pack_idx].len
				|| ch.raw_len > a.packs[ch.pack_idx].len - ch.pack_off {
				return error('cdc_archive: entry "${name}" chunk ${ci} out of pack bounds')
			}
			add := u64(ch.raw_len)
			if add > cap_limit || total > cap_limit - add {
				return error('cdc_archive: entry "${name}" exceeds decompression bomb cap ${cap_limit} B')
			}
			total += add
			out << a.packs[ch.pack_idx][ch.pack_off..ch.pack_off + ch.raw_len]
		}
		if total != e.raw_size {
			return error('cdc_archive: entry "${name}" extracted size ${total} != declared ${e.raw_size}')
		}
		return out
	}
	return error('cdc_archive: entry not found "${name}"')
}
