module media

import os
import sync

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

fn C.openat(dirfd int, pathname &char, flags int, mode u32) int
fn C.fstat(fd int, buf &C.stat) int

const media_dir_safe_flags = C.O_RDONLY | C.O_DIRECTORY | C.O_NOFOLLOW | C.O_CLOEXEC
const media_file_safe_flags = C.O_RDONLY | C.O_NOFOLLOW | C.O_NONBLOCK | C.O_CLOEXEC
const media_s_ifmt = u32(0o170000)
const media_s_ifreg = u32(0o100000)

@[heap]
struct AllowedModelRootsState {
mut:
	mu    sync.Mutex
	roots []string
}

const global_allowed_model_roots = &AllowedModelRootsState{}

fn canonicalize_root_list(roots_csv string) []string {
	mut out := []string{}
	for raw in roots_csv.split(',') {
		t := raw.trim_space()
		if t.len == 0 || !os.exists(t) || !os.is_dir(t) {
			continue
		}
		canon := os.real_path(t).trim_space().trim_right('/')
		if canon.len == 0 {
			continue
		}
		if canon !in out {
			out << canon
		}
	}
	return out
}

// configure_allowed_model_roots registers operator-approved canonical directories
// that symlinks inside model/adapter directories may target. Empty (default)
// confines every entry strictly inside its immediate configured directory.
pub fn configure_allowed_model_roots(roots_csv string) {
	parsed := canonicalize_root_list(roots_csv)
	mut st := unsafe { global_allowed_model_roots }
	st.mu.@lock()
	st.roots = parsed
	st.mu.unlock()
}

pub fn allowed_model_roots() []string {
	mut st := unsafe { global_allowed_model_roots }
	st.mu.@lock()
	out := st.roots.clone()
	st.mu.unlock()
	return out
}

fn canonical_path_within(root_canon string, cand_canon string) bool {
	if root_canon.len == 0 || cand_canon.len == 0 {
		return false
	}
	return cand_canon == root_canon || cand_canon.starts_with(root_canon + '/')
}

// path_is_inside_allowed_roots validates that `candidate` (following symlinks only
// when the canonical target lands inside `root_dir` OR an explicitly configured
// `--allowed-model-roots` directory) is confined and non-escaping.
pub fn path_is_inside_allowed_roots(root_dir string, candidate string) bool {
	if root_dir.len == 0 || candidate.len == 0 || candidate.contains('\x00') {
		return false
	}
	if !os.exists(candidate) {
		return false
	}
	cand_canon := os.real_path(candidate).trim_space().trim_right('/')
	if cand_canon.len == 0 {
		return false
	}
	root_canon := os.real_path(root_dir).trim_space().trim_right('/')
	if canonical_path_within(root_canon, cand_canon) {
		return true
	}
	// Symlinks escaping root_dir are only permitted when targeting an explicit allowed root.
	for allowed_root in allowed_model_roots() {
		if canonical_path_within(allowed_root, cand_canon) {
			return true
		}
	}
	return false
}

// PinnedSafetensorsHandle owns a dirfd-verified regular-file descriptor bound
// to its (st_dev, st_ino) identity to eliminate open-after-verify TOCTOU windows.
@[heap]
pub struct PinnedSafetensorsHandle {
pub:
	fd   int = -1
	path string
	dev  u64
	ino  u64
mut:
	closed bool
}

pub fn (h &PinnedSafetensorsHandle) verify_identity() ! {
	if h.closed || h.fd < 0 {
		return error('PinnedSafetensorsHandle: handle is closed')
	}
	mut st := C.stat{}
	if C.fstat(h.fd, &st) != 0 {
		return error('PinnedSafetensorsHandle: fstat failed on ${h.path} (errno=${C.errno})')
	}
	if (u32(st.st_mode) & media_s_ifmt) != media_s_ifreg {
		return error('PinnedSafetensorsHandle: pinned fd is not a regular file: ${h.path}')
	}
	if u64(st.st_dev) != h.dev || u64(st.st_ino) != h.ino {
		return error('PinnedSafetensorsHandle: identity mismatch on ${h.path}')
	}
}

pub fn (mut h PinnedSafetensorsHandle) close() ! {
	if h.closed || h.fd < 0 {
		h.closed = true
		return
	}
	h.closed = true
	if C.close(h.fd) != 0 {
		return error('PinnedSafetensorsHandle: close failed on ${h.path} (errno=${C.errno})')
	}
}

// resolve_confined_safetensors_pinned validates `rel_name` against `base_dir`
// (and optional `--allowed-model-roots`) and returns a caller-owned fd-pinned
// handle whose descriptor remains open until `close()` is called.
pub fn resolve_confined_safetensors_pinned(base_dir string, rel_name string) !&PinnedSafetensorsHandle {
	dir := base_dir.trim_space()
	if dir.len == 0 {
		return error('adapter directory is not configured')
	}
	if !os.is_dir(dir) {
		return error('configured adapter directory does not exist')
	}
	name := rel_name.trim_space()
	if name.len == 0 {
		return error('adapter path must not be empty')
	}
	if name.contains('\x00') || name.contains('\\') || name.starts_with('/') {
		return error('adapter path must be a clean relative .safetensors filename')
	}
	if !name.to_lower().ends_with('.safetensors') {
		return error('adapter path must end with .safetensors')
	}
	for seg in name.split('/') {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('adapter path contains invalid traversal segment')
		}
	}
	candidate := os.join_path(dir, name)
	if !os.exists(candidate) {
		return error('adapter file not found')
	}
	if !path_is_inside_allowed_roots(dir, candidate) {
		return error('adapter path escapes configured root directory')
	}
	canon := os.real_path(candidate).trim_space().trim_right('/')
	if !os.is_file(canon) {
		return error('adapter target is not a regular file')
	}
	// Pin via dirfd-relative walk under the canonicalized owning root (base_dir
	// or the matching explicitly configured allowed root) with zero TOCTOU gap.
	dir_canon := os.real_path(dir).trim_space().trim_right('/')
	mut pin_root := ''
	mut pin_rel := ''
	if canonical_path_within(dir_canon, canon) {
		pin_root = dir_canon
		pin_rel = name
	} else {
		for allowed_root in allowed_model_roots() {
			if canonical_path_within(allowed_root, canon) && canon.len > allowed_root.len + 1 {
				pin_root = allowed_root
				pin_rel = canon[allowed_root.len + 1..]
				break
			}
		}
	}
	if pin_root.len == 0 || pin_rel.len == 0 {
		return error('adapter path escapes configured root directory')
	}
	vfd, pinned_path := open_confined_safetensors(pin_root, pin_rel)!
	mut st := C.stat{}
	if C.fstat(vfd, &st) != 0 {
		err_no := C.errno
		if C.close(vfd) != 0 {
			eprintln('[media] WARN: close failed after fstat error on pinned adapter fd (errno=${C.errno})')
		}
		return error('resolve_confined_safetensors_pinned: fstat failed (errno=${err_no})')
	}
	if (u32(st.st_mode) & media_s_ifmt) != media_s_ifreg {
		if C.close(vfd) != 0 {
			eprintln('[media] WARN: close failed on non-regular pinned adapter fd (errno=${C.errno})')
		}
		return error('adapter target is not a regular file')
	}
	return &PinnedSafetensorsHandle{
		fd:     vfd
		path:   pinned_path
		dev:    u64(st.st_dev)
		ino:    u64(st.st_ino)
		closed: false
	}
}

// resolve_confined_safetensors_path validates a caller-supplied relative `.safetensors`
// adapter/model filename against `base_dir` (and optional `--allowed-model-roots` for
// operator-managed symlinks), rejecting absolute paths, `..`, NUL, and backslashes.
pub fn resolve_confined_safetensors_path(base_dir string, rel_name string) !string {
	mut handle := resolve_confined_safetensors_pinned(base_dir, rel_name)!
	defer {
		handle.close() or {
			eprintln('[media] WARN: ${err}')
		}
	}
	handle.verify_identity()!
	return handle.path
}

// open_confined_safetensors walks `rel_name` step-by-step under `base_dir` using
// dirfd-relative O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC opens, opens the leaf with
// O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, and verifies S_ISREG via fstat.
// Caller owns the returned fd and must close it.
pub fn open_confined_safetensors(base_dir string, rel_name string) !(int, string) {
	dir := base_dir.trim_space()
	if dir.len == 0 {
		return error('open_confined_safetensors: base_dir is empty')
	}
	name := rel_name.trim_space()
	if name.len == 0 || name.contains('\x00') || name.contains('\\') || name.starts_with('/') {
		return error('open_confined_safetensors: must be a clean relative .safetensors path')
	}
	if !name.to_lower().ends_with('.safetensors') {
		return error('open_confined_safetensors: path must end with .safetensors')
	}
	segs := name.split('/')
	for seg in segs {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('open_confined_safetensors: invalid traversal segment in path')
		}
	}
	mut cur_dfd := C.open(&char(dir.str), media_dir_safe_flags, u32(0))
	if cur_dfd < 0 {
		return error('open_confined_safetensors: open base_dir failed (errno=${C.errno})')
	}
	for i := 0; i < segs.len - 1; i++ {
		next_dfd := C.openat(cur_dfd, &char(segs[i].str), media_dir_safe_flags, u32(0))
		if C.close(cur_dfd) != 0 {
			eprintln('[media] WARN: close failed during dirfd walk (errno=${C.errno})')
		}
		if next_dfd < 0 {
			return error('open_confined_safetensors: rejected directory segment "${segs[i]}" (errno=${C.errno})')
		}
		cur_dfd = next_dfd
	}
	leaf := segs[segs.len - 1]
	fd := C.openat(cur_dfd, &char(leaf.str), media_file_safe_flags, u32(0))
	if C.close(cur_dfd) != 0 {
		eprintln('[media] WARN: close failed on leaf parent dirfd (errno=${C.errno})')
	}
	if fd < 0 {
		return error('open_confined_safetensors: openat rejected "${leaf}" (errno=${C.errno})')
	}
	mut st := C.stat{}
	if C.fstat(fd, &st) != 0 {
		err_no := C.errno
		if C.close(fd) != 0 {
			eprintln('[media] WARN: close failed after fstat error (errno=${C.errno})')
		}
		return error('open_confined_safetensors: fstat failed (errno=${err_no})')
	}
	if (u32(st.st_mode) & media_s_ifmt) != media_s_ifreg {
		if C.close(fd) != 0 {
			eprintln('[media] WARN: close failed on non-regular target (errno=${C.errno})')
		}
		return error('open_confined_safetensors: target is not a regular file')
	}
	return fd, os.join_path(os.real_path(dir), name)
}

pub const default_lora_cache_mb = 4096
pub const default_controlnet_cache_mb = 8192
pub const default_lora_cache_bytes = u64(default_lora_cache_mb) * 1024 * 1024
pub const default_controlnet_cache_bytes = u64(default_controlnet_cache_mb) * 1024 * 1024

pub enum MediaKind {
	image
	audio
}

pub enum ComponentRole {
	text_encoder
	backbone
	vae
	controlnet
	lora
	embedding
}

pub enum ResidencyMode {
	resident
	staged
}

pub struct ComponentSpec {
pub:
	id          string
	role        ComponentRole
	fingerprint string
	size_bytes  u64
	path        string
	shared      bool
}

pub struct ComponentLease {
pub:
	id    string
	role  ComponentRole
	epoch u64
}

pub struct AssetEntry {
pub:
	name       string
	path       string
	role       ComponentRole
	size_bytes u64
	mtime_sec  i64
}

pub struct ResidencyStats {
pub:
	budget_bytes              u64
	lora_cache_bytes          u64
	controlnet_cache_bytes    u64
	resident_bytes            u64
	lora_resident_bytes       u64
	controlnet_resident_bytes u64
	active_components         int
	leased_components         int
	epoch                     u64
	load_count                u64
	reuse_count               u64
	evict_count               u64
	discovered_assets         int
}

struct ComponentEntry {
mut:
	id            string
	role          ComponentRole
	fingerprint   string
	size_bytes    u64
	path          string
	shared        bool
	ref_count     int
	last_used_seq u64
	loaded_epoch  u64
}

pub struct VramResidencyManager {
mut:
	budget_bytes           u64
	lora_cache_bytes       u64
	controlnet_cache_bytes u64
	resident_bytes         u64
	epoch                  u64
	use_seq                u64
	load_count             u64
	reuse_count            u64
	evict_count            u64
	entries                map[string]ComponentEntry
	models_dir             string
	lora_dir               string
	embeddings_dir         string
	controlnet_dir         string
	assets                 map[string]AssetEntry
}

pub fn (r ComponentRole) str() string {
	return match r {
		.text_encoder { 'text_encoder' }
		.backbone { 'backbone' }
		.vae { 'vae' }
		.controlnet { 'controlnet' }
		.lora { 'lora' }
		.embedding { 'embedding' }
	}
}

pub fn (k MediaKind) str() string {
	return match k {
		.image { 'image' }
		.audio { 'audio' }
	}
}

fn entry_key(role ComponentRole, id string) string {
	return '${role.str()}:${id}'
}

fn role_budget_for(m &VramResidencyManager, role ComponentRole) u64 {
	return match role {
		.lora { m.lora_cache_bytes }
		.controlnet { m.controlnet_cache_bytes }
		else { 0 }
	}
}

fn role_resident_bytes(m &VramResidencyManager, role ComponentRole) u64 {
	mut total := u64(0)
	for _, e in m.entries {
		if e.role == role {
			total += e.size_bytes
		}
	}
	return total
}

pub fn new_residency_manager(budget_bytes u64, lora_cache_bytes u64, controlnet_cache_bytes u64) VramResidencyManager {
	return VramResidencyManager{
		budget_bytes:           budget_bytes
		lora_cache_bytes:       lora_cache_bytes
		controlnet_cache_bytes: controlnet_cache_bytes
		entries:                map[string]ComponentEntry{}
		assets:                 map[string]AssetEntry{}
	}
}

pub fn (mut m VramResidencyManager) select_mode(required_bytes u64) ResidencyMode {
	if m.budget_bytes == 0 || required_bytes <= m.budget_bytes {
		return .resident
	}
	return .staged
}

fn (m &VramResidencyManager) find_by_fingerprint(spec ComponentSpec) ?string {
	if spec.fingerprint.len == 0 {
		return none
	}
	for k, e in m.entries {
		if e.role == spec.role && e.fingerprint == spec.fingerprint {
			if e.size_bytes == spec.size_bytes && e.shared == spec.shared {
				return k
			}
		}
	}
	return none
}

// plan_lru_evictions returns victim entry keys to free enough space for `need_bytes`
// without evicting any leased entry (`ref_count > 0`) or any key in `protected`.
fn (m &VramResidencyManager) plan_lru_evictions(role ComponentRole, need_bytes u64, protected map[string]bool) ![]string {
	role_cap := role_budget_for(m, role)
	if role_cap > 0 && need_bytes > role_cap {
		return error('component (${role.str()}) size ${need_bytes} exceeds role cache budget ${role_cap}')
	}
	if m.budget_bytes > 0 && need_bytes > m.budget_bytes {
		return error('component (${role.str()}) size ${need_bytes} exceeds total residency budget ${m.budget_bytes}')
	}

	mut victims := []string{}
	mut evicted := map[string]bool{}
	mut cur_total := m.resident_bytes
	mut cur_role := role_resident_bytes(m, role)

	// First satisfy the role-specific cache budget (LoRA / ControlNet).
	for role_cap > 0 && (cur_role > role_cap || need_bytes > role_cap - cur_role) {
		victim := m.pick_lru_victim(true, role, protected, evicted) or {
			return error('insufficient evictable ${role.str()} cache bytes: need ${need_bytes}, resident ${cur_role}, budget ${role_cap}')
		}
		sz := m.entries[victim].size_bytes
		evicted[victim] = true
		victims << victim
		cur_role -= sz
		cur_total -= sz
	}

	// Next satisfy the global VRAM residency budget across all unleased roles.
	for m.budget_bytes > 0 && (cur_total > m.budget_bytes || need_bytes > m.budget_bytes - cur_total) {
		victim := m.pick_lru_victim(false, role, protected, evicted) or {
			return error('insufficient evictable VRAM bytes: need ${need_bytes}, resident ${cur_total}, budget ${m.budget_bytes}')
		}
		sz := m.entries[victim].size_bytes
		evicted[victim] = true
		victims << victim
		cur_total -= sz
		if m.entries[victim].role == role {
			cur_role -= sz
		}
	}

	return victims
}

fn (m &VramResidencyManager) pick_lru_victim(filter_role bool, role ComponentRole, protected map[string]bool, already_evicted map[string]bool) ?string {
	mut best_key := ''
	mut best_seq := u64(0)
	mut found := false
	for k, e in m.entries {
		if e.ref_count > 0 || protected[k] || already_evicted[k] {
			continue
		}
		if filter_role && e.role != role {
			continue
		}
		if !found || e.last_used_seq < best_seq || (e.last_used_seq == best_seq && k < best_key) {
			best_key = k
			best_seq = e.last_used_seq
			found = true
		}
	}
	if !found {
		return none
	}
	return best_key
}

fn (mut m VramResidencyManager) evict_key(key string, on_evict fn (string, ComponentRole, u64)) {
	e := m.entries[key] or { return }
	if e.ref_count > 0 {
		return
	}
	if m.resident_bytes >= e.size_bytes {
		m.resident_bytes -= e.size_bytes
	} else {
		m.resident_bytes = 0
	}
	id := e.id
	role := e.role
	sz := e.size_bytes
	m.entries.delete(key)
	m.evict_count++
	on_evict(id, role, sz)
}

// evict_all_idle evicts every resident entry with ref_count == 0 (including
// shared components), updating resident_bytes and evict_count and invoking
// on_evict for each evicted entry. Leased entries (ref_count > 0) are retained.
pub fn (mut m VramResidencyManager) evict_all_idle(on_evict fn (string, ComponentRole, u64)) int {
	mut idle_keys := []string{}
	for k, e in m.entries {
		if e.ref_count == 0 {
			idle_keys << k
		}
	}
	idle_keys.sort()
	for k in idle_keys {
		m.evict_key(k, on_evict)
	}
	return idle_keys.len
}

pub fn (mut m VramResidencyManager) acquire(spec ComponentSpec, on_load fn (ComponentSpec) !, on_evict fn (string, ComponentRole, u64)) !ComponentLease {
	if spec.id.len == 0 {
		return error('component spec id must not be empty')
	}
	// Shared-component reuse: match resident entry by (role, fingerprint, size, shared).
	if existing_key := m.find_by_fingerprint(spec) {
		mut e := m.entries[existing_key] or {
			return error('internal residency table mismatch for ${existing_key}')
		}
		m.use_seq++
		e.ref_count++
		e.last_used_seq = m.use_seq
		m.entries[existing_key] = e
		m.reuse_count++
		return ComponentLease{
			id:    e.id
			role:  e.role
			epoch: e.loaded_epoch
		}
	}

	key := entry_key(spec.role, spec.id)
	if old := m.entries[key] {
		if old.ref_count > 0 {
			return error('component ${spec.id} (${spec.role.str()}) is currently leased with different fingerprint')
		}
	}

	role_cap := role_budget_for(m, spec.role)
	if role_cap > 0 && spec.size_bytes > role_cap {
		return error('component (${spec.role.str()}) size ${spec.size_bytes} exceeds role cache budget ${role_cap}')
	}
	if m.budget_bytes > 0 && spec.size_bytes > m.budget_bytes {
		return error('component (${spec.role.str()}) size ${spec.size_bytes} exceeds total residency budget ${m.budget_bytes}')
	}

	// Only evict idle entries prior to on_load when headroom is insufficient;
	// if on_load fails, avoid having discarded unrelated cached entries unnecessarily.
	cur_role := role_resident_bytes(m, spec.role)
	need_evict := (m.budget_bytes > 0
		&& (m.resident_bytes > m.budget_bytes || spec.size_bytes > m.budget_bytes - m.resident_bytes))
		|| (role_cap > 0 && (cur_role > role_cap || spec.size_bytes > role_cap - cur_role))
	if need_evict {
		protected := map[string]bool{}
		victims := m.plan_lru_evictions(spec.role, spec.size_bytes, protected)!
		for vk in victims {
			m.evict_key(vk, on_evict)
		}
	}

	on_load(spec)!
	if old := m.entries[key] {
		if old.ref_count == 0 {
			m.evict_key(key, on_evict)
		}
	}
	m.epoch++
	m.use_seq++
	m.load_count++
	m.entries[key] = ComponentEntry{
		id:            spec.id
		role:          spec.role
		fingerprint:   spec.fingerprint
		size_bytes:    spec.size_bytes
		path:          spec.path
		shared:        spec.shared
		ref_count:     1
		last_used_seq: m.use_seq
		loaded_epoch:  m.epoch
	}
	m.resident_bytes += spec.size_bytes
	return ComponentLease{
		id:    spec.id
		role:  spec.role
		epoch: m.epoch
	}
}

pub fn (mut m VramResidencyManager) release(lease ComponentLease) ! {
	key := entry_key(lease.role, lease.id)
	mut e := m.entries[key] or {
		return error('cannot release unknown component lease ${lease.id} (${lease.role.str()})')
	}
	if e.ref_count <= 0 {
		return error('double release detected for component ${lease.id} (${lease.role.str()})')
	}
	if e.loaded_epoch != lease.epoch {
		return error('stale epoch lease for component ${lease.id} (${lease.role.str()}): lease=${lease.epoch} resident=${e.loaded_epoch}')
	}
	m.use_seq++
	e.ref_count--
	e.last_used_seq = m.use_seq
	m.entries[key] = e
}

pub fn (mut m VramResidencyManager) swap_model(next_specs []ComponentSpec, on_load fn (ComponentSpec) !, on_evict fn (string, ComponentRole, u64)) ![]ComponentLease {
	// Upfront checked total-size validation before mutating residency state.
	mut total_next := u64(0)
	for spec in next_specs {
		if spec.size_bytes > max_u64 - total_next {
			return error('swap_model next_specs total size overflow')
		}
		total_next += spec.size_bytes
	}
	if m.budget_bytes > 0 && total_next > m.budget_bytes {
		return error('swap_model total size ${total_next} exceeds residency budget ${m.budget_bytes}')
	}

	mut leases := []ComponentLease{len: next_specs.len}
	mut matched := []bool{len: next_specs.len}
	mut keep_keys := map[string]bool{}

	// Phase 1: Retain matching (role, fingerprint, size, shared) entries hot before any eviction runs.
	for i, spec in next_specs {
		if existing_key := m.find_by_fingerprint(spec) {
			mut e := m.entries[existing_key] or { continue }
			m.use_seq++
			e.ref_count++
			e.last_used_seq = m.use_seq
			m.entries[existing_key] = e
			m.reuse_count++
			leases[i] = ComponentLease{
				id:    e.id
				role:  e.role
				epoch: e.loaded_epoch
			}
			matched[i] = true
			keep_keys[existing_key] = true
		}
	}

	// Phase 2: Load every component not already retained before dropping old unshared state
	// when budget headroom allows; if eviction is required, acquire() evicts LRU idle entries.
	for i, spec in next_specs {
		if matched[i] {
			continue
		}
		lease := m.acquire(spec, on_load, on_evict) or {
			mut rb_errs := []string{}
			for j := 0; j < next_specs.len; j++ {
				if leases[j].id.len > 0 {
					m.release(leases[j]) or { rb_errs << '${leases[j].id}: ${err}' }
				}
			}
			if rb_errs.len > 0 {
				return error('${err}; rollback release errors: ${rb_errs.join(", ")}')
			}
			return err
		}
		leases[i] = lease
		keep_keys[entry_key(lease.role, lease.id)] = true
	}

	// Phase 3: Evict stale, unshared idle components after replacements loaded cleanly.
	mut stale_unshared := []string{}
	for k, e in m.entries {
		if !keep_keys[k] && !e.shared && e.ref_count == 0 {
			stale_unshared << k
		}
	}
	stale_unshared.sort()
	for sk in stale_unshared {
		m.evict_key(sk, on_evict)
	}
	return leases
}

pub fn (mut m VramResidencyManager) configure_dirs(models_dir string, lora_dir string, embeddings_dir string, controlnet_dir string) {
	m.models_dir = models_dir.trim_space()
	m.lora_dir = lora_dir.trim_space()
	m.embeddings_dir = embeddings_dir.trim_space()
	m.controlnet_dir = controlnet_dir.trim_space()
}

fn is_excluded_backbone_subdir(name string, full_path string, excluded_dirs map[string]bool) bool {
	lower := name.to_lower()
	if lower in ['loras', 'lora', 'embeddings', 'embedding', 'controlnets', 'controlnet',
		'text_encoders', 'text_encoder', 'tokenizer', 'tokenizers', 'vae', 'preprocessors',
		'preprocessor'] {
		return true
	}
	if excluded_dirs.len > 0 {
		canon := os.real_path(full_path).trim_space().trim_right('/')
		if canon.len > 0 && excluded_dirs[canon] {
			return true
		}
	}
	return false
}

fn path_inside_root(root_canon string, candidate string) bool {
	if root_canon.len == 0 || candidate.contains('\x00') {
		return false
	}
	if !os.exists(candidate) {
		return false
	}
	cand_canon := os.real_path(candidate).trim_space().trim_right('/')
	if cand_canon.len == 0 {
		return false
	}
	if canonical_path_within(root_canon, cand_canon) {
		return true
	}
	// Allow operator-managed symlinks ONLY when targeting an explicit --allowed-model-roots entry.
	for allowed_root in allowed_model_roots() {
		if canonical_path_within(allowed_root, cand_canon) {
			return true
		}
	}
	return false
}

const flux1_dir_prefixes = ['model.diffusion_model.', 'diffusion_model.', 'transformer/', 'unet/']

// strip_flux1_model_prefix iteratively strips canonical Flux.1 / single-file
// directory and tensor prefixes (`model.diffusion_model.`, `diffusion_model.`,
// `transformer/`, `unet/`) without altering non-matching names or paths.
fn strip_flux1_model_prefix(raw string) string {
	mut s := raw.trim_space()
	mut changed := true
	for changed {
		changed = false
		for p in flux1_dir_prefixes {
			if s.starts_with(p) {
				s = s[p.len..]
				changed = true
			}
		}
	}
	return s
}

fn is_nested_weight_subdir(name string) bool {
	lower := name.to_lower()
	return strip_flux1_model_prefix('${lower}/').len == 0
		|| lower in ['5bit', '4bit', '3bit']
}

fn is_weight_or_manifest_file(name string, depth int) bool {
	if name.ends_with('.safetensors') || name == 'model_index.json' || name == 'config.json' {
		return true
	}
	if depth >= 1 && (name == 'quantization.json' || name == 'transformer_config.json') {
		return true
	}
	return false
}

fn add_clamped_file_stat(path string, size_bytes u64, mtime_sec i64) (u64, i64) {
	mut next_sz := size_bytes
	mut next_mt := mtime_sec
	sz := os.file_size(path)
	if sz > 0 {
		if sz > max_u64 - next_sz {
			next_sz = max_u64
		} else {
			next_sz += sz
		}
	}
	sm := os.file_last_mod_unix(path)
	if sm > next_mt {
		next_mt = sm
	}
	return next_sz, next_mt
}

fn scan_backbone_dir_contents(dir_path string, cur_canon string, allowed_canons []string, depth int, max_depth int, size_bytes u64, mtime_sec i64) (bool, u64, i64) {
	items := os.ls(dir_path) or { return false, size_bytes, mtime_sec }
	mut has_weights := false
	mut total_sz := size_bytes
	mut latest_mt := mtime_sec
	for item in items {
		if item.starts_with('.') {
			continue
		}
		item_path := os.join_path(dir_path, item)
		mut inside := path_inside_root(cur_canon, item_path)
		if !inside {
			for ac in allowed_canons {
				if path_inside_root(ac, item_path) {
					inside = true
					break
				}
			}
		}
		if !inside {
			continue
		}
		if os.is_file(item_path) {
			if is_weight_or_manifest_file(item, depth) {
				has_weights = true
			}
			total_sz, latest_mt = add_clamped_file_stat(item_path, total_sz, latest_mt)
		} else if depth < max_depth && os.is_dir(item_path) && is_nested_weight_subdir(item) {
			sub_canon := os.real_path(item_path).trim_space().trim_right('/')
			mut next_allowed := allowed_canons.clone()
			if cur_canon.len > 0 && cur_canon !in next_allowed {
				next_allowed << cur_canon
			}
			sub_has, sub_sz, sub_mt := scan_backbone_dir_contents(item_path, sub_canon,
				next_allowed, depth + 1, max_depth, total_sz, latest_mt)
			if sub_has {
				has_weights = true
			}
			total_sz = sub_sz
			latest_mt = sub_mt
		}
	}
	return has_weights, total_sz, latest_mt
}

fn scan_asset_dir(dir string, role ComponentRole, excluded_dirs map[string]bool, mut seen map[string]AssetEntry) ! {
	if dir.len == 0 || !os.exists(dir) || !os.is_dir(dir) {
		return
	}
	root_canon := os.real_path(dir).trim_space().trim_right('/')
	if root_canon.len == 0 {
		return
	}
	if os.is_link(dir) {
		mut ok_link := false
		for allowed_root in allowed_model_roots() {
			if canonical_path_within(allowed_root, root_canon) {
				ok_link = true
				break
			}
		}
		if !ok_link {
			return
		}
	}
	names := os.ls(dir)!
	for name in names {
		if name.len == 0 || name.starts_with('.') {
			continue
		}
		full := os.join_path(dir, name)
		if !path_inside_root(root_canon, full) {
			continue
		}
		is_dir := os.is_dir(full)
		if role == .backbone && is_dir && is_excluded_backbone_subdir(name, full, excluded_dirs) {
			continue
		}
		if !is_dir && !name.ends_with('.safetensors') {
			continue
		}
		mut size_bytes := u64(0)
		mut mtime_sec := os.file_last_mod_unix(full)
		if is_dir {
			dir_canon := os.real_path(full).trim_space().trim_right('/')
			has_weights, next_sz, next_mt := scan_backbone_dir_contents(full, dir_canon,
				[root_canon], 0, 2, size_bytes, mtime_sec)
			size_bytes = next_sz
			mtime_sec = next_mt
			if !has_weights {
				continue
			}
		} else {
			sz := os.file_size(full)
			if sz > 0 {
				size_bytes = sz
			}
		}
		key := entry_key(role, name)
		seen[key] = AssetEntry{
			name:       name
			path:       full
			role:       role
			size_bytes: size_bytes
			mtime_sec:  mtime_sec
		}
	}
}

pub fn (mut m VramResidencyManager) refresh() !int {
	mut seen := map[string]AssetEntry{}
	mut excluded_dirs := map[string]bool{}
	for d in [m.lora_dir, m.embeddings_dir, m.controlnet_dir] {
		trimmed := d.trim_space()
		if trimmed.len > 0 && os.exists(trimmed) {
			canon := os.real_path(trimmed).trim_space().trim_right('/')
			if canon.len > 0 {
				excluded_dirs[canon] = true
			}
		}
	}
	scan_asset_dir(m.models_dir, .backbone, excluded_dirs, mut seen)!
	scan_asset_dir(m.lora_dir, .lora, excluded_dirs, mut seen)!
	scan_asset_dir(m.embeddings_dir, .embedding, excluded_dirs, mut seen)!
	scan_asset_dir(m.controlnet_dir, .controlnet, excluded_dirs, mut seen)!

	mut changed := 0
	for k, entry in seen {
		if prev := m.assets[k] {
			if prev.mtime_sec != entry.mtime_sec || prev.size_bytes != entry.size_bytes
				|| prev.path != entry.path {
				changed++
			}
		} else {
			changed++
		}
	}
	m.assets = seen.clone()
	return changed
}

pub fn (m &VramResidencyManager) list_assets(role ComponentRole) []AssetEntry {
	mut out := []AssetEntry{}
	for _, a in m.assets {
		if a.role == role {
			out << a
		}
	}
	out.sort(a.name < b.name)
	return out
}

pub fn (m &VramResidencyManager) stats() ResidencyStats {
	mut leased := 0
	mut lora_bytes := u64(0)
	mut cn_bytes := u64(0)
	for _, e in m.entries {
		if e.ref_count > 0 {
			leased++
		}
		if e.role == .lora {
			lora_bytes += e.size_bytes
		} else if e.role == .controlnet {
			cn_bytes += e.size_bytes
		}
	}
	return ResidencyStats{
		budget_bytes:              m.budget_bytes
		lora_cache_bytes:          m.lora_cache_bytes
		controlnet_cache_bytes:    m.controlnet_cache_bytes
		resident_bytes:            m.resident_bytes
		lora_resident_bytes:       lora_bytes
		controlnet_resident_bytes: cn_bytes
		active_components:         m.entries.len
		leased_components:         leased
		epoch:                     m.epoch
		load_count:                m.load_count
		reuse_count:               m.reuse_count
		evict_count:               m.evict_count
		discovered_assets:         m.assets.len
	}
}

pub struct MediaPipelineInfo {
pub:
	id                  string
	kind                MediaKind
	arch                string
	supports_rgba       bool
	supports_edit       bool
	supports_controlnet bool
}

pub struct MediaPipelineRegistry {
mut:
	pipelines map[string]MediaPipelineInfo
}

pub fn new_pipeline_registry() MediaPipelineRegistry {
	return MediaPipelineRegistry{
		pipelines: map[string]MediaPipelineInfo{}
	}
}

pub fn (mut r MediaPipelineRegistry) register(info MediaPipelineInfo) ! {
	if info.id.len == 0 {
		return error('media pipeline id must not be empty')
	}
	r.pipelines[info.id] = info
}

pub fn (mut r MediaPipelineRegistry) unregister(id string) bool {
	if id in r.pipelines {
		r.pipelines.delete(id)
		return true
	}
	return false
}

pub fn (r &MediaPipelineRegistry) get(id string) ?MediaPipelineInfo {
	return r.pipelines[id] or { return none }
}

pub fn (r &MediaPipelineRegistry) list() []MediaPipelineInfo {
	mut out := []MediaPipelineInfo{cap: r.pipelines.len}
	for _, info in r.pipelines {
		out << info
	}
	out.sort(a.id < b.id)
	return out
}

pub fn (r &MediaPipelineRegistry) list_by_kind(kind MediaKind) []MediaPipelineInfo {
	mut out := []MediaPipelineInfo{}
	for _, info in r.pipelines {
		if info.kind == kind {
			out << info
		}
	}
	out.sort(a.id < b.id)
	return out
}
