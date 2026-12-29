module es_cli

import crypto.hmac
import crypto.sha256

// D11-07: Production packaging, OS supervision & build gates:
// - Hardened systemd unit, Dockerfile, Nix Flake, AppArmor profile generators
// - Parent-loss lifeline watchdog + keep-awake inhibitor state
// - Signed self-updater with SHA-256 integrity + anti-downgrade semver check
// - Portability/build gates (warning-free nvcc, 0-zmm, GLIBC <= 2.34, stack lint)

pub struct SystemdUnitConfig {
pub:
	service_name string = 'engine-synthesis'
	exec_path    string = '/usr/local/bin/engine-synthesis'
	model_dir    string = '/var/lib/engine-synthesis/model'
	user         string = 'esv'
	port         int    = 8888
}

pub fn render_systemd_unit(cfg SystemdUnitConfig) string {
	return '[Unit]\nDescription=Engine-Synthesis-V Inference Server\nAfter=network-online.target\nWants=network-online.target\n\n[Service]\nType=simple\nUser=${cfg.user}\nExecStart=${cfg.exec_path} --model-dir ${cfg.model_dir} --port ${cfg.port}\nRestart=on-failure\nRestartSec=5\nLimitNOFILE=65536\nNoNewPrivileges=yes\nProtectSystem=strict\nPrivateTmp=yes\nReadOnlyPaths=${cfg.model_dir}\n\n[Install]\nWantedBy=multi-user.target\n'
}

pub fn render_dockerfile(base_image string, cuda_arch string) string {
	img := if base_image.len > 0 { base_image } else { 'nvidia/cuda:12.8.0-runtime-ubuntu24.04' }
	arch := if cuda_arch.len > 0 { cuda_arch } else { 'sm_120' }
	return 'FROM ${img}\nLABEL org.enginesynthesis.cuda_arch="${arch}"\nWORKDIR /opt/engine-synthesis\nCOPY bin/engine-synthesis /usr/local/bin/engine-synthesis\nCOPY bin/libes_kernels.so /usr/local/lib/libes_kernels.so\nENV LD_LIBRARY_PATH=/usr/local/lib\nEXPOSE 8888\nENTRYPOINT ["/usr/local/bin/engine-synthesis"]\n'
}

pub fn render_nix_flake(version string) string {
	ver := if version.len > 0 { version } else { '1.0.0' }
	return '{\n  description = "Engine-Synthesis-V (${ver})";\n  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-24.11";\n  outputs = { self, nixpkgs }: {\n    version = "${ver}";\n  };\n}\n'
}

pub fn render_apparmor_profile(bin_path string, model_root string) string {
	return '#include <tunables/global>\nprofile engine-synthesis ${bin_path} {\n  #include <abstractions/base>\n  network inet stream,\n  network inet6 stream,\n  ${model_root}/** r,\n  /tmp/es_* rw,\n  deny /etc/shadow r,\n}\n'
}

pub struct LifelineWatchdog {
pub mut:
	initial_ppid int
	tripped      bool
}

pub fn new_lifeline_watchdog(initial_ppid int) LifelineWatchdog {
	return LifelineWatchdog{
		initial_ppid: initial_ppid
		tripped:      false
	}
}

// Returns true if the parent process is still the original parent; returns false
// and trips the lifeline if reparented to PID 1 or a different parent.
pub fn (mut w LifelineWatchdog) check_parent_alive(current_ppid int) bool {
	if w.initial_ppid <= 1 {
		return true
	}
	if current_ppid <= 1 || current_ppid != w.initial_ppid {
		w.tripped = true
		return false
	}
	return true
}

pub struct KeepAwakeGuard {
pub mut:
	active      bool
	reason      string
	acquire_cnt u64
}

pub fn (mut k KeepAwakeGuard) acquire(reason string) {
	k.active = true
	k.reason = reason
	k.acquire_cnt++
}

pub fn (mut k KeepAwakeGuard) release() {
	k.active = false
	k.reason = ''
}

pub struct UpdateManifest {
pub:
	version         string
	current_version string
	sha256_hex      string
	signature_hex   string
}

fn parse_semver_component(s string) !u64 {
	if s.len == 0 {
		return error('empty semver component')
	}
	mut val := u64(0)
	max_val := ~u64(0)
	max_div10 := max_val / u64(10)
	max_mod10 := max_val % u64(10)
	for b in s.bytes() {
		if b < `0` || b > `9` {
			return error('non-numeric semver component: ${s}')
		}
		digit := u64(b - `0`)
		if val > max_div10 || (val == max_div10 && digit > max_mod10) {
			return error('semver component overflow: ${s}')
		}
		val = val * u64(10) + digit
	}
	return val
}

pub fn compare_semver(a string, b string) !int {
	pa := a.trim_space().split('.')
	pb := b.trim_space().split('.')
	if pa.len != 3 || pb.len != 3 {
		return error('invalid semver: ${a} vs ${b}')
	}
	mut va := [3]u64{}
	mut vb := [3]u64{}
	for i := 0; i < 3; i++ {
		va[i] = parse_semver_component(pa[i])!
		vb[i] = parse_semver_component(pb[i])!
	}
	for i := 0; i < 3; i++ {
		if va[i] != vb[i] {
			return if va[i] > vb[i] { 1 } else { -1 }
		}
	}
	return 0
}

fn constant_time_eq(a string, b string) bool {
	ha := sha256.sum256(a.bytes())
	hb := sha256.sum256(b.bytes())
	mut diff := u8(0)
	for i := 0; i < 32; i++ {
		diff |= ha[i] ^ hb[i]
	}
	return diff == 0
}

pub fn verify_signed_update(manifest UpdateManifest, payload []u8, signing_secret string) !bool {
	if signing_secret.len < 16 {
		return error('signing secret too short')
	}
	cmp := compare_semver(manifest.version, manifest.current_version)!
	if cmp <= 0 {
		return error('update version ${manifest.version} is not newer than ${manifest.current_version} (anti-downgrade)')
	}
	actual_hash := sha256.sum(payload).hex()
	if !constant_time_eq(actual_hash, manifest.sha256_hex) {
		return error('payload sha256 mismatch')
	}
	msg := '${manifest.version}|${manifest.sha256_hex}'
	expected_sig := hmac.new(signing_secret.bytes(), msg.bytes(), sha256.sum, sha256.block_size).hex()
	if !constant_time_eq(expected_sig, manifest.signature_hex) {
		return error('update signature verification failed')
	}
	return true
}

pub struct BuildGateReport {
pub:
	passed           bool
	nvcc_warnings    int
	zmm_instructions int
	max_glibc_minor  int
	max_stack_bytes  int
	violations       []string
}

pub fn evaluate_build_gates(nvcc_warnings int, zmm_instructions int, max_glibc_minor int, max_stack_bytes int) BuildGateReport {
	mut violations := []string{}
	if nvcc_warnings > 0 {
		violations << 'nvcc_warnings=${nvcc_warnings} > 0'
	}
	if zmm_instructions > 0 {
		violations << 'zmm_instructions=${zmm_instructions} > 0 (0-zmm gate)'
	}
	if max_glibc_minor > 34 {
		violations << 'glibc_minor=2.${max_glibc_minor} > 2.34'
	}
	if max_stack_bytes > 65536 {
		violations << 'max_stack_bytes=${max_stack_bytes} > 65536'
	}
	return BuildGateReport{
		passed:           violations.len == 0
		nvcc_warnings:    nvcc_warnings
		zmm_instructions: zmm_instructions
		max_glibc_minor:  max_glibc_minor
		max_stack_bytes:  max_stack_bytes
		violations:       violations
	}
}
