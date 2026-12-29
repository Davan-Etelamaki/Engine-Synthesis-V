#!/usr/bin/env bash
# fitq_exlr8_format_gate.sh — thin wrapper for scripts/gates/parity_runtime/fitq_exlr8_format_gate.v.
# Enforces:
#   Check 1: fitq_supported_container_versions() returns exactly [u32(1)].
#   Check 2: FITQ v2 is rejected by fitq_parse_container_version() and fitq_parse_prefix(),
#            and every call site propagates/returns error (fail-closed).
#   Check 3: unknown/deferred architecture resolution is fail-closed (no fams[0] /
#            ArchFamilyDescriptor{} fallback; resolve calls return error).
#   Check 4: EXLR8 slice validation and EXLR8+vision behavior have explicit
#            fail-closed return error(...) paths.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0
V_BIN="${V_BIN:-}"
BIN_DIR=""
SCAN_BIN=""
TMP_DIR=""

usage() {
    cat <<'EOF'
Usage: fitq_exlr8_format_gate.sh [--root <repo>] [--self-test]
  --root <repo>   Scan non-test src/**/*.v under <repo> (default: this repo).
  --self-test     Run clean positive fixture + sabotage negative-control proofs.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --root|--repo)
            [[ $# -ge 2 ]] || { echo "FATAL: $1 requires a directory path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

cleanup() {
    if [[ -n "${BIN_DIR}" && -d "${BIN_DIR}" ]]; then
        rm -rf "${BIN_DIR}"
    fi
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap cleanup EXIT

ensure_scan_bin() {
    if [[ -n "${SCAN_BIN}" && -x "${SCAN_BIN}" ]]; then
        return 0
    fi
    local cache_dir="${DEFAULT_REPO_ROOT}/build/bin"
    local bin="${cache_dir}/es_fitq_exlr8_format_scan"
    local lock_file="${DEFAULT_REPO_ROOT}/build/.es_fitq_exlr8_format_scan.lock"
    local src="${SCRIPT_DIR}/fitq_exlr8_format_gate.v"
    if [[ ! -x "${bin}" || "${src}" -nt "${bin}" ]]; then
        if [[ -z "${V_BIN}" ]]; then
            if command -v v >/dev/null 2>&1; then
                V_BIN="$(command -v v)"
            elif [[ -x "${HOME}/.local/bin/v" ]]; then
                V_BIN="${HOME}/.local/bin/v"
            else
                echo "[fitq_exlr8_format_gate] ERROR: V compiler not found" >&2
                return 2
            fi
        fi
        mkdir -p "${cache_dir}"
        (
            flock -x 9
            if [[ ! -x "${bin}" || "${src}" -nt "${bin}" ]]; then
                local tmp_bin="${bin}.tmp.$$"
                if ! "${V_BIN}" -o "${tmp_bin}" "${src}" >&2; then
                    rm -f "${tmp_bin}"
                    echo "[fitq_exlr8_format_gate] ERROR: failed to compile fitq_exlr8_format_gate.v" >&2
                    exit 2
                fi
                mv -f "${tmp_bin}" "${bin}"
            fi
        ) 9>"${lock_file}" || return 2
    fi
    SCAN_BIN="${bin}"
    return 0
}

run_scan() {
    local root="$1"
    if [[ ! -d "${root}" ]]; then
        echo "[fitq_exlr8_format_gate] ERROR: root does not exist: ${root}" >&2
        return 2
    fi
    root="$(cd "${root}" && pwd)"
    ensure_scan_bin || return 2
    local rc=0
    "${SCAN_BIN}" --root "${root}" || rc=$?
    return "${rc}"
}

expect_sabotage_red() {
    local label="$1"
    local dir="$2"
    local expected_marker="$3"
    local out="" rc=0
    set +e
    out="$(run_scan "${dir}" 2>&1)"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: ${label} did not fire RED" >&2
        printf '%s\n' "${out}" >&2
        return 1
    fi
    if [[ "${out}" != *"${expected_marker}"* ]]; then
        echo "SELF-TEST FAIL: ${label} fired RED without expected marker '${expected_marker}'" >&2
        printf '%s\n' "${out}" >&2
        return 1
    fi
    echo "  [PASS] ${label}: RED (${expected_marker})"
}

write_clean_fixture() {
    local root="$1"
    mkdir -p "${root}/src/loader" "${root}/src/model"
    cat > "${root}/src/loader/fitq_format.v" <<'EOF'
module loader
pub enum FitqContainerVersion {
	v1
}
pub fn fitq_supported_container_versions() []u32 {
	return [u32(1)]
}
pub fn fitq_parse_container_version(version u32) !FitqContainerVersion {
	return match version {
		1 { FitqContainerVersion.v1 }
		else {
			return error('FITQ container version ${version} is not supported (supported: 1; fail closed)')
		}
	}
}
EOF
    cat > "${root}/src/loader/fitq_prefix.v" <<'EOF'
module loader
pub fn fitq_parse_prefix(head []u8) !int {
	version := u32(1)
	_ := fitq_parse_container_version(version) or {
		return error('unsupported FITQ container version ${version}')
	}
	return int(head.len)
}
EOF
    cat > "${root}/src/loader/exlr8_manifest.v" <<'EOF'
module loader
fn exlr8_manifest_slices_meta_validate(meta map[string]string) !map[string]bool {
	if 'slices' in meta {
		return error('EXLR8 slices metadata is not valid JSON')
	}
	return map[string]bool{}
}
fn exlr8_manifest_validate_slice_tensor(root string, full string) ! {
	if full == '' {
		return error('EXLR8 slices tensor name is invalid')
	}
}
EOF
    cat > "${root}/src/model/qwen4_exp.v" <<'EOF'
module model
fn resolve_active_arch(reg ArchRegistry, manifest ModelManifest) !ArchFamilyDescriptor {
	active_arch := reg.resolve_by_hf_arch(manifest.cfg.model_type) or {
		reg.resolve_by_gguf_arch(manifest.cfg.arch) or {
			return error('unknown or deferred architecture: ${manifest.cfg.model_type} / ${manifest.cfg.arch}')
		}
	}
	if loader.exlr8_manifest_is_exlr8(&manifest) && cfg.vision_enabled {
		return error('EXLR8 release with vision enabled is not supported; refusing fail-closed')
	}
	return active_arch
}
EOF
}

run_self_test() {
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/fitq_exlr8_format_selftest.XXXXXX")"
    local clean="${TMP_DIR}/clean"
    write_clean_fixture "${clean}"

    if ! run_scan "${clean}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: clean positive fixture did not pass" >&2
        run_scan "${clean}" || return 1
        return 1
    fi
    echo "=== fitq_exlr8_format_gate.sh --self-test ==="
    echo "  [PASS] Positive control (clean FITQ/EXLR8/architecture fixture): GREEN"

    # Sabotage 1: supported versions advertises v2.
    local sab1="${TMP_DIR}/sab1"
    cp -r "${clean}" "${sab1}"
    cat > "${sab1}/src/loader/fitq_format.v" <<'EOF'
module loader
pub enum FitqContainerVersion {
	v1
}
pub fn fitq_supported_container_versions() []u32 {
	return [u32(1), u32(2)]
}
pub fn fitq_parse_container_version(version u32) !FitqContainerVersion {
	return match version {
		1 { FitqContainerVersion.v1 }
		else {
			return error('unsupported')
		}
	}
}
EOF
    expect_sabotage_red "Sabotage 1 (supported versions includes v2)" "${sab1}" "CHECK 1"

    # Sabotage 2a: parse_container_version accepts v2.
    local sab2a="${TMP_DIR}/sab2a"
    cp -r "${clean}" "${sab2a}"
    cat > "${sab2a}/src/loader/fitq_format.v" <<'EOF'
module loader
pub enum FitqContainerVersion {
	v1
}
pub fn fitq_supported_container_versions() []u32 {
	return [u32(1)]
}
pub fn fitq_parse_container_version(version u32) !FitqContainerVersion {
	return match version {
		1 { FitqContainerVersion.v1 }
		2 { FitqContainerVersion.v1 }
		else {
			return error('unsupported')
		}
	}
}
EOF
    expect_sabotage_red "Sabotage 2a (parse_container_version accepts v2)" "${sab2a}" "CHECK 2"

    # Sabotage 2b: prefix swallows parse_container_version error.
    local sab2b="${TMP_DIR}/sab2b"
    cp -r "${clean}" "${sab2b}"
    cat > "${sab2b}/src/loader/fitq_prefix.v" <<'EOF'
module loader
pub fn fitq_parse_prefix(head []u8) !int {
	version := u32(1)
	_ := fitq_parse_container_version(version) or {
		return 1
	}
	return int(head.len)
}
EOF
    expect_sabotage_red "Sabotage 2b (prefix swallows parse_container_version error)" "${sab2b}" "CHECK 2"

    # Sabotage 3: unknown/deferred architecture falls back to fams[0].
    local sab3="${TMP_DIR}/sab3"
    cp -r "${clean}" "${sab3}"
    cat > "${sab3}/src/model/qwen4_exp.v" <<'EOF'
module model
fn resolve_active_arch(reg ArchRegistry, manifest ModelManifest) !ArchFamilyDescriptor {
	active_arch := reg.resolve_by_hf_arch(manifest.cfg.model_type) or {
		reg.resolve_by_gguf_arch(manifest.cfg.arch) or {
			fams := reg.list_families()
			fams[0]
		}
	}
	if loader.exlr8_manifest_is_exlr8(&manifest) && cfg.vision_enabled {
		return error('EXLR8 release with vision enabled is not supported; refusing fail-closed')
	}
	return active_arch
}
EOF
    expect_sabotage_red "Sabotage 3 (unknown architecture resolves to fams[0])" "${sab3}" "CHECK 3"

    # Sabotage 4a: EXLR8+vision guard removed.
    local sab4a="${TMP_DIR}/sab4a"
    cp -r "${clean}" "${sab4a}"
    cat > "${sab4a}/src/model/qwen4_exp.v" <<'EOF'
module model
fn resolve_active_arch(reg ArchRegistry, manifest ModelManifest) !ArchFamilyDescriptor {
	active_arch := reg.resolve_by_hf_arch(manifest.cfg.model_type) or {
		reg.resolve_by_gguf_arch(manifest.cfg.arch) or {
			return error('unknown or deferred architecture: ${manifest.cfg.model_type} / ${manifest.cfg.arch}')
		}
	}
	return active_arch
}
EOF
    expect_sabotage_red "Sabotage 4a (EXLR8+vision fail-closed guard removed)" "${sab4a}" "CHECK 4"

    # Sabotage 4b: EXLR8 slice validation drops explicit return errors.
    local sab4b="${TMP_DIR}/sab4b"
    cp -r "${clean}" "${sab4b}"
    cat > "${sab4b}/src/loader/exlr8_manifest.v" <<'EOF'
module loader
fn exlr8_manifest_slices_meta_validate(meta map[string]string) !map[string]bool {
	return map[string]bool{}
}
fn exlr8_manifest_validate_slice_tensor(root string, full string) ! {
	_ = root
	_ = full
}
EOF
    expect_sabotage_red "Sabotage 4b (EXLR8 slice validation drops explicit errors)" "${sab4b}" "CHECK 4"

    echo "FITQ_EXLR8_FORMAT_GATE_SELF_TEST: GREEN"
    echo "VERDICT: SELF-TEST GREEN"
    return 0
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit $?
fi

run_scan "${REPO_ROOT}"
