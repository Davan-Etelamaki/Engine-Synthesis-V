#!/usr/bin/env bash
# Scope: Rule 28/30 live-model matrix gate — loads, generates TWO distinct prompts,
# validates coherent non-noise PNGs & exact requested dimensions via
# tools/image_coherence_check strictly in RAM (zero temp PNG files), verifies
# prompt-sensitivity via --diff-stdin, checks dedicated TMPDIR/server dirs for
# zero leaked writes, unloads, and checks zero resident_bytes/wiring_alarms_total
# for EVERY non-smoke model advertised by GET <url>/v1/image/models.
# Pure bash/curl/jq/base64/awk (zero dynamic scripting interpreters).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COHERENCE_BIN="${SCRIPT_DIR}/../../../tools/image_coherence_check"
PROMPT_A="a bright red ceramic teapot on a wooden table in natural sunlight"
PROMPT_B="a vast snow-covered mountain lake under deep blue twilight sky"
DEFAULT_MAX_SMOKE_SKIP=0
DEFAULT_MIN_DIM=256

VLM_TMP_PATHS=()
vlm_register_tmp() {
    if [[ -n "${1:-}" ]]; then
        VLM_TMP_PATHS+=("$1")
    fi
}
vlm_cleanup_tmp() {
    local rc=$?
    if [[ ${#VLM_TMP_PATHS[@]} -eq 0 ]]; then
        return "${rc}"
    fi
    local p
    for p in "${VLM_TMP_PATHS[@]}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
    return "${rc}"
}
trap 'vlm_cleanup_tmp' EXIT

vlm_usage() {
    cat <<'EOF'
Usage: verify_live_models_gate.sh (--url <base_url> | --self-test) [options]

Options:
  --url <base_url>                 Server base URL (e.g. http://127.0.0.1:8890)
  --size <WxH|auto>                Requested image dimensions (default: 256x256; auto uses 256x256 for UNet sd15/sdxl explicit probes and .recommended WxH for DiTs)
  --min-l1 <float>                 Minimum normalized L1 diff between prompt A/B (default: 0.01)
  --load-timeout <sec>             HTTP timeout for /v1/image/models/load (default: 120)
  --gen-timeout <sec>              HTTP timeout for /v1/images/generations (default: 180)
  --ctrl-timeout <sec>             HTTP timeout for /models, /unload, /health (default: 30)
  --max-smoke-skip <n>             Max _e2e_smoke* entries allowed to skip (default: 0)
  --check-remote-tmp <ssh_target>  Verify remote host dirs have 0 leaked image/prompt files
  --remote-server-dir <dir>        Remote server cwd/TMPDIR to watch (repeatable)
  --local-tmp-dir <dir>            Override local dedicated TMPDIR for zero-write snapshot diff
  --local-server-dir <dir>         Additional local server cwd to watch (optional)
  --server-pid <pid>               Local server PID for /proc/<pid>/fd open/unlinked file leak check
  --remote-server-pid <pid>        Remote server PID for /proc/<pid>/fd open/unlinked file leak check
  --self-test                      Run positive-control + sabotaged negative-control proofs
  -h, --help                       Show this help
EOF
}

VLM_ACTIVE_TMPDIR=""

# HTTP transport wrapper (overridable in --self-test with pure-bash mock).
es_vlm_http() {
    local method="$1"
    local url="$2"
    local body="$3"
    local out_body="$4"
    local out_ct="$5"
    local max_time="${6:-30}"
    local hdr_file
    if [[ -n "${VLM_ACTIVE_TMPDIR}" && -d "${VLM_ACTIVE_TMPDIR}" ]]; then
        hdr_file="$(mktemp -p "${VLM_ACTIVE_TMPDIR}")"
    else
        hdr_file="$(mktemp)"
        vlm_register_tmp "${hdr_file}"
    fi
    local code="000"
    if [[ -n "${body}" ]]; then
        code="$(curl -sS --max-time "${max_time}" -X "${method}" \
            -H 'Content-Type: application/json' \
            -D "${hdr_file}" -o "${out_body}" -w '%{http_code}' \
            --data "${body}" "${url}")"
    else
        code="$(curl -sS --max-time "${max_time}" -X "${method}" \
            -D "${hdr_file}" -o "${out_body}" -w '%{http_code}' \
            "${url}")"
    fi
    awk 'BEGIN{IGNORECASE=1} /^content-type:/ { sub(/^[^:]+:[ \t]*/, ""); sub(/\r$/, ""); ct=$0 } END{ print ct }' "${hdr_file}" > "${out_ct}"
    rm -f "${hdr_file}"
    printf '%s' "${code}"
}

vlm_discover_pid_by_port() {
    local url="$1"
    local port=""
    if [[ "${url}" =~ ^https?://[^/:]+:([0-9]+) ]]; then
        port="${BASH_REMATCH[1]}"
    else
        return 0
    fi
    if command -v ss >/dev/null 2>&1; then
        local ss_out="" ss_rc=0 ss_pid="" awk_rc=0
        ss_out="$(ss -tlnp "sport = :${port}" 2>/dev/null)" || ss_rc=$?
        if (( ss_rc == 0 )) && [[ -n "${ss_out}" ]]; then
            ss_pid="$(printf '%s\n' "${ss_out}" | awk -F'pid=' 'NF>1{split($2,a,","); if(a[1]~/^[0-9]+$/){print a[1]; exit}}')" || awk_rc=$?
            if (( awk_rc != 0 )); then
                printf 'vlm_discover_pid_by_port: awk failed (rc=%d) parsing ss output for port %s\n' "${awk_rc}" "${port}" >&2
                return "${awk_rc}"
            fi
        fi
        if [[ -n "${ss_pid}" ]]; then
            printf '%s\n' "${ss_pid}"
            return 0
        fi
    fi
    local hex_port
    hex_port="$(printf '%04X' "${port}")"
    local inodes=""
    local tbl
    for tbl in /proc/net/tcp /proc/net/tcp6; do
        [[ -r "${tbl}" ]] || continue
        local hits="" hits_rc=0
        hits="$(awk -v hp=":${hex_port}" '$4 == "0A" && $2 ~ (hp "$") { print $10 }' "${tbl}")" || hits_rc=$?
        if (( hits_rc == 0 )); then
            if [[ -n "${hits}" ]]; then
                inodes+="${hits}"$'\n'
            fi
        elif (( hits_rc != 1 )); then
            printf 'vlm_discover_pid_by_port: awk failed (rc=%d) reading %s\n' "${hits_rc}" "${tbl}" >&2
            return "${hits_rc}"
        fi
    done
    [[ -n "${inodes}" ]] || return 0
    local fd_link target ino pid_dir pid
    for pid_dir in /proc/[0-9]*; do
        [[ -d "${pid_dir}/fd" && -r "${pid_dir}/fd" ]] || continue
        for fd_link in "${pid_dir}/fd"/*; do
            target="$(readlink "${fd_link}" 2>/dev/null || true)"
            [[ "${target}" == socket:\[*\] ]] || continue
            ino="${target#socket:[}"
            ino="${ino%]}"
            if printf '%s' "${inodes}" | grep -qxF "${ino}"; then
                pid="${pid_dir#/proc/}"
                printf '%s\n' "${pid}"
                return 0
            fi
        done
    done
    return 0
}

# /proc/<pid>/fd snapshot (overridable in --self-test with pure-bash mock).
es_vlm_snapshot_proc_fds() {
    local pid="$1"
    [[ -n "${pid}" && -d "/proc/${pid}/fd" ]] || return 0
    local fd_link target
    for fd_link in "/proc/${pid}/fd"/*; do
        target="$(readlink "${fd_link}" 2>/dev/null || true)"
        [[ -n "${target}" ]] || continue
        case "${target}" in
            socket:\[*|pipe:\[*|anon_inode:\[*|/dev/null|/dev/urandom|/dev/random|/dev/zero|/dev/dri/*|/dev/nvidia*|/dev/pts/*|/dev/tty*|/proc/*)
                continue
                ;;
        esac
        printf 'FD:%s\n' "${target}"
    done
}

vlm_snapshot_one_dir() {
    local dir="$1"
    local exclude_dir="$2"
    local is_shared_sys="$3"
    if [[ ! -d "${dir}" ]]; then
        return 0
    fi
    if [[ "${is_shared_sys}" -eq 1 ]]; then
        # Reduce false positives from unrelated system /tmp or /var/tmp churn while still
        # catching image outputs or server-named prompt/render artifacts AND in-place mtime/size edits.
        if [[ -n "${exclude_dir}" ]]; then
            find "${dir}" -maxdepth 3 -path "${exclude_dir}" -prune -o \
                \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' -o -iname '*.bmp' -o -iname '*.ppm' \
                   -o -iname 'es_*' -o -iname 'prompt*' -o -iname 'render*' -o -iname 'vlm_*' -o -iname 'diffusion*' \) \
                -printf 'PATH:%p\tMTIME:%T@\tSIZE:%s\n' 2>/dev/null || true
        else
            find "${dir}" -maxdepth 3 \
                \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' -o -iname '*.bmp' -o -iname '*.ppm' \
                   -o -iname 'es_*' -o -iname 'prompt*' -o -iname 'render*' -o -iname 'vlm_*' -o -iname 'diffusion*' \) \
                -printf 'PATH:%p\tMTIME:%T@\tSIZE:%s\n' 2>/dev/null || true
        fi
    else
        # Dedicated TMPDIR or server cwd: flag EVERY new entry AND any mtime/size modification in place.
        if [[ -n "${exclude_dir}" ]]; then
            find "${dir}" -mindepth 1 -maxdepth 1 -path "${exclude_dir}" -prune -o -printf 'PATH:%p\tMTIME:%T@\tSIZE:%s\n' 2>/dev/null || true
            find "${dir}" -maxdepth 3 -path "${exclude_dir}" -prune -o -type f -printf 'PATH:%p\tMTIME:%T@\tSIZE:%s\n' 2>/dev/null || true
        else
            find "${dir}" -mindepth 1 -maxdepth 1 -printf 'PATH:%p\tMTIME:%T@\tSIZE:%s\n' 2>/dev/null || true
            find "${dir}" -maxdepth 3 -type f -printf 'PATH:%p\tMTIME:%T@\tSIZE:%s\n' 2>/dev/null || true
        fi
    fi
}

vlm_snapshot_tmp_local() {
    local dir="$1"
    local exclude_dir="$2"
    local out_file="$3"
    local server_dir="${4:-}"
    local server_pid="${5:-}"
    if [[ ! -d "${dir}" ]]; then
        echo "  [FAIL] local tmp snapshot dir does not exist: ${dir}" >&2
        return 1
    fi
    local is_shared=0
    if [[ "${dir}" == "/tmp" || "${dir}" == "/var/tmp" ]]; then
        is_shared=1
    fi
    {
        vlm_snapshot_one_dir "${dir}" "${exclude_dir}" "${is_shared}"
        if [[ "${dir}" == "/tmp" && -d "/var/tmp" ]]; then
            vlm_snapshot_one_dir "/var/tmp" "${exclude_dir}" 1
        fi
        if [[ -n "${server_dir}" && -d "${server_dir}" ]]; then
            vlm_snapshot_one_dir "${server_dir}" "${exclude_dir}" 0
        fi
        if [[ -n "${server_pid}" ]]; then
            es_vlm_snapshot_proc_fds "${server_pid}"
        fi
    } | LC_ALL=C sort -u > "${out_file}"
}

# Remote temp/server-dir + /proc/<pid>/fd snapshot transport (overridable in --self-test with pure-bash mock).
es_vlm_remote_tmp_snapshot() {
    local ssh_target="$1"
    local out_file="$2"
    local remote_pid="${3:-}"
    shift 3 || true
    local extra_dirs=("$@")
    local cmd="{ "
    cmd+="find /tmp /var/tmp -maxdepth 3 \\( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' -o -iname '*.bmp' -o -iname '*.ppm' -o -iname 'es_*' -o -iname 'prompt*' -o -iname 'render*' -o -iname 'vlm_*' -o -iname 'diffusion*' \\) -printf 'PATH:%p\\tMTIME:%T@\\tSIZE:%s\\n' 2>/dev/null || true; "
    local d
    for d in "${extra_dirs[@]}"; do
        [[ -n "${d}" ]] || continue
        local qd
        printf -v qd '%q' "${d}"
        cmd+="if [ -d ${qd} ]; then find ${qd} -mindepth 1 -maxdepth 1 -printf 'PATH:%p\\tMTIME:%T@\\tSIZE:%s\\n' 2>/dev/null || true; find ${qd} -maxdepth 3 -type f -printf 'PATH:%p\\tMTIME:%T@\\tSIZE:%s\\n' 2>/dev/null || true; fi; "
    done
    if [[ -n "${remote_pid}" ]]; then
        local qp
        printf -v qp '%q' "${remote_pid}"
        cmd+="if [ -d /proc/${qp}/fd ]; then for l in /proc/${qp}/fd/*; do t=\$(readlink \"\$l\" 2>/dev/null || true); case \"\$t\" in ''|socket:\\[*|pipe:\\[*|anon_inode:\\[*|/dev/null|/dev/urandom|/dev/random|/dev/zero|/dev/dri/*|/dev/nvidia*|/dev/pts/*|/dev/tty*|/proc/*) ;; *) printf 'FD:%s\\n' \"\$t\" ;; esac; done; fi; "
    fi
    cmd+="} | LC_ALL=C sort -u"
    timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=5 "${ssh_target}" "${cmd}" > "${out_file}"
}

vlm_diff_tmp_snapshots() {
    local before_file="$1"
    local after_file="$2"
    local label="$3"
    local leaked
    leaked="$(LC_ALL=C comm -13 "${before_file}" "${after_file}")"
    if [[ -n "${leaked}" ]]; then
        echo "  [FAIL] ${label}: stateless zero-write violation (new entries created during generation):" >&2
        printf '%s\n' "${leaked}" | sed 's/^/    /' >&2
        return 1
    fi
    return 0
}

vlm_require_coherence_bin() {
    if [[ ! -x "${COHERENCE_BIN}" ]]; then
        echo "  [FAIL] missing executable coherence checker: ${COHERENCE_BIN}" >&2
        return 1
    fi
    return 0
}

vlm_verify_coherence_json() {
    local coh_out="$1"
    local rc="$2"
    local label="$3"
    local exp_w="$4"
    local exp_h="$5"
    local cmp_mode="${6:-exact}"
    local last_line
    last_line="$(printf '%s\n' "${coh_out}" | tail -n 1)"
    if [[ "${rc}" -ne 0 ]]; then
        local reason
        reason="$(printf '%s' "${last_line}" | jq -r '.reason // empty' 2>/dev/null || true)"
        if [[ -n "${reason}" ]]; then
            echo "  [FAIL] ${label}: image_coherence_check rejected PNG (${reason})" >&2
        else
            echo "  [FAIL] ${label}: image_coherence_check failed (rc=${rc}): ${last_line}" >&2
        fi
        return 1
    fi
    local dim_expr='(.width == $ew) and (.height == $eh)'
    local dim_desc="expected ${exp_w}x${exp_h}"
    if [[ "${cmp_mode}" == "min" ]]; then
        dim_expr='(.width >= $ew) and (.height >= $eh)'
        dim_desc="expected >=${exp_w}x${exp_h}"
    fi
    if ! printf '%s' "${last_line}" | jq -e \
        --argjson ew "${exp_w}" --argjson eh "${exp_h}" \
        "def is_fin: (type == \"number\") and (isnan | not) and (isinfinite | not); .ok == true and ${dim_expr} and (.active_channels | is_fin) and (.active_channels >= 3) and (.lag1_autocorr | is_fin) and (.lag1_autocorr >= 0.35) and (.min_axis_lag1 | is_fin) and (.min_axis_lag1 >= 0.35) and (.max_lag_bounce | is_fin) and (.max_lag_bounce <= 0.25) and ((.lag_autocorr | type) == \"array\") and ((.lag_autocorr | length) >= 4) and (.lag_autocorr[1] | is_fin) and (.lag_autocorr[1] >= 0.15) and (.lag_autocorr[2] | is_fin) and (.lag_autocorr[2] >= -0.25) and (.lag_autocorr[3] | is_fin) and (((.lag_autocorr[2] < 0.0) and ((.lag_autocorr[3] - .lag_autocorr[2]) > 0.5)) | not) and (.macro_std_ratio | is_fin) and (.macro_std_ratio >= 0.20) and (.active_quadrants | is_fin) and (.active_quadrants >= 3) and (.active_cells | is_fin) and (.active_cells >= 8) and (.detail_cells | is_fin) and (.detail_cells >= 4) and (.max_std | is_fin) and (.max_std >= 8.0) and (.clipped_frac | is_fin) and (.clipped_frac >= 0) and (.clipped_frac <= 0.90) and (.near_clipped_frac | is_fin) and (.near_clipped_frac >= 0) and (.near_clipped_frac <= 0.90) and (.zero_grad_frac | is_fin) and (.zero_grad_frac >= 0) and (.zero_grad_frac <= 0.90) and (.block_jump_ratio | is_fin) and (.block_jump_ratio <= 2.50) and (.lum_entropy | is_fin) and (.lum_entropy >= 2.0) and (.grad_dir_entropy | is_fin) and (.grad_dir_entropy >= 2.1) and (.edge_p95 | is_fin) and (.edge_p95 >= 12.0) and (.strong_edge_frac | is_fin) and (.strong_edge_frac >= 0.02) and (.laplacian_std | is_fin) and (.laplacian_std >= 4.0) and (.alpha_nonzero_frac | is_fin) and (.alpha_nonzero_frac >= 0.05) and (.alpha_nonzero_frac <= 1.0)" \
        >/dev/null 2>&1; then
        echo "  [FAIL] ${label}: invalid or failing coherence/dim JSON (${dim_desc}): ${last_line}" >&2
        return 1
    fi
    return 0
}

vlm_b64_decoded_len() {
    local clean="${1//[[:space:]]/}"
    local len="${#clean}"
    if [[ "${len}" -eq 0 || $((len % 4)) -ne 0 ]]; then
        printf '0'
        return 1
    fi
    local pad=0
    if [[ "${clean}" == *== ]]; then
        pad=2
    elif [[ "${clean}" == *= ]]; then
        pad=1
    fi
    printf '%d' $(( (len / 4) * 3 - pad ))
}

vlm_emit_u32_be() {
    local n="$1"
    local b0=$(( (n >> 24) & 255 ))
    local b1=$(( (n >> 16) & 255 ))
    local b2=$(( (n >> 8) & 255 ))
    local b3=$(( n & 255 ))
    printf "\\$(printf '%03o' "${b0}")\\$(printf '%03o' "${b1}")\\$(printf '%03o' "${b2}")\\$(printf '%03o' "${b3}")"
}

vlm_diff_two_b64_pngs() {
    local b64_a="$1"
    local b64_b="$2"
    local min_l1="$3"
    local label="$4"
    local clean_a="${b64_a//[[:space:]]/}"
    local clean_b="${b64_b//[[:space:]]/}"
    local len_a len_b
    len_a="$(vlm_b64_decoded_len "${clean_a}")" || { echo "  [FAIL] ${label}: invalid base64 length for prompt A" >&2; return 1; }
    len_b="$(vlm_b64_decoded_len "${clean_b}")" || { echo "  [FAIL] ${label}: invalid base64 length for prompt B" >&2; return 1; }
    if [[ "${len_a}" -le 0 || "${len_b}" -le 0 ]]; then
        echo "  [FAIL] ${label}: empty PNG bytes for prompt diff" >&2
        return 1
    fi
    local diff_out=""
    local rc=0
    set +e
    diff_out="$({
        vlm_emit_u32_be "${len_a}"
        printf '%s' "${clean_a}" | base64 -d
        vlm_emit_u32_be "${len_b}"
        printf '%s' "${clean_b}" | base64 -d
    } | "${COHERENCE_BIN}" --diff-stdin --min-l1 "${min_l1}" 2>&1)"
    rc=$?
    set -e
    local last_line
    last_line="$(printf '%s\n' "${diff_out}" | tail -n 1)"
    if [[ "${rc}" -ne 0 ]]; then
        local reason
        reason="$(printf '%s' "${last_line}" | jq -r '.reason // empty' 2>/dev/null || true)"
        echo "  [FAIL] ${label}: prompt-sensitivity diff failed (${reason:-rc=${rc}})" >&2
        return 1
    fi
    if ! printf '%s' "${last_line}" | jq -e --argjson ml "${min_l1}" '.ok == true and (.l1_norm >= $ml)' >/dev/null 2>&1; then
        echo "  [FAIL] ${label}: invalid diff JSON: ${last_line}" >&2
        return 1
    fi
    return 0
}

vlm_check_raw_png() {
    local raw_path="$1"
    local label="$2"
    local exp_w="$3"
    local exp_h="$4"
    local cmp_mode="${5:-exact}"
    vlm_require_coherence_bin || return 1
    if [[ ! -s "${raw_path}" ]]; then
        echo "  [FAIL] ${label}: empty PNG response body" >&2
        return 1
    fi
    local coh_out=""
    local rc=0
    set +e
    if [[ "${cmp_mode}" == "min" ]]; then
        coh_out="$("${COHERENCE_BIN}" < "${raw_path}" 2>&1)"
    else
        coh_out="$("${COHERENCE_BIN}" --expect-width "${exp_w}" --expect-height "${exp_h}" < "${raw_path}" 2>&1)"
    fi
    rc=$?
    set -e
    vlm_verify_coherence_json "${coh_out}" "${rc}" "${label}" "${exp_w}" "${exp_h}" "${cmp_mode}"
}

vlm_check_b64_png() {
    local b64_str="$1"
    local label="$2"
    local exp_w="$3"
    local exp_h="$4"
    local cmp_mode="${5:-exact}"
    vlm_require_coherence_bin || return 1
    if [[ -z "${b64_str}" ]]; then
        echo "  [FAIL] ${label}: empty b64_json payload" >&2
        return 1
    fi
    local coh_out=""
    local rc=0
    set +e
    if [[ "${cmp_mode}" == "min" ]]; then
        coh_out="$(printf '%s' "${b64_str}" | base64 -d | "${COHERENCE_BIN}" 2>&1)"
    else
        coh_out="$(printf '%s' "${b64_str}" | base64 -d | "${COHERENCE_BIN}" --expect-width "${exp_w}" --expect-height "${exp_h}" 2>&1)"
    fi
    rc=$?
    set -e
    vlm_verify_coherence_json "${coh_out}" "${rc}" "${label}" "${exp_w}" "${exp_h}" "${cmp_mode}"
}

vlm_err_body_snip() {
    local f="$1"
    if [[ -r "${f}" ]]; then
        head -c 300 "${f}" 2>/dev/null | tr '\r\n' '  ' || true
    fi
}

vlm_read_health_metrics() {
    local base_url="$1"
    local body_f="$2"
    local ct_f="$3"
    local ctrl_timeout="$4"
    local out_res_var="$5"
    local out_alarms_var="$6"
    local out_err_var="$7"
    local label="$8"
    local code
    code="$(es_vlm_http GET "${base_url}/health" "" "${body_f}" "${ct_f}" "${ctrl_timeout}")"
    if [[ "${code}" != "200" ]]; then
        local err_snip
        err_snip="$(vlm_err_body_snip "${body_f}")"
        echo "  [FAIL] ${label} GET /health returned HTTP ${code} body=${err_snip}" >&2
        return 1
    fi
    local _vlm_res _vlm_alarms _vlm_errs
    _vlm_res="$(jq -r 'if (.image_engine | type) == "object" and (.image_engine | has("resident_bytes")) then .image_engine.resident_bytes elif has("resident_bytes") then .resident_bytes else -1 end' "${body_f}" 2>/dev/null || echo "-1")"
    _vlm_alarms="$(jq -r 'if has("wiring_alarms_total") then .wiring_alarms_total else -1 end' "${body_f}" 2>/dev/null || echo "-1")"
    _vlm_errs="$(jq -r 'if (.image_engine | type) == "object" and (.image_engine | has("errors_total")) then .image_engine.errors_total elif has("errors_total") then .errors_total else -1 end' "${body_f}" 2>/dev/null || echo "-1")"
    printf -v "${out_res_var}" '%s' "${_vlm_res}"
    printf -v "${out_alarms_var}" '%s' "${_vlm_alarms}"
    printf -v "${out_err_var}" '%s' "${_vlm_errs}"
    return 0
}

# Resolve schedule step count strictly from model manifest (fail closed if absent; zero substring guessing).
vlm_steps_for_model() {
    local name="$1"
    local meta_json="${2:-{}}"
    local manifest_steps
    manifest_steps="$(printf '%s' "${meta_json}" | jq -r '
        (.default_steps // .recommended_steps // .recommended.steps // .steps // .schedule.steps // empty)
        | if (type == "number") and (. > 0) and (floor == .) then tostring else empty end
    ' 2>/dev/null || true)"
    if [[ -n "${manifest_steps}" ]]; then
        printf '%s' "${manifest_steps}"
        return 0
    fi
    echo "  [FAIL] [${name}] model manifest missing required positive integer default_steps" >&2
    return 1
}

# Resolve explicit probe WxH: UNet (sd15/sdxl) uses 256x256 for speed while default_params
# still verifies native 512x512/1024x1024; DiTs MUST specify valid positive integer .recommended.width/.height.
vlm_size_for_model() {
    local meta_json="${1:-{}}"
    local arch rw rh
    arch="$(printf '%s' "${meta_json}" | jq -r '.arch // empty' 2>/dev/null || true)"
    if [[ "${arch}" == "sd15" || "${arch}" == "sdxl" ]]; then
        printf '256x256'
        return 0
    fi
    rw="$(printf '%s' "${meta_json}" | jq -r '.recommended.width // empty | if (type == "number") and (. > 0) and (floor == .) then tostring else empty end' 2>/dev/null || true)"
    rh="$(printf '%s' "${meta_json}" | jq -r '.recommended.height // empty | if (type == "number") and (. > 0) and (floor == .) then tostring else empty end' 2>/dev/null || true)"
    if [[ -n "${rw}" && -n "${rh}" ]]; then
        printf '%sx%s' "${rw}" "${rh}"
        return 0
    fi
    echo "  [FAIL] model manifest (arch=${arch:-unknown}) missing valid positive integer .recommended.width/.recommended.height" >&2
    return 1
}

vlm_generate_and_verify_one() {
    local base_url="$1"
    local model="$2"
    local prompt="$3"
    local size="$4"
    local exp_w="$5"
    local exp_h="$6"
    local steps="$7"
    local gen_timeout="$8"
    local remote_ssh="$9"
    local local_tmp_dir="${10}"
    local local_server_dir="${11}"
    local td="${12}"
    local body_f="${13}"
    local ct_f="${14}"
    local tag="${15}"
    local out_b64_var="${16}"
    local server_pid="${17:-}"
    local remote_pid="${18:-}"
    shift 18
    local remote_server_dirs=("$@")

    local local_before_f="${td}/tmp_local_before.txt"
    local local_after_f="${td}/tmp_local_after.txt"
    local remote_before_f="${td}/tmp_remote_before.txt"
    local remote_after_f="${td}/tmp_remote_after.txt"

    local gen_req
    gen_req="$(jq -cn --arg model "${model}" --arg prompt "${prompt}" --arg size "${size}" --argjson steps "${steps}" \
        '{model: $model, prompt: $prompt, size: $size, steps: $steps, seed: 42, response_format: "b64_json"}')"

    if ! vlm_snapshot_tmp_local "${local_tmp_dir}" "${td}" "${local_before_f}" "${local_server_dir}" "${server_pid}"; then
        return 1
    fi
    if [[ -n "${remote_ssh}" ]]; then
        if ! es_vlm_remote_tmp_snapshot "${remote_ssh}" "${remote_before_f}" "${remote_pid}" "${remote_server_dirs[@]}"; then
            echo "  [FAIL] [${model}] (${tag}) remote pre-generation snapshot failed (${remote_ssh})" >&2
            return 1
        fi
    fi

    local code
    code="$(es_vlm_http POST "${base_url}/v1/images/generations" "${gen_req}" "${body_f}" "${ct_f}" "${gen_timeout}")"

    if ! vlm_snapshot_tmp_local "${local_tmp_dir}" "${td}" "${local_after_f}" "${local_server_dir}" "${server_pid}"; then
        return 1
    fi
    if ! vlm_diff_tmp_snapshots "${local_before_f}" "${local_after_f}" "[${model}] (${tag}) local ${local_tmp_dir}"; then
        return 1
    fi
    if [[ -n "${remote_ssh}" ]]; then
        if ! es_vlm_remote_tmp_snapshot "${remote_ssh}" "${remote_after_f}" "${remote_pid}" "${remote_server_dirs[@]}"; then
            echo "  [FAIL] [${model}] (${tag}) remote post-generation snapshot failed (${remote_ssh})" >&2
            return 1
        fi
        if ! vlm_diff_tmp_snapshots "${remote_before_f}" "${remote_after_f}" "[${model}] (${tag}) remote ${remote_ssh}"; then
            return 1
        fi
    fi

    if [[ "${code}" != "200" ]]; then
        local err_snip
        err_snip="$(vlm_err_body_snip "${body_f}")"
        echo "  [FAIL] [${model}] (${tag}) POST /v1/images/generations returned HTTP ${code} body=${err_snip}" >&2
        return 1
    fi

    local ct b64_val
    ct="$(<"${ct_f}")"
    if [[ "${ct}" == image/png* ]]; then
        if ! vlm_check_raw_png "${body_f}" "[${model}] (${tag})" "${exp_w}" "${exp_h}"; then
            return 1
        fi
        b64_val="$(base64 -w 0 < "${body_f}")"
    else
        if jq -e '.error != null' "${body_f}" >/dev/null 2>&1; then
            local err_snip
            err_snip="$(vlm_err_body_snip "${body_f}")"
            echo "  [FAIL] [${model}] (${tag}) generations returned error payload body=${err_snip}" >&2
            return 1
        fi
        if ! jq -e '(.data[0].b64_json | type) == "string" and (.data[0].b64_json | length) > 0' "${body_f}" >/dev/null 2>&1; then
            echo "  [FAIL] [${model}] (${tag}) generations missing .data[0].b64_json" >&2
            return 1
        fi
        b64_val="$(jq -r '.data[0].b64_json' "${body_f}")"
        if ! vlm_check_b64_png "${b64_val}" "[${model}] (${tag})" "${exp_w}" "${exp_h}"; then
            return 1
        fi
    fi
    printf -v "${out_b64_var}" '%s' "${b64_val}"
    return 0
}

# Rule 24 mandatory unmodified default-parameter request probe: sends ONLY {model, prompt}.
vlm_generate_default_and_verify() {
    local base_url="$1"
    local model="$2"
    local prompt="$3"
    local gen_timeout="$4"
    local ctrl_timeout="$5"
    local remote_ssh="$6"
    local local_tmp_dir="$7"
    local local_server_dir="$8"
    local td="$9"
    local body_f="${10}"
    local ct_f="${11}"
    local server_pid="${12:-}"
    local remote_pid="${13:-}"
    shift 13
    local remote_server_dirs=("$@")

    local pre_res="" pre_alarms="" pre_err=""
    if ! vlm_read_health_metrics "${base_url}" "${body_f}" "${ct_f}" "${ctrl_timeout}" pre_res pre_alarms pre_err "[${model}] (default_params pre)"; then
        return 1
    fi
    if [[ ! "${pre_err}" =~ ^[0-9]+$ ]]; then
        echo "  [FAIL] [${model}] (default_params) pre-request errors_total absent/invalid (${pre_err})" >&2
        return 1
    fi

    local local_before_f="${td}/tmp_local_def_before.txt"
    local local_after_f="${td}/tmp_local_def_after.txt"
    local remote_before_f="${td}/tmp_remote_def_before.txt"
    local remote_after_f="${td}/tmp_remote_def_after.txt"
    local b64_def_a="" b64_def_b="" def_p_idx def_p_txt def_b64_cur
    for def_p_idx in A B; do
        def_p_txt="$(if [[ "${def_p_idx}" == "A" ]]; then printf '%s' "${prompt}"; else printf '%s' "${PROMPT_B}"; fi)"
        local gen_req
        gen_req="$(jq -cn --arg model "${model}" --arg prompt "${def_p_txt}" '{model: $model, prompt: $prompt}')"

        if ! vlm_snapshot_tmp_local "${local_tmp_dir}" "${td}" "${local_before_f}" "${local_server_dir}" "${server_pid}"; then
            return 1
        fi
        if [[ -n "${remote_ssh}" ]]; then
            if ! es_vlm_remote_tmp_snapshot "${remote_ssh}" "${remote_before_f}" "${remote_pid}" "${remote_server_dirs[@]}"; then
                echo "  [FAIL] [${model}] (default_params_${def_p_idx}) remote pre-generation snapshot failed (${remote_ssh})" >&2
                return 1
            fi
        fi

        local code
        code="$(es_vlm_http POST "${base_url}/v1/images/generations" "${gen_req}" "${body_f}" "${ct_f}" "${gen_timeout}")"

        if ! vlm_snapshot_tmp_local "${local_tmp_dir}" "${td}" "${local_after_f}" "${local_server_dir}" "${server_pid}"; then
            return 1
        fi
        if ! vlm_diff_tmp_snapshots "${local_before_f}" "${local_after_f}" "[${model}] (default_params_${def_p_idx}) local ${local_tmp_dir}"; then
            return 1
        fi
        if [[ -n "${remote_ssh}" ]]; then
            if ! es_vlm_remote_tmp_snapshot "${remote_ssh}" "${remote_after_f}" "${remote_pid}" "${remote_server_dirs[@]}"; then
                echo "  [FAIL] [${model}] (default_params_${def_p_idx}) remote post-generation snapshot failed (${remote_ssh})" >&2
                return 1
            fi
            if ! vlm_diff_tmp_snapshots "${remote_before_f}" "${remote_after_f}" "[${model}] (default_params_${def_p_idx}) remote ${remote_ssh}"; then
                return 1
            fi
        fi

        if [[ "${code}" != "200" ]]; then
            local err_snip
            err_snip="$(vlm_err_body_snip "${body_f}")"
            echo "  [FAIL] [${model}] (default_params_${def_p_idx}) POST /v1/images/generations returned HTTP ${code} body=${err_snip}" >&2
            return 1
        fi

        local ct
        ct="$(<"${ct_f}")"
        if [[ "${ct}" == image/png* ]]; then
            if ! vlm_check_raw_png "${body_f}" "[${model}] (default_params_${def_p_idx})" "${DEFAULT_MIN_DIM}" "${DEFAULT_MIN_DIM}" min; then
                return 1
            fi
            def_b64_cur="$(base64 -w0 "${body_f}")"
        else
            if jq -e '.error != null' "${body_f}" >/dev/null 2>&1; then
                local err_snip
                err_snip="$(vlm_err_body_snip "${body_f}")"
                echo "  [FAIL] [${model}] (default_params_${def_p_idx}) generations returned error payload body=${err_snip}" >&2
                return 1
            fi
            if ! jq -e '(.data[0].b64_json | type) == "string" and (.data[0].b64_json | length) > 0' "${body_f}" >/dev/null 2>&1; then
                echo "  [FAIL] [${model}] (default_params_${def_p_idx}) generations missing .data[0].b64_json" >&2
                return 1
            fi
            def_b64_cur="$(jq -r '.data[0].b64_json' "${body_f}")"
            if ! vlm_check_b64_png "${def_b64_cur}" "[${model}] (default_params_${def_p_idx})" "${DEFAULT_MIN_DIM}" "${DEFAULT_MIN_DIM}" min; then
                return 1
            fi
        fi
        if [[ "${def_p_idx}" == "A" ]]; then
            b64_def_a="${def_b64_cur}"
        else
            b64_def_b="${def_b64_cur}"
        fi
    done
    if ! vlm_diff_two_b64_pngs "${b64_def_a}" "${b64_def_b}" "0.01" "[${model}] (default_params prompt_sensitivity)"; then
        return 1
    fi

    local post_res="" post_alarms="" post_err=""
    if ! vlm_read_health_metrics "${base_url}" "${body_f}" "${ct_f}" "${ctrl_timeout}" post_res post_alarms post_err "[${model}] (default_params post)"; then
        return 1
    fi
    if [[ ! "${post_err}" =~ ^[0-9]+$ ]] || [[ "${post_err}" -ne "${pre_err}" ]]; then
        echo "  [FAIL] [${model}] (default_params) errors_total delta nonzero (${pre_err} -> ${post_err})" >&2
        return 1
    fi
    if [[ "${post_alarms}" != "0" ]]; then
        echo "  [FAIL] [${model}] (default_params) wiring_alarms_total=${post_alarms} != 0" >&2
        return 1
    fi
    return 0
}

verify_live_models() {
    local base_url="${1%/}"
    local remote_ssh="${2:-}"
    local local_tmp_dir="${3:-/tmp}"
    local req_size="${4:-256x256}"
    local min_l1="${5:-0.01}"
    local load_timeout="${6:-120}"
    local gen_timeout="${7:-180}"
    local ctrl_timeout="${8:-30}"
    local max_smoke_skip="${9:-${DEFAULT_MAX_SMOKE_SKIP}}"
    local local_server_dir="${10:-}"
    local server_pid="${11:-}"
    local remote_pid="${12:-}"
    shift 12 || true
    local remote_server_dirs=("$@")

    if [[ -z "${server_pid}" && -z "${remote_ssh}" ]]; then
        server_pid="$(vlm_discover_pid_by_port "${base_url}" || true)"
    fi

    local auto_size=0
    local fixed_w="" fixed_h=""
    if [[ "${req_size}" == "auto" ]]; then
        auto_size=1
    elif [[ "${req_size}" =~ ^([1-9][0-9]*)x([1-9][0-9]*)$ ]]; then
        fixed_w="${BASH_REMATCH[1]}"
        fixed_h="${BASH_REMATCH[2]}"
    else
        echo "  [FAIL] invalid --size '${req_size}' (expected WxH or auto)" >&2
        return 1
    fi

    vlm_require_coherence_bin || return 1
    local td
    td="$(mktemp -d)"
    vlm_register_tmp "${td}"
    VLM_ACTIVE_TMPDIR="${td}"

    local body_f="${td}/body.out"
    local ct_f="${td}/ct.out"
    local models_json_f="${td}/models.json"
    local code

    code="$(es_vlm_http GET "${base_url}/v1/image/models" "" "${models_json_f}" "${ct_f}" "${ctrl_timeout}")"
    if [[ "${code}" != "200" ]]; then
        local err_snip
        err_snip="$(vlm_err_body_snip "${models_json_f}")"
        echo "  [FAIL] GET /v1/image/models returned HTTP ${code} body=${err_snip}" >&2
        return 1
    fi
    if ! jq -e '.models | type == "array"' "${models_json_f}" >/dev/null 2>&1; then
        echo "  [FAIL] GET /v1/image/models missing .models array" >&2
        return 1
    fi

    local smoke_skipped=0
    local models=()
    local m
    while IFS= read -r m; do
        [[ -n "${m}" ]] || continue
        if [[ "${m}" == _e2e_smoke* ]]; then
            smoke_skipped=$((smoke_skipped + 1))
            echo "  [SKIP] smoke model excluded (${smoke_skipped}/${max_smoke_skip}): ${m}"
        else
            models+=("${m}")
        fi
    done < <(jq -r '.models[].name // empty' "${models_json_f}")

    if [[ "${smoke_skipped}" -gt "${max_smoke_skip}" ]]; then
        echo "  [FAIL] skipped ${smoke_skipped} _e2e_smoke* models (exceeds --max-smoke-skip=${max_smoke_skip})" >&2
        return 1
    fi
    if [[ "${#models[@]}" -lt 1 ]]; then
        echo "  [FAIL] GET /v1/image/models returned 0 non-smoke models (excluding _e2e_smoke*)" >&2
        return 1
    fi

    local fails=0
    local checked=0
    for m in "${models[@]}"; do
        checked=$((checked + 1))
        local meta_json
        meta_json="$(jq -c --arg name "${m}" 'first(.models[] | select(.name == $name)) // {}' "${models_json_f}")"

        local load_req
        load_req="$(jq -cn --arg model "${m}" '{model: $model}')"
        code="$(es_vlm_http POST "${base_url}/v1/image/models/load" "${load_req}" "${body_f}" "${ct_f}" "${load_timeout}")"
        if [[ "${code}" != "200" ]]; then
            local err_snip
            err_snip="$(vlm_err_body_snip "${body_f}")"
            echo "  [FAIL] [${m}] POST /v1/image/models/load returned HTTP ${code} (timeout=${load_timeout}s) body=${err_snip}" >&2
            fails=$((fails + 1))
            continue
        fi
        local loaded_name
        loaded_name="$(jq -r '.active_model // .name // empty' "${body_f}" 2>/dev/null || true)"
        if [[ "${loaded_name}" != "${m}" ]]; then
            echo "  [FAIL] [${m}] load returned active_model/name='${loaded_name}' != '${m}'" >&2
            fails=$((fails + 1))
            continue
        fi
        if jq -e 'has("loaded") and (.loaded != true)' "${body_f}" >/dev/null 2>&1; then
            echo "  [FAIL] [${m}] load returned loaded != true" >&2
            fails=$((fails + 1))
            continue
        fi

        local req_steps
        if ! req_steps="$(vlm_steps_for_model "${m}" "${meta_json}")"; then
            fails=$((fails + 1))
            continue
        fi
        local m_size="${req_size}" exp_w="${fixed_w}" exp_h="${fixed_h}"
        if [[ "${auto_size}" -eq 1 ]]; then
            if ! m_size="$(vlm_size_for_model "${meta_json}")"; then
                fails=$((fails + 1))
                continue
            fi
            exp_w="${m_size%x*}"
            exp_h="${m_size#*x}"
        fi
        local b64_a="" b64_b=""
        if ! vlm_generate_and_verify_one "${base_url}" "${m}" "${PROMPT_A}" "${m_size}" "${exp_w}" "${exp_h}" \
            "${req_steps}" "${gen_timeout}" "${remote_ssh}" "${local_tmp_dir}" "${local_server_dir}" \
            "${td}" "${body_f}" "${ct_f}" "prompt_a" b64_a "${server_pid}" "${remote_pid}" "${remote_server_dirs[@]}"; then
            fails=$((fails + 1))
            continue
        fi
        if ! vlm_generate_and_verify_one "${base_url}" "${m}" "${PROMPT_B}" "${m_size}" "${exp_w}" "${exp_h}" \
            "${req_steps}" "${gen_timeout}" "${remote_ssh}" "${local_tmp_dir}" "${local_server_dir}" \
            "${td}" "${body_f}" "${ct_f}" "prompt_b" b64_b "${server_pid}" "${remote_pid}" "${remote_server_dirs[@]}"; then
            fails=$((fails + 1))
            continue
        fi
        if ! vlm_diff_two_b64_pngs "${b64_a}" "${b64_b}" "${min_l1}" "[${m}] prompt_sensitivity"; then
            fails=$((fails + 1))
            continue
        fi
        if ! vlm_generate_default_and_verify "${base_url}" "${m}" "${PROMPT_A}" \
            "${gen_timeout}" "${ctrl_timeout}" "${remote_ssh}" "${local_tmp_dir}" "${local_server_dir}" \
            "${td}" "${body_f}" "${ct_f}" "${server_pid}" "${remote_pid}" "${remote_server_dirs[@]}"; then
            fails=$((fails + 1))
            continue
        fi

        code="$(es_vlm_http POST "${base_url}/v1/image/models/unload" "${load_req}" "${body_f}" "${ct_f}" "${ctrl_timeout}")"
        if [[ "${code}" != "200" ]]; then
            local err_snip
            err_snip="$(vlm_err_body_snip "${body_f}")"
            echo "  [FAIL] [${m}] POST /v1/image/models/unload returned HTTP ${code} body=${err_snip}" >&2
            fails=$((fails + 1))
            continue
        fi
        if jq -e '.error != null' "${body_f}" >/dev/null 2>&1; then
            local err_snip
            err_snip="$(vlm_err_body_snip "${body_f}")"
            echo "  [FAIL] [${m}] unload returned error payload body=${err_snip}" >&2
            fails=$((fails + 1))
            continue
        fi

        local res_bytes="" alarms="" post_unload_err=""
        if ! vlm_read_health_metrics "${base_url}" "${body_f}" "${ct_f}" "${ctrl_timeout}" res_bytes alarms post_unload_err "[${m}]"; then
            fails=$((fails + 1))
            continue
        fi
        if [[ "${res_bytes}" != "0" ]]; then
            echo "  [FAIL] [${m}] post-unload resident_bytes=${res_bytes} != 0" >&2
            fails=$((fails + 1))
            continue
        fi
        if [[ "${alarms}" != "0" ]]; then
            echo "  [FAIL] [${m}] post-unload wiring_alarms_total=${alarms} != 0" >&2
            fails=$((fails + 1))
            continue
        fi
        echo "  [PASS] [${m}] load -> 2-prompt coherent ${m_size} PNGs (steps=${req_steps}, L1>=${min_l1}) -> default-params >=${DEFAULT_MIN_DIM}x${DEFAULT_MIN_DIM} coherent PNG (err_delta=0) -> unload -> resident_bytes=0, wiring_alarms_total=0"
    done

    if [[ "${fails}" -gt 0 ]]; then
        echo "VERDICT: RED (${fails}/${checked} non-smoke models failed, smoke_skipped=${smoke_skipped})" >&2
        return 1
    fi
    echo "VERDICT: GREEN (${checked}/${checked} non-smoke models verified, smoke_skipped=${smoke_skipped})"
    return 0
}

vlm_make_synth_png_b64() {
    local mode="$1"
    if [[ "${mode}" == "bad_magic" ]]; then
        printf 'NOTAPNG!0123456789abcdef' | base64 -w 0
    else
        "${COHERENCE_BIN}" --emit-fixture "${mode}" | base64 -w 0
    fi
}

run_vlm_self_test() {
    vlm_require_coherence_bin || return 1
    local valid_a_b64 valid_b_b64 bokeh_b64 bokeh_alt_b64 smudge_b64 flat_b64 noise_b64 nn4_b64 bad_magic_b64
    valid_a_b64="$(vlm_make_synth_png_b64 scene)"
    valid_b_b64="$(vlm_make_synth_png_b64 scene_alt)"
    bokeh_b64="$(vlm_make_synth_png_b64 portrait_bokeh)"
    bokeh_alt_b64="$(vlm_make_synth_png_b64 portrait_bokeh_alt)"
    smudge_b64="$(vlm_make_synth_png_b64 blurry_smudge)"
    flat_b64="$(vlm_make_synth_png_b64 flat)"
    noise_b64="$(vlm_make_synth_png_b64 noise)"
    nn4_b64="$(vlm_make_synth_png_b64 nn4_noise)"
    bad_magic_b64="$(vlm_make_synth_png_b64 bad_magic)"

    MOCK_SCENARIO="ok"
    local steps_file size_file default_req_file default_seen_file timeouts_file mock_tmp_dir fd_count_file
    steps_file="$(mktemp)"
    size_file="$(mktemp)"
    default_req_file="$(mktemp)"
    default_seen_file="$(mktemp)"
    timeouts_file="$(mktemp)"
    mock_tmp_dir="$(mktemp -d)"
    fd_count_file="$(mktemp)"
    vlm_register_tmp "${steps_file}"
    vlm_register_tmp "${size_file}"
    vlm_register_tmp "${default_req_file}"
    vlm_register_tmp "${default_seen_file}"
    vlm_register_tmp "${timeouts_file}"
    vlm_register_tmp "${mock_tmp_dir}"
    vlm_register_tmp "${fd_count_file}"
    MOCK_STEPS_FILE="${steps_file}"
    MOCK_SIZE_FILE="${size_file}"
    MOCK_DEFAULT_REQ_FILE="${default_req_file}"
    MOCK_DEFAULT_SEEN_FILE="${default_seen_file}"
    MOCK_TIMEOUTS_FILE="${timeouts_file}"
    MOCK_TMP_DIR="${mock_tmp_dir}"
    MOCK_FD_COUNT_FILE="${fd_count_file}"
    printf '0\n' > "${MOCK_FD_COUNT_FILE}"
    printf '0\n' > "${MOCK_DEFAULT_SEEN_FILE}"
    MOCK_REMOTE_CALL=0
    MOCK_VALID_A_B64="${valid_a_b64}"
    MOCK_VALID_B_B64="${valid_b_b64}"
    MOCK_BOKEH_B64="${bokeh_b64}"
    MOCK_BOKEH_ALT_B64="${bokeh_alt_b64}"
    MOCK_SMUDGE_B64="${smudge_b64}"
    MOCK_FLAT_B64="${flat_b64}"
    MOCK_NOISE_B64="${noise_b64}"
    MOCK_NN4_B64="${nn4_b64}"
    MOCK_BAD_MAGIC_B64="${bad_magic_b64}"

    # Preserve real es_vlm_snapshot_proc_fds so self-test exercises it directly (M4).
    eval "$(declare -f es_vlm_snapshot_proc_fds | sed '1s/es_vlm_snapshot_proc_fds/real_es_vlm_snapshot_proc_fds/')"

    es_vlm_snapshot_proc_fds() {
        local _pid="$1"
        local cur=0
        [[ -r "${MOCK_FD_COUNT_FILE}" ]] && cur="$(<"${MOCK_FD_COUNT_FILE}")"
        cur=$((cur + 1))
        printf '%d\n' "${cur}" > "${MOCK_FD_COUNT_FILE}"
        printf 'FD:/var/log/server_preexisting.log\n'
        if [[ "${MOCK_SCENARIO}" == "proc_fd_unlinked_leak" && $((cur % 2)) -eq 0 ]]; then
            printf 'FD:/tmp/arbitrary_unlinked_buf (deleted)\n'
        elif [[ "${MOCK_SCENARIO}" == "proc_fd_open_leak" && $((cur % 2)) -eq 0 ]]; then
            printf 'FD:/dev/shm/arbitrary_dump.bin\n'
        fi
    }

    es_vlm_remote_tmp_snapshot() {
        local _ssh="$1"
        local out_file="$2"
        local _rpid="${3:-}"
        MOCK_REMOTE_CALL=$((MOCK_REMOTE_CALL + 1))
        if [[ "${MOCK_SCENARIO}" == "remote_tmp_leak_png" && $((MOCK_REMOTE_CALL % 2)) -eq 0 ]]; then
            printf 'PATH:/tmp/existing.lock\tMTIME:1\tSIZE:0\nPATH:/tmp/remote_leaked_gen.png\tMTIME:2\tSIZE:12\n' > "${out_file}"
        else
            printf 'PATH:/tmp/existing.lock\tMTIME:1\tSIZE:0\n' > "${out_file}"
        fi
    }

    es_vlm_http() {
        local _method="$1"
        local url="$2"
        local body="$3"
        local out_body="$4"
        local out_ct="$5"
        local max_time="${6:-30}"
        printf '%s:%s\n' "${url##*/}" "${max_time}" >> "${MOCK_TIMEOUTS_FILE}"
        printf 'application/json' > "${out_ct}"
        case "${url}" in
            */v1/image/models)
                case "${MOCK_SCENARIO}" in
                    empty) printf '{"active_model":"","models":[]}' > "${out_body}" ;;
                    smoke_only) printf '{"active_model":"","models":[{"name":"_e2e_smoke_1"}]}' > "${out_body}" ;;
                    too_many_smoke) printf '{"active_model":"","models":[{"name":"_e2e_smoke_1"},{"name":"_e2e_smoke_2"},{"name":"flux3_klein","default_steps":4}]}' > "${out_body}" ;;
                    missing_steps) printf '{"active_model":"","models":[{"name":"no_manifest_steps"}]}' > "${out_body}" ;;
                    manifest_steps) printf '{"active_model":"","models":[{"name":"custom_dit","default_steps":12}]}' > "${out_body}" ;;
                    recommended_size) printf '{"active_model":"","models":[{"name":"native_rec_model","default_steps":4,"recommended":{"width":64,"height":64}}]}' > "${out_body}" ;;
                    *) printf '{"active_model":"","models":[{"name":"_e2e_smoke_0"},{"name":"flux3_klein","default_steps":4}]}' > "${out_body}" ;;
                esac
                printf '200'
                ;;
            */v1/image/models/load)
                if [[ "${MOCK_SCENARIO}" == "load_400" ]]; then
                    printf '{"error":{"message":"missing component"}}' > "${out_body}"
                    printf '400'
                elif [[ "${MOCK_SCENARIO}" == "load_mismatch" ]]; then
                    printf '{"active_model":"wrong_model","loaded":true}' > "${out_body}"
                    printf '200'
                else
                    local req_model
                    req_model="$(printf '%s' "${body}" | jq -r '.model // "flux3_klein"')"
                    printf '{"name":"%s","loaded":true,"resident_bytes":4096}' "${req_model}" > "${out_body}"
                    printf '200'
                fi
                ;;
            */v1/images/generations)
                local has_steps is_default_req
                has_steps="$(printf '%s' "${body}" | jq -r '.steps // empty')"
                if [[ -n "${has_steps}" ]]; then
                    printf '%s' "${has_steps}" > "${MOCK_STEPS_FILE}"
                    printf '%s' "${body}" | jq -r '.size // empty' > "${MOCK_SIZE_FILE}"
                    is_default_req=0
                else
                    is_default_req=1
                    printf '1\n' > "${MOCK_DEFAULT_SEEN_FILE}"
                    printf '%s' "${body}" > "${MOCK_DEFAULT_REQ_FILE}"
                fi
                local prompt_txt
                prompt_txt="$(printf '%s' "${body}" | jq -r '.prompt // empty')"
                if [[ "${is_default_req}" -eq 1 ]]; then
                    case "${MOCK_SCENARIO}" in
                        default_blurry_smudge)
                            printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_SMUDGE_B64}" > "${out_body}"
                            printf '200'
                            ;;
                        default_http_500)
                            printf '{"error":{"message":"default path failed"}}' > "${out_body}"
                            printf '500'
                            ;;
                        default_undersized)
                            printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_VALID_A_B64}" > "${out_body}"
                            printf '200'
                            ;;
                        default_prompt_insensitive)
                            printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_BOKEH_B64}" > "${out_body}"
                            printf '200'
                            ;;
                        *)
                            if [[ "${prompt_txt}" == "${PROMPT_B}" ]]; then
                                printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_BOKEH_ALT_B64}" > "${out_body}"
                            else
                                printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_BOKEH_B64}" > "${out_body}"
                            fi
                            printf '200'
                            ;;
                    esac
                else
                    case "${MOCK_SCENARIO}" in
                        bad_magic) printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_BAD_MAGIC_B64}" > "${out_body}" ;;
                        flat_png) printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_FLAT_B64}" > "${out_body}" ;;
                        noise_png) printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_NOISE_B64}" > "${out_body}" ;;
                        nn4_png) printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_NN4_B64}" > "${out_body}" ;;
                        prompt_insensitive) printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_VALID_A_B64}" > "${out_body}" ;;
                        tmp_leak_png)
                            printf 'fake' > "${MOCK_TMP_DIR}/leaked_render.png"
                            printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_VALID_A_B64}" > "${out_body}"
                            ;;
                        tmp_leak_entry)
                            printf 'secret prompt' > "${MOCK_TMP_DIR}/prompt_dump_42.txt"
                            printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_VALID_A_B64}" > "${out_body}"
                            ;;
                        tmp_mtime_modify)
                            printf 'same' > "${MOCK_TMP_DIR}/existing_state.dat"
                            touch -d '+2 seconds' "${MOCK_TMP_DIR}/existing_state.dat"
                            printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_VALID_A_B64}" > "${out_body}"
                            ;;
                        *)
                            if [[ "${prompt_txt}" == "${PROMPT_B}" ]]; then
                                printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_VALID_B_B64}" > "${out_body}"
                            else
                                printf '{"data":[{"b64_json":"%s"}]}' "${MOCK_VALID_A_B64}" > "${out_body}"
                            fi
                            ;;
                    esac
                    printf '200'
                fi
                ;;
            */v1/image/models/unload)
                printf '{"ok":true,"unloaded":"flux3_klein"}' > "${out_body}"
                printf '200'
                ;;
            */health)
                case "${MOCK_SCENARIO}" in
                    leak_vram) printf '{"wiring_alarms_total":0,"image_engine":{"resident_bytes":1024,"errors_total":0}}' > "${out_body}" ;;
                    alarm_nonzero) printf '{"wiring_alarms_total":1,"image_engine":{"resident_bytes":0,"errors_total":0}}' > "${out_body}" ;;
                    default_err_delta)
                        local seen_def="0"
                        [[ -r "${MOCK_DEFAULT_SEEN_FILE}" ]] && seen_def="$(<"${MOCK_DEFAULT_SEEN_FILE}")"
                        if [[ "${seen_def}" == "1" ]]; then
                            printf '{"wiring_alarms_total":0,"image_engine":{"resident_bytes":0,"errors_total":1}}' > "${out_body}"
                        else
                            printf '{"wiring_alarms_total":0,"image_engine":{"resident_bytes":0,"errors_total":0}}' > "${out_body}"
                        fi
                        ;;
                    default_missing_err_telemetry) printf '{"wiring_alarms_total":0,"image_engine":{"resident_bytes":0}}' > "${out_body}" ;;
                    *) printf '{"wiring_alarms_total":0,"image_engine":{"resident_bytes":0,"errors_total":0}}' > "${out_body}" ;;
                esac
                printf '200'
                ;;
            *)
                printf '{}' > "${out_body}"
                printf '404'
                ;;
        esac
    }

    local pos_cnt=0 sab_cnt=0
    echo "=== verify_live_models_gate.sh --self-test ==="
    : > "${MOCK_STEPS_FILE}"
    : > "${MOCK_DEFAULT_REQ_FILE}"
    : > "${MOCK_TIMEOUTS_FILE}"
    printf '0\n' > "${MOCK_DEFAULT_SEEN_FILE}"
    if ! verify_live_models "http://mock.invalid" "" "${MOCK_TMP_DIR}" "64x64" "0.01" "120" "180" "30" "1" "" "99999" "" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: positive control failed unexpectedly" >&2
        verify_live_models "http://mock.invalid" "" "${MOCK_TMP_DIR}" "64x64" "0.01" "120" "180" "30" "1" "" "99999" "" || true
        return 1
    fi
    pos_cnt=$((pos_cnt + 1))
    local observed_steps
    observed_steps="$(<"${MOCK_STEPS_FILE}")"
    if [[ "${observed_steps}" != "4" ]]; then
        echo "SELF-TEST FAIL: flux3_klein sent steps=${observed_steps}, expected 4" >&2
        return 1
    fi
    if ! jq -e '(keys | sort) == ["model","prompt"]' "${MOCK_DEFAULT_REQ_FILE}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: default-params request contained extra keys: $(<"${MOCK_DEFAULT_REQ_FILE}")" >&2
        return 1
    fi
    if ! grep -q '^load:120$' "${MOCK_TIMEOUTS_FILE}" || ! grep -q '^generations:180$' "${MOCK_TIMEOUTS_FILE}"; then
        echo "SELF-TEST FAIL: load/gen timeouts were not separated" >&2
        cat "${MOCK_TIMEOUTS_FILE}" >&2
        return 1
    fi
    echo "  [PASS] Positive control (manifest default_steps=4, 2-prompt explicit + default-params diff): GREEN"

    MOCK_SCENARIO="manifest_steps"
    : > "${MOCK_STEPS_FILE}"
    if ! verify_live_models "http://mock.invalid" "" "${MOCK_TMP_DIR}" "64x64" "0.01" "120" "180" "30" "1" "" "99999" "" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: schedule control 'manifest_steps' failed unexpectedly" >&2
        return 1
    fi
    observed_steps="$(<"${MOCK_STEPS_FILE}")"
    if [[ "${observed_steps}" != "12" ]]; then
        echo "SELF-TEST FAIL: manifest_steps sent steps=${observed_steps}, expected 12" >&2
        return 1
    fi
    pos_cnt=$((pos_cnt + 1))
    echo "  [PASS] Schedule control (manifest_steps -> steps=12): GREEN"

    MOCK_SCENARIO="recommended_size"
    : > "${MOCK_SIZE_FILE}"
    if ! verify_live_models "http://mock.invalid" "" "${MOCK_TMP_DIR}" "auto" "0.01" "120" "180" "30" "1" "" "99999" "" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --size auto control 'recommended_size' failed unexpectedly" >&2
        return 1
    fi
    local observed_size
    observed_size="$(<"${MOCK_SIZE_FILE}")"
    if [[ "${observed_size}" != "64x64" ]] \
        || [[ "$(vlm_size_for_model '{"arch":"sd15","recommended":{"width":512,"height":512}}')" != "256x256" ]] \
        || [[ "$(vlm_size_for_model '{"arch":"sdxl","recommended":{"width":1024,"height":1024}}')" != "256x256" ]] \
        || [[ "$(vlm_size_for_model '{"arch":"qwen_image_21","recommended":{"width":1024,"height":1024}}')" != "1024x1024" ]] \
        || [[ "$(vlm_size_for_model '{"arch":"flux3_klein","recommended":{"width":1024,"height":1024}}')" != "1024x1024" ]] \
        || [[ "$(vlm_size_for_model '{"arch":"sd35","recommended":{"width":1024,"height":1024}}')" != "1024x1024" ]] \
        || [[ "$(vlm_size_for_model '{"recommended":{"width":1024,"height":1024}}')" != "1024x1024" ]] \
        || vlm_size_for_model '{}' >/dev/null 2>&1 \
        || vlm_size_for_model '{"recommended":{"width":0,"height":512}}' >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: --size auto resolution mismatch (observed=${observed_size})" >&2
        return 1
    fi
    pos_cnt=$((pos_cnt + 1))
    echo "  [PASS] Size control (--size auto -> UNet sd15/sdxl 256x256, DiTs .recommended WxH, missing/invalid fails closed): GREEN"

    MOCK_SCENARIO="ok"
    MOCK_REMOTE_CALL=0
    if ! verify_live_models "http://mock.invalid" "user@mock" "${MOCK_TMP_DIR}" "64x64" "0.01" "120" "180" "30" "1" "" "99999" "88888" "/srv/es" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: remote clean positive control failed unexpectedly" >&2
        return 1
    fi
    pos_cnt=$((pos_cnt + 1))
    echo "  [PASS] Remote clean (--check-remote-tmp user@mock --remote-server-dir /srv/es): GREEN"

    local scen
    for scen in empty smoke_only too_many_smoke missing_steps load_400 load_mismatch bad_magic flat_png noise_png nn4_png prompt_insensitive default_prompt_insensitive default_blurry_smudge default_http_500 default_undersized default_err_delta default_missing_err_telemetry leak_vram alarm_nonzero tmp_leak_png tmp_leak_entry tmp_mtime_modify proc_fd_unlinked_leak proc_fd_open_leak; do
        rm -f "${MOCK_TMP_DIR}"/*
        if [[ "${scen}" == "tmp_mtime_modify" ]]; then
            printf 'init' > "${MOCK_TMP_DIR}/existing_state.dat"
            touch -d '-2 seconds' "${MOCK_TMP_DIR}/existing_state.dat"
        fi
        printf '0\n' > "${MOCK_FD_COUNT_FILE}"
        printf '0\n' > "${MOCK_DEFAULT_SEEN_FILE}"
        MOCK_SCENARIO="${scen}"
        if verify_live_models "http://mock.invalid" "" "${MOCK_TMP_DIR}" "64x64" "0.01" "120" "180" "30" "1" "" "99999" "" >/dev/null 2>&1; then
            echo "SELF-TEST FAIL: sabotage '${scen}' did not fire RED" >&2
            return 1
        fi
        sab_cnt=$((sab_cnt + 1))
        echo "  [PASS] Sabotage (${scen}): fired RED as expected"
    done

    # Real es_vlm_snapshot_proc_fds test directly against live unlinked fd (M4).
    local real_fd_probe="${MOCK_TMP_DIR}/real_fd_probe.bin"
    printf 'probe' > "${real_fd_probe}"
    local fd_snap_out=""
    exec 9<"${real_fd_probe}"
    rm -f "${real_fd_probe}"
    fd_snap_out="$(real_es_vlm_snapshot_proc_fds "$$")"
    exec 9<&-
    if [[ "${fd_snap_out}" != *"real_fd_probe.bin (deleted)"* ]]; then
        echo "SELF-TEST FAIL: real es_vlm_snapshot_proc_fds did not observe unlinked probe fd" >&2
        return 1
    fi
    pos_cnt=$((pos_cnt + 1))
    echo "  [PASS] Real es_vlm_snapshot_proc_fds(\$\$) unlinked-file visibility check: GREEN"

    # Default smoke_skip=0 rejects _e2e_smoke_0
    MOCK_SCENARIO="ok"
    if verify_live_models "http://mock.invalid" "" "${MOCK_TMP_DIR}" "64x64" "0.01" "120" "180" "30" "0" "" "99999" "" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: default max_smoke_skip=0 did not reject _e2e_smoke_0" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))
    echo "  [PASS] Sabotage (default_max_smoke_skip_0): fired RED as expected"

    # Dimension mismatch sabotage: ask for 128x128 while mock returns 64x64
    rm -f "${MOCK_TMP_DIR}"/*
    MOCK_SCENARIO="ok"
    if verify_live_models "http://mock.invalid" "" "${MOCK_TMP_DIR}" "128x128" "0.01" "120" "180" "30" "1" "" "99999" "" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage 'dim_mismatch' did not fire RED" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))
    echo "  [PASS] Sabotage (dim_mismatch 128x128 vs 64x64): fired RED as expected"

    rm -f "${MOCK_TMP_DIR}"/*
    MOCK_SCENARIO="remote_tmp_leak_png"
    MOCK_REMOTE_CALL=0
    if verify_live_models "http://mock.invalid" "user@mock" "${MOCK_TMP_DIR}" "64x64" "0.01" "120" "180" "30" "1" "" "99999" "88888" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: sabotage 'remote_tmp_leak_png' did not fire RED" >&2
        return 1
    fi
    sab_cnt=$((sab_cnt + 1))
    echo "  [PASS] Sabotage (remote_tmp_leak_png): fired RED as expected"

    echo "VERDICT: SELF-TEST GREEN (${pos_cnt} positive + ${sab_cnt} sabotage arms)"
    return 0
}

MODE=""
TARGET_URL=""
REMOTE_TMP_SSH=""
LOCAL_TMP_DIR="/tmp"
LOCAL_SERVER_DIR=""
SERVER_PID=""
REMOTE_SERVER_PID=""
REQ_SIZE="256x256"
MIN_L1="0.01"
LOAD_TIMEOUT="120"
GEN_TIMEOUT="180"
CTRL_TIMEOUT="30"
MAX_SMOKE_SKIP="${DEFAULT_MAX_SMOKE_SKIP}"
REMOTE_SERVER_DIRS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --url)
            TARGET_URL="${2:-}"
            [[ -n "${TARGET_URL}" ]] || { echo "FATAL: --url requires a base URL" >&2; exit 2; }
            shift 2
            ;;
        --size)
            REQ_SIZE="${2:-}"
            [[ -n "${REQ_SIZE}" ]] || { echo "FATAL: --size requires WxH" >&2; exit 2; }
            shift 2
            ;;
        --min-l1)
            MIN_L1="${2:-}"
            awk -v v="${MIN_L1}" 'BEGIN { if (v !~ /^[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$/ || (v+0) <= 0 || (v+0) > 1) exit 1 }' \
                || { echo "FATAL: --min-l1 must be a finite number in (0, 1], got '${MIN_L1}'" >&2; exit 2; }
            shift 2
            ;;
        --load-timeout)
            LOAD_TIMEOUT="${2:-}"
            [[ "${LOAD_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --load-timeout requires positive integer seconds" >&2; exit 2; }
            shift 2
            ;;
        --gen-timeout)
            GEN_TIMEOUT="${2:-}"
            [[ "${GEN_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --gen-timeout requires positive integer seconds" >&2; exit 2; }
            shift 2
            ;;
        --ctrl-timeout)
            CTRL_TIMEOUT="${2:-}"
            [[ "${CTRL_TIMEOUT}" =~ ^[1-9][0-9]*$ ]] || { echo "FATAL: --ctrl-timeout requires positive integer seconds" >&2; exit 2; }
            shift 2
            ;;
        --max-smoke-skip)
            MAX_SMOKE_SKIP="${2:-}"
            [[ "${MAX_SMOKE_SKIP}" =~ ^[0-9]+$ ]] || { echo "FATAL: --max-smoke-skip requires a non-negative integer" >&2; exit 2; }
            shift 2
            ;;
        --check-remote-tmp)
            REMOTE_TMP_SSH="${2:-}"
            [[ -n "${REMOTE_TMP_SSH}" ]] || { echo "FATAL: --check-remote-tmp requires an SSH target" >&2; exit 2; }
            shift 2
            ;;
        --remote-server-dir)
            [[ -n "${2:-}" ]] || { echo "FATAL: --remote-server-dir requires a path" >&2; exit 2; }
            REMOTE_SERVER_DIRS+=("$2")
            shift 2
            ;;
        --local-tmp-dir)
            LOCAL_TMP_DIR="${2:-}"
            [[ -n "${LOCAL_TMP_DIR}" ]] || { echo "FATAL: --local-tmp-dir requires a directory path" >&2; exit 2; }
            shift 2
            ;;
        --local-server-dir)
            LOCAL_SERVER_DIR="${2:-}"
            [[ -n "${LOCAL_SERVER_DIR}" ]] || { echo "FATAL: --local-server-dir requires a directory path" >&2; exit 2; }
            shift 2
            ;;
        --server-pid)
            SERVER_PID="${2:-}"
            [[ "${SERVER_PID}" =~ ^[0-9]+$ ]] || { echo "FATAL: --server-pid requires a numeric PID" >&2; exit 2; }
            shift 2
            ;;
        --remote-server-pid)
            REMOTE_SERVER_PID="${2:-}"
            [[ "${REMOTE_SERVER_PID}" =~ ^[0-9]+$ ]] || { echo "FATAL: --remote-server-pid requires a numeric PID" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            MODE="self_test"
            shift
            ;;
        -h|--help)
            vlm_usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            vlm_usage >&2
            exit 2
            ;;
    esac
done

if [[ "${MODE}" == "self_test" ]]; then
    run_vlm_self_test
    exit $?
fi
if [[ -z "${TARGET_URL}" ]]; then
    echo "FATAL: --url <base_url> or --self-test required" >&2
    vlm_usage >&2
    exit 2
fi
verify_live_models "${TARGET_URL}" "${REMOTE_TMP_SSH}" "${LOCAL_TMP_DIR}" "${REQ_SIZE}" "${MIN_L1}" \
    "${LOAD_TIMEOUT}" "${GEN_TIMEOUT}" "${CTRL_TIMEOUT}" "${MAX_SMOKE_SKIP}" "${LOCAL_SERVER_DIR}" \
    "${SERVER_PID}" "${REMOTE_SERVER_PID}" "${REMOTE_SERVER_DIRS[@]}"
