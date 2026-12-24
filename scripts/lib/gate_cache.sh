# Scope: Strict content-hashed receipt caching for compliance gates.
# Receipts live in <repo>/.v3cache/gate_receipts/<gate>_<sha256>.ok.
# Any 1-byte edit to the gate script, its helper libraries, or any inspected
# file changes <sha256> and forces full live execution. Failures are never cached.
# Pure Bash + POSIX tools (zero dynamic interpreters, zero SKIP_* bypasses).

# Compute a deterministic SHA-256 digest from:
#   $1 = repo root (all relative paths on stdin are resolved from here)
#   $2 = extra key metadata (gate name, CLI flags, script hashes, etc.)
#   stdin = NUL-delimited list of file paths (relative to repo root or absolute)
# Outputs 64-char hex SHA-256 on stdout. Fails closed on any hash/sort error.
gate_cache_hash_nul_stdin() {
    local repo_root="$1"
    local extra_key="$2"
    local jobs
    jobs="$(nproc 2>/dev/null || echo 8)"
    local file_hashes=""
    file_hashes="$(
        cd "${repo_root}" &&
        LC_ALL=C sort -zu |
        xargs -0 -r -P "${jobs}" -n 64 sha256sum |
        LC_ALL=C sort
    )" || return 1
    local digest=""
    digest="$(
        {
            printf 'KEY:%s\n' "${extra_key}"
            printf '%s\n' "${file_hashes}"
        } | sha256sum
    )" || return 1
    printf '%s\n' "${digest%% *}"
}

# Hash an explicit list of files (existing files only; missing paths recorded as ABSENT:<path>).
#   $1 = repo root
#   $@ = file paths (relative to repo root or absolute)
gate_cache_hash_files() {
    local repo_root="$1"
    shift
    local -a existing=()
    local -a missing=()
    local p full
    for p in "$@"; do
        [[ -n "${p}" ]] || continue
        if [[ "${p}" == /* ]]; then
            full="${p}"
        else
            full="${repo_root}/${p}"
        fi
        if [[ -f "${full}" ]]; then
            existing+=("${p}")
        else
            missing+=("${p}")
        fi
    done
    local h_exist=""
    if [[ "${#existing[@]}" -gt 0 ]]; then
        h_exist="$(
            cd "${repo_root}" &&
            sha256sum "${existing[@]}"
        )" || return 1
    fi
    local digest=""
    digest="$(
        {
            [[ -n "${h_exist}" ]] && printf '%s\n' "${h_exist}"
            if [[ "${#missing[@]}" -gt 0 ]]; then
                printf 'ABSENT:%s\n' "${missing[@]}"
            fi
        } | sha256sum
    )" || return 1
    printf '%s\n' "${digest%% *}"
}

# Resolve the receipt path for (<repo_root>, <gate_key>, <hash>).
gate_cache_receipt_path() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    printf '%s/.v3cache/gate_receipts/%s_%s.ok\n' "${repo_root}" "${gate_key}" "${hash}"
}

# Check for a valid cached PASS receipt. If found, replays cached stdout and returns 0.
# Otherwise returns 1.
gate_cache_try_hit() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    [[ -n "${repo_root}" && -n "${gate_key}" && "${#hash}" -eq 64 ]] || return 1
    local receipt
    receipt="$(gate_cache_receipt_path "${repo_root}" "${gate_key}" "${hash}")"
    [[ -f "${receipt}" && -r "${receipt}" ]] || return 1
    local first_line=""
    IFS= read -r first_line < "${receipt}" || return 1
    [[ "${first_line}" == "# GATE_CACHE_V1 ${hash}" ]] || return 1
    tail -n +2 "${receipt}"
    return 0
}

# Check for a valid cached PASS receipt and copy its payload (lines 2..EOF) to <dest_file>.
gate_cache_try_copy() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    local dest_file="$4"
    [[ -n "${repo_root}" && -n "${gate_key}" && "${#hash}" -eq 64 && -n "${dest_file}" ]] || return 1
    local receipt
    receipt="$(gate_cache_receipt_path "${repo_root}" "${gate_key}" "${hash}")"
    [[ -f "${receipt}" && -r "${receipt}" ]] || return 1
    local first_line=""
    IFS= read -r first_line < "${receipt}" || return 1
    [[ "${first_line}" == "# GATE_CACHE_V1 ${hash}" ]] || return 1
    tail -n +2 "${receipt}" > "${dest_file}" || return 1
    return 0
}

# Atomically store a PASS receipt containing <payload_file> and prune old receipts for <gate_key>.
gate_cache_store() {
    local repo_root="$1"
    local gate_key="$2"
    local hash="$3"
    local payload_file="$4"
    [[ -n "${repo_root}" && -n "${gate_key}" && "${#hash}" -eq 64 ]] || return 0
    local cache_dir="${repo_root}/.v3cache/gate_receipts"
    mkdir -p "${cache_dir}" 2>/dev/null || return 0
    local receipt="${cache_dir}/${gate_key}_${hash}.ok"
    local tmp_file="${receipt}.tmp.$$"
    {
        printf '# GATE_CACHE_V1 %s\n' "${hash}"
        if [[ -n "${payload_file}" && -f "${payload_file}" ]]; then
            cat "${payload_file}"
        fi
    } > "${tmp_file}" 2>/dev/null || { rm -f "${tmp_file}"; return 0; }
    mv -f "${tmp_file}" "${receipt}" 2>/dev/null || { rm -f "${tmp_file}"; return 0; }

    # Prune old receipts for this gate_key (keep newest 16).
    local -a old_receipts=()
    local f
    while IFS= read -r f; do
        [[ -n "${f}" ]] && old_receipts+=("${f}")
    done < <(ls -1t "${cache_dir}/${gate_key}_"*.ok 2>/dev/null || printf '')
    if [[ "${#old_receipts[@]}" -gt 16 ]]; then
        local idx
        for ((idx = 16; idx < ${#old_receipts[@]}; idx++)); do
            rm -f "${old_receipts[${idx}]}" 2>/dev/null
        done
    fi
    return 0
}

# Compute transitive local V module directories under <repo_root>/src/ imported by
# a starting list of V directories/files. Emits NUL-delimited repo-relative paths of
# all *.v files in those packages (plus v.mod if present) to stdout.
gate_cache_emit_v_pkg_closure_nul() {
    local repo_root="$1"
    shift
    local -A visited=()
    local -a queue=()
    local item dir
    for item in "$@"; do
        [[ -n "${item}" ]] || continue
        if [[ -d "${repo_root}/${item}" ]]; then
            dir="${item%/}"
        else
            dir="$(dirname "${item}")"
        fi
        if [[ -d "${repo_root}/${dir}" && -z "${visited[${dir}]+x}" ]]; then
            visited["${dir}"]=1
            queue+=("${dir}")
        fi
    done

    local q_idx=0 cur imp_list imp sub
    while [[ "${q_idx}" -lt "${#queue[@]}" ]]; do
        cur="${queue[${q_idx}]}"
        q_idx=$((q_idx + 1))
        local -a vfiles=()
        local vf
        for vf in "${repo_root}/${cur}"/*.v; do
            [[ -f "${vf}" ]] && vfiles+=("${vf}")
        done
        if [[ "${#vfiles[@]}" -gt 0 ]]; then
            imp_list="$(awk '
                /^[[:space:]]*import[[:space:]]+[a-zA-Z_][a-zA-Z0-9_.]*/ {
                    s = $0
                    sub(/^[[:space:]]*import[[:space:]]+/, "", s)
                    sub(/[[:space:]].*$/, "", s)
                    gsub(/\./, "/", s)
                    print s
                }
            ' "${vfiles[@]}")" || return 1
            while IFS= read -r imp; do
                [[ -n "${imp}" ]] || continue
                sub="src/${imp}"
                if [[ -d "${repo_root}/${sub}" && -z "${visited[${sub}]+x}" ]]; then
                    visited["${sub}"]=1
                    queue+=("${sub}")
                fi
            done <<< "${imp_list}"
        fi
    done

    [[ -f "${repo_root}/v.mod" ]] && printf 'v.mod\0'
    for dir in "${queue[@]}"; do
        for vf in "${repo_root}/${dir}"/*.v; do
            [[ -f "${vf}" ]] && printf '%s\0' "${vf#"${repo_root}/"}"
        done
    done
    return 0
}
