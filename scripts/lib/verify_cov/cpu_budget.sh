# Canonical hard < 50% prod CPU ceiling and low-priority runner helpers.
# Pure Bash + POSIX tools (zero dynamic scripting interpreters, zero systemd-run).

esv_cgroup_cpu_limit() {
    local best=0 cg_rel="" dir="" line="" quota="" period="" eff=0
    # cgroup v2: walk current slice up to /sys/fs/cgroup reading cpu.max.
    if [[ -r /proc/self/cgroup ]]; then
        while IFS= read -r line; do
            if [[ "${line}" == 0::* ]]; then
                cg_rel="${line#0::}"
                break
            fi
        done < /proc/self/cgroup
    fi
    if [[ -d /sys/fs/cgroup ]]; then
        dir="/sys/fs/cgroup${cg_rel}"
        while [[ "${dir}" == /sys/fs/cgroup* ]]; do
            if [[ -r "${dir}/cpu.max" ]]; then
                read -r quota period < "${dir}/cpu.max" || quota=""
                if [[ "${quota}" =~ ^[1-9][0-9]*$ && "${period}" =~ ^[1-9][0-9]*$ ]]; then
                    eff=$(( quota / period ))
                    if (( eff < 1 )); then eff=1; fi
                    if (( best == 0 || eff < best )); then best="${eff}"; fi
                fi
            fi
            [[ "${dir}" == "/sys/fs/cgroup" ]] && break
            dir="${dir%/*}"
            [[ -z "${dir}" ]] && dir="/sys/fs/cgroup"
        done
    fi
    # cgroup v1 fallback: cpu.cfs_quota_us / cpu.cfs_period_us.
    if [[ -r /sys/fs/cgroup/cpu/cpu.cfs_quota_us && -r /sys/fs/cgroup/cpu/cpu.cfs_period_us ]]; then
        read -r quota < /sys/fs/cgroup/cpu/cpu.cfs_quota_us || quota=""
        read -r period < /sys/fs/cgroup/cpu/cpu.cfs_period_us || period=""
        if [[ "${quota}" =~ ^[1-9][0-9]*$ && "${period}" =~ ^[1-9][0-9]*$ ]]; then
            eff=$(( quota / period ))
            if (( eff < 1 )); then eff=1; fi
            if (( best == 0 || eff < best )); then best="${eff}"; fi
        fi
    fi
    printf '%d\n' "${best}"
}

esv_host_nproc() {
    local n="" cg_n=0
    n="$(nproc 2>/dev/null || printf '4')"
    if [[ ! "${n}" =~ ^[0-9]+$ || "${n}" -lt 1 ]]; then
        n=1
    fi
    cg_n="$(esv_cgroup_cpu_limit)"
    if [[ "${cg_n}" =~ ^[1-9][0-9]*$ ]] && (( cg_n < n )); then
        n="${cg_n}"
    fi
    printf '%d\n' "${n}"
}

# Strictly < nproc / 2: (nproc - 1) / 2 for nproc > 2, else 1.
# On a 32-thread host this returns 15.
esv_hard_cpu_cap() {
    local n cap
    n="$(esv_host_nproc)"
    if (( n > 2 )); then
        cap=$(( (n - 1) / 2 ))
    else
        cap=1
    fi
    printf '%d\n' "${cap}"
}

# Live host memory/swap telemetry in MiB from /proc/meminfo (0 if unavailable).
esv_mem_available_mb() {
    local kb=0
    if [[ -r /proc/meminfo ]]; then
        kb="$(awk '/^MemAvailable:[[:space:]]/ { print $2; exit }' /proc/meminfo 2>/dev/null)" || kb=0
    fi
    if [[ "${kb}" =~ ^[0-9]+$ ]]; then
        printf '%d\n' $(( kb / 1024 ))
    else
        printf '0\n'
    fi
}

esv_swap_total_mb() {
    local kb=0
    if [[ -r /proc/meminfo ]]; then
        kb="$(awk '/^SwapTotal:[[:space:]]/ { print $2; exit }' /proc/meminfo 2>/dev/null)" || kb=0
    fi
    if [[ "${kb}" =~ ^[0-9]+$ ]]; then
        printf '%d\n' $(( kb / 1024 ))
    else
        printf '0\n'
    fi
}

esv_swap_free_mb() {
    local kb=0
    if [[ -r /proc/meminfo ]]; then
        kb="$(awk '/^SwapFree:[[:space:]]/ { print $2; exit }' /proc/meminfo 2>/dev/null)" || kb=0
    fi
    if [[ "${kb}" =~ ^[0-9]+$ ]]; then
        printf '%d\n' $(( kb / 1024 ))
    else
        printf '0\n'
    fi
}

# Throttle worker count downward under live RAM/swap pressure (never raises above $1).
_esv_apply_mem_cap() {
    local j="$1" ma="" st="" sf=""
    [[ -r /proc/meminfo ]] || { printf '%d\n' "${j}"; return 0; }
    read -r ma st sf < <(awk '
        /^MemAvailable:[[:space:]]/ { ma=$2 }
        /^SwapTotal:[[:space:]]/    { st=$2 }
        /^SwapFree:[[:space:]]/     { sf=$2 }
        END {
            printf "%s %s %s\n", (ma=="" ? "-" : int(ma/1024)), (st=="" ? "-" : int(st/1024)), (sf=="" ? "-" : int(sf/1024))
        }
    ' /proc/meminfo 2>/dev/null) || { printf '%d\n' "${j}"; return 0; }
    if [[ "${ma}" =~ ^[0-9]+$ ]]; then
        if (( ma < 12288 && j > 4 )); then j=4; fi
        if (( ma < 8192 && j > 2 )); then j=2; fi
        if (( ma < 3072 && j > 1 )); then j=1; fi
    fi
    if [[ "${ma}" =~ ^[0-9]+$ && "${st}" =~ ^[0-9]+$ && "${sf}" =~ ^[0-9]+$ ]] && (( ma < 16384 && st > 0 && sf < 1024 && j > 2 )); then
        j=2
    fi
    if (( j < 1 )); then j=1; fi
    printf '%d\n' "${j}"
}

# Refuse to launch parallel compilers when both RAM and swap headroom are critically low.
esv_check_mem_headroom() {
    local ma_mb=0 st_mb=0 sf_mb=0 has_ma=0
    [[ -r /proc/meminfo ]] || return 0
    ma_mb="$(esv_mem_available_mb)"
    st_mb="$(esv_swap_total_mb)"
    sf_mb="$(esv_swap_free_mb)"
    if (( ma_mb < 2048 && st_mb > 0 && sf_mb < 512 )); then
        if awk '/^MemAvailable:[[:space:]]/ { found=1; exit } END { exit (found ? 0 : 1) }' /proc/meminfo 2>/dev/null; then
            has_ma=1
        fi
        if (( has_ma == 1 )); then
            echo "FAIL [mem-guard] low RAM/swap (MemAvailable=${ma_mb}MiB SwapFree=${sf_mb}MiB/${st_mb}MiB) — refusing to launch parallel compilers" >&2
            return 1
        fi
    fi
    return 0
}

_fv_list_children() {
    local target_pid="$1" c="" cfile=""
    if command -v pgrep >/dev/null 2>&1; then
        pgrep -P "${target_pid}" 2>/dev/null || return 0
        return 0
    fi
    local -a task_children=()
    shopt -s nullglob
    task_children=(/proc/"${target_pid}"/task/*/children)
    shopt -u nullglob
    for cfile in "${task_children[@]}"; do
        [[ -r "${cfile}" ]] || continue
        for c in $(<"${cfile}"); do
            [[ "${c}" =~ ^[0-9]+$ ]] && printf '%s\n' "${c}"
        done
    done
    return 0
}

_fv_kill_tree() {
    local target_pid="$1"
    [[ -n "${target_pid}" && "${target_pid}" =~ ^[0-9]+$ ]] || return 0
    _fv_kill_tree_sig "${target_pid}" TERM
    local fifo="" wfd="" r_rc=0 i=0 alive=0 child="" children=""
    fifo="$(mktemp -u /tmp/esv_fv_tick_XXXXXX)" || fifo=""
    if [[ -n "${fifo}" ]] && mkfifo "${fifo}" 2>/dev/null; then
        exec {wfd}<>"${fifo}"
        rm -f "${fifo}"
    fi
    while (( i < 3 )); do
        alive=0
        if kill -0 "${target_pid}" >/dev/null 2>&1; then
            alive=1
        else
            children="$(_fv_list_children "${target_pid}")"
            for child in ${children}; do
                if kill -0 "${child}" >/dev/null 2>&1; then
                    alive=1
                    break
                fi
            done
        fi
        if (( alive == 0 )); then
            break
        fi
        if [[ -n "${wfd}" ]]; then
            read -r -t 0.1 -u "${wfd}" _ >/dev/null 2>&1 || r_rc=$?
            : "${r_rc}"
        fi
        i=$((i + 1))
    done
    if [[ -n "${wfd}" ]]; then
        exec {wfd}>&-
    fi
    alive=0
    if kill -0 "${target_pid}" >/dev/null 2>&1; then
        alive=1
    else
        children="$(_fv_list_children "${target_pid}")"
        for child in ${children}; do
            if kill -0 "${child}" >/dev/null 2>&1; then
                alive=1
                break
            fi
        done
    fi
    if (( alive == 1 )); then
        _fv_kill_tree_sig "${target_pid}" KILL
    fi
    return 0
}

# Total concurrent worker ceiling: default min(6, max(2, nproc / 4)).
# On a 32-thread host: 6 workers (18.75% CPU, strictly < 50% cap 15).
# Honors ESV_MAX_TOTAL_JOBS only if it is a positive integer, and ALWAYS
# fail-closed clamps to <= esv_hard_cpu_cap().
esv_max_cpu_jobs() {
    local n cap def j
    n="$(esv_host_nproc)"
    cap="$(esv_hard_cpu_cap)"
    def=$(( n / 4 ))
    if (( def < 2 )); then def=2; fi
    if (( def > 6 )); then def=6; fi
    j="${ESV_MAX_TOTAL_JOBS:-${def}}"
    if [[ ! "${j}" =~ ^[0-9]+$ || "${j}" -lt 1 ]]; then
        j="${def}"
    fi
    if (( j > cap )); then
        j="${cap}"
    fi
    if (( j < 1 )); then j=1; fi
    j="$(_esv_apply_mem_cap "${j}")"
    printf '%d\n' "${j}"
}

# Make parallelism ceiling: default min(6, max(2, nproc / 4)).
# Honors ESV_MAX_MAKE_JOBS only if positive integer, ALWAYS clamped <= esv_hard_cpu_cap().
esv_make_jobs() {
    local n cap def j
    n="$(esv_host_nproc)"
    cap="$(esv_hard_cpu_cap)"
    def=$(( n / 4 ))
    if (( def < 2 )); then def=2; fi
    if (( def > 6 )); then def=6; fi
    j="${ESV_MAX_MAKE_JOBS:-${def}}"
    if [[ ! "${j}" =~ ^[0-9]+$ || "${j}" -lt 1 ]]; then
        j="${def}"
    fi
    if (( j > cap )); then
        j="${cap}"
    fi
    if (( j < 1 )); then j=1; fi
    j="$(_esv_apply_mem_cap "${j}")"
    printf '%d\n' "${j}"
}

# Execute a command at low CPU and idle I/O scheduling priority.
esv_run_lowprio() {
    if command -v ionice >/dev/null 2>&1; then
        nice -n 15 ionice -c 3 "$@"
    else
        nice -n 15 "$@"
    fi
}

# Atomically claim idle worker slots in [min_floor, max_cap] <= max_total under
# an exclusive flock on ${work_tmp}/lane_slots.lock with fair-share capping and
# persist ${lane_pid} ${av} when changed.
esv_claim_lane_slots() {
    local work_tmp="$1" lane_pid="$2" min_floor="$3" max_total="$4" max_cap="${5:-${max_total}}"
    local slots_file="${work_tmp}/lane_slots"
    local lock_file="${work_tmp}/lane_slots.lock"
    if [[ -z "${work_tmp}" || ! -f "${work_tmp}/lanes_recorded" || ! "${lane_pid}" =~ ^[1-9][0-9]*$ ]]; then
        printf '%d\n' "${min_floor}"
        return 0
    fi
    if command -v flock >/dev/null 2>&1; then
        (
            flock -x 9 || exit 1
            local ao=0 alive_other=0 lp="" ls="" kept="" raw_prev="" st="" st_tail="" st_ch="" alive=0
            declare -A seen_lp=()
            if [[ -f "${slots_file}" ]]; then
                IFS= read -r -d '' raw_prev < "${slots_file}" || :
                while read -r lp ls; do
                    [[ "${lp}" =~ ^[1-9][0-9]*$ && "${ls}" =~ ^[1-9][0-9]*$ ]] || continue
                    if [[ "${lp}" == "${lane_pid}" || -n "${seen_lp[${lp}]:-}" ]]; then
                        continue
                    fi
                    seen_lp["${lp}"]=1
                    alive=0
                    if [[ -r "/proc/${lp}/stat" ]]; then
                        IFS= read -r st < "/proc/${lp}/stat" || st=""
                        if [[ -n "${st}" ]]; then
                            st_tail="${st##*) }"
                            st_ch="${st_tail:0:1}"
                            if [[ "${st_ch}" != "Z" && "${st_ch}" != "X" && "${st_ch}" != "x" ]]; then
                                alive=1
                            fi
                        fi
                    elif kill -0 "${lp}" >/dev/null 2>&1; then
                        alive=1
                    fi
                    if (( alive == 1 )); then
                        ao=$((ao + ls))
                        alive_other=$((alive_other + 1))
                        kept+="${lp} ${ls}"$'\n'
                    fi
                done < "${slots_file}"
            fi
            local total_lanes=$((alive_other + 1))
            local fair_cap=$(( (max_total + total_lanes - 1) / total_lanes ))
            if (( fair_cap < min_floor )); then fair_cap="${min_floor}"; fi
            local av=$((max_total - ao))
            if (( av > fair_cap )); then av="${fair_cap}"; fi
            if (( av < min_floor )); then av="${min_floor}"; fi
            if (( av > max_cap )); then av="${max_cap}"; fi
            if (( av > max_total )); then av="${max_total}"; fi
            if (( av < 1 )); then av=1; fi
            kept+="${lane_pid} ${av}"$'\n'
            if [[ "${kept}" != "${raw_prev}" ]]; then
                local tmp_sf="${slots_file}.tmp.$$"
                if printf '%s' "${kept}" > "${tmp_sf}" 2>/dev/null; then
                    if ! mv -f "${tmp_sf}" "${slots_file}" 2>/dev/null; then
                        rm -f "${tmp_sf}" 2>/dev/null || :
                    fi
                else
                    rm -f "${tmp_sf}" 2>/dev/null || :
                fi
            fi
            printf '%d\n' "${av}"
        ) 9>"${lock_file}" && return 0
    fi
    printf '%d\n' "${min_floor}"
}
