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
