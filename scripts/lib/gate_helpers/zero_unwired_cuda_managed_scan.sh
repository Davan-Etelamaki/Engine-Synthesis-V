# Scope: check_cuda_malloc_managed extracted from scripts/check_zero_unwired.sh so
#        the gate stays under the 1500-LOC monolith limit. Pure function, sourced.
set -o pipefail
_CM_IN_BLOCK=0
_CM_IN_DQ=0
_CM_CLEAN=""
_cm_collect_files() {
    local dir="$1" entry base
    local -a ents=()
    shopt -s nullglob dotglob
    ents=("$dir"/*)
    for entry in "${ents[@]}"; do
        if [[ -d "$entry" && ! -L "$entry" ]]; then
            _cm_collect_files "$entry"
        elif [[ -f "$entry" && ! -L "$entry" ]]; then
            base="${entry##*/}"
            if [[ "$base" == *.cu || "$base" == *.cuh ]]; then printf '%s\n' "$entry"; fi
        fi
    done
}
_cm_strip_c() {
    local raw="$1" out="" i=0 n=${#raw} rem pre best pos ch nxt
    local dq='"' bs='\' sl='/'
    while (( i < n )); do
        rem="${raw:i}"; best=-1
        if (( _CM_IN_BLOCK )); then
            if [[ "$rem" == *"*/"* ]]; then
                pre="${rem%%"*/"*}"
                out+=" "
                i=$((i + ${#pre} + 2))
                _CM_IN_BLOCK=0
            else
                i=$n
            fi
            continue
        fi
        if (( _CM_IN_DQ )); then
            if [[ "$rem" == *"$bs"* ]]; then
                pre="${rem%%"$bs"*}"
                best=${#pre}
            fi
            if [[ "$rem" == *"$dq"* ]]; then
                pre="${rem%%"$dq"*}"
                pos=${#pre}
                if (( best < 0 || pos < best )); then
                    best=$pos
                fi
            fi
            if (( best < 0 )); then
                i=$n
                continue
            fi
            i=$((i + best)); ch="${raw:i:1}"
            if [[ "$ch" == "$bs" ]]; then
                i=$((i + 2))
                continue
            fi
            if [[ "$ch" == "$dq" ]]; then
                _CM_IN_DQ=0
                out+=" "
            fi
            i=$((i + 1)); continue
        fi
        if [[ "$rem" == *"$sl"* ]]; then
            pre="${rem%%"$sl"*}"
            best=${#pre}
        fi
        if [[ "$rem" == *"$dq"* ]]; then
            pre="${rem%%"$dq"*}"
            pos=${#pre}
            if (( best < 0 || pos < best )); then
                best=$pos
            fi
        fi
        if (( best < 0 )); then
            out+="$rem"
            i=$n
            continue
        fi
        if (( best > 0 )); then
            out+="${rem:0:best}"
            i=$((i + best))
        fi
        ch="${raw:i:1}"; nxt=""; (( i + 1 < n )) && nxt="${raw:i+1:1}"
        if [[ "$ch" == "$sl" ]]; then
            if [[ "$nxt" == "$sl" ]]; then break; fi
            if [[ "$nxt" == "*" ]]; then
                _CM_IN_BLOCK=1
                out+=" "
                i=$((i + 2))
                continue
            fi
            out+="$sl"; i=$((i + 1)); continue
        fi
        if [[ "$ch" == "$dq" ]]; then
            _CM_IN_DQ=1
            i=$((i + 1))
            continue
        fi
        out+="$ch"; i=$((i + 1))
    done
    _CM_CLEAN="$out"
}
check_cuda_malloc_managed() {
    local scan_cuda_dir="$1"
    local -a cu_list=()
    if [[ ! -e "$scan_cuda_dir" ]]; then
        return 0
    fi
    if [[ ! -d "$scan_cuda_dir" || ! -r "$scan_cuda_dir" ]]; then
        echo "FATAL: cannot read directory ${scan_cuda_dir}" >&2
        return 2
    fi
    mapfile -t cu_list < <(_cm_collect_files "$scan_cuda_dir")
    if [[ "${#cu_list[@]}" -eq 0 ]]; then
        return 0
    fi
    local i j key
    for ((i = 1; i < ${#cu_list[@]}; i++)); do
        key="${cu_list[i]}"; j=$((i - 1))
        while (( j >= 0 )) && [[ "${cu_list[j]}" > "$key" ]]; do
            cu_list[j + 1]="${cu_list[j]}"; j=$((j - 1))
        done
        cu_list[j + 1]="$key"
    done
    local f raw fnum
    for f in "${cu_list[@]}"; do
        if [[ ! -r "$f" ]]; then
            echo "FATAL: cannot read ${f}" >&2
            return 2
        fi
        _CM_IN_BLOCK=0; _CM_IN_DQ=0; fnum=0
        while IFS= read -r raw || [[ -n "$raw" ]]; do
            fnum=$((fnum + 1))
            _cm_strip_c "$raw"
            if [[ "$_CM_CLEAN" =~ (^|[^A-Za-z0-9_])cudaMallocManaged([^A-Za-z0-9_]|$) ||
                  "$_CM_CLEAN" =~ cuda[[:blank:]]*##[[:blank:]]*MallocManaged ]]; then
                printf '%s:%d: %s\n' "$f" "$fnum" "$raw"
            fi
        done < "$f"
    done
    return 0
}
