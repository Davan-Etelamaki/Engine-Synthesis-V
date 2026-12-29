#!/usr/bin/env bash
# process_bench.sh — Pure-bash Three Ways self-benchmarking & bottleneck-tracking library.
# Source for pb_init, pb_stage_begin, pb_stage_end, pb_record_stage_ms, pb_mark_skipped,
# pb_mark_blocked, pb_set_defect_origin, pb_inc_retry, pb_finish; run directly for
# --summary [log_path], --retro [log_path], --run ..., or --self-test. Never alters caller opts/traps.

set -o pipefail
_PB_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_PB_REPO_ROOT="$(cd "${_PB_LIB_DIR}/../../.." && pwd)"
declare -g _PB_PROCESS="" _PB_BUDGET_MS=0 _PB_LOG_PATH="" _PB_START_MS=0 _PB_SELF_TEST_TMP=""
declare -g _PB_DEFECT_ORIGIN="" _PB_RETRY_COUNT=0
declare -gA _PB_STAGE_START=() _PB_STAGE_MS=() _PB_STAGE_STATUS=()
declare -ga _PB_STAGE_ORDER=() _PB_SKIPPED_STAGES=() _PB_BLOCKED_STAGES=()

_pb_die() {
    printf 'process_bench: %s\n' "$1" >&2
    return 1
}

_pb_now_ms() { date +%s%3N; }

_pb_default_log() {
    printf '%s\n' "${ESV_PROCESS_BENCH_LOG:-${_PB_REPO_ROOT}/build/process_benchmarks.jsonl}"
}

_pb_validate_name() {
    [[ "${1:-}" =~ ^[A-Za-z0-9_-]+$ ]] || _pb_die "invalid stage name: ${1:-}"
}

_pb_store_stage() {
    local name="$1" ms="$2" status="$3"
    [[ -n "${_PB_STAGE_STATUS[${name}]+x}" ]] || _PB_STAGE_ORDER+=("${name}")
    _PB_STAGE_MS["${name}"]="${ms}"
    _PB_STAGE_STATUS["${name}"]="${status}"
}

_pb_array_contains() {
    local needle="$1"
    shift
    local item
    for item in "$@"; do
        [[ "${item}" == "${needle}" ]] && return 0
    done
    return 1
}

_pb_json_str_array() {
    if (( $# == 0 )); then
        printf '[]\n'
        return 0
    fi
    printf '%s\n' "$@" | jq -Rsc 'split("\n") | map(select(length > 0))'
}

_pb_git_sha() {
    local sha="" rc=0
    sha="$(git -C "${_PB_REPO_ROOT}" rev-parse --short=12 HEAD 2>/dev/null)" || rc=$?
    if [[ "${rc}" -ne 0 || -z "${sha}" ]]; then
        printf 'unknown\n'
        return 0
    fi
    printf '%s\n' "${sha}"
}

pb_init() {
    local process_name="${1:-}" budget_sec="${2:-0}" log_path="${3:-$(_pb_default_log)}"
    [[ -n "${process_name}" ]] || { _pb_die "pb_init requires <process_name>"; return 1; }
    [[ "${budget_sec}" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { _pb_die "invalid budget_sec: ${budget_sec}"; return 1; }
    _PB_PROCESS="${process_name}"
    _PB_BUDGET_MS="$(awk -v b="${budget_sec}" 'BEGIN { printf "%d", (b * 1000) + 0.5 }')"
    _PB_LOG_PATH="${log_path}"
    _PB_START_MS="$(_pb_now_ms)"
    _PB_DEFECT_ORIGIN=""
    _PB_RETRY_COUNT=0
    _PB_STAGE_START=()
    _PB_STAGE_MS=()
    _PB_STAGE_STATUS=()
    _PB_STAGE_ORDER=()
    _PB_SKIPPED_STAGES=()
    _PB_BLOCKED_STAGES=()
}

pb_stage_begin() {
    local stage_name="${1:-}"
    _pb_validate_name "${stage_name}" || return 1
    _PB_STAGE_START["${stage_name}"]="$(_pb_now_ms)"
}

pb_stage_end() {
    local stage_name="${1:-}" status="${2:-ok}" end_ms elapsed_ms
    _pb_validate_name "${stage_name}" || return 1
    [[ -n "${_PB_STAGE_START[${stage_name}]+x}" ]] || { _pb_die "pb_stage_end for unstarted stage: ${stage_name}"; return 1; }
    end_ms="$(_pb_now_ms)"
    elapsed_ms=$(( end_ms - _PB_STAGE_START["${stage_name}"] ))
    if (( elapsed_ms < 0 )); then elapsed_ms=0; fi
    unset "_PB_STAGE_START[${stage_name}]"
    _pb_store_stage "${stage_name}" "${elapsed_ms}" "${status}"
}

pb_record_stage_ms() {
    local stage_name="${1:-}" ms="${2:-}" status="${3:-ok}"
    _pb_validate_name "${stage_name}" || return 1
    [[ "${ms}" =~ ^[0-9]+$ ]] || { _pb_die "invalid stage ms (expected non-negative integer): ${ms}"; return 1; }
    _pb_store_stage "${stage_name}" "${ms}" "${status}"
}

pb_mark_skipped() {
    local stage_name="${1:-}"
    _pb_validate_name "${stage_name}" || return 1
    if ! _pb_array_contains "${stage_name}" "${_PB_SKIPPED_STAGES[@]}"; then
        _PB_SKIPPED_STAGES+=("${stage_name}")
    fi
}

pb_mark_blocked() {
    local stage_name="${1:-}" reason="${2:-}" entry
    _pb_validate_name "${stage_name}" || return 1
    entry="${stage_name}"
    [[ -n "${reason}" ]] && entry="${stage_name}:${reason}"
    if ! _pb_array_contains "${entry}" "${_PB_BLOCKED_STAGES[@]}"; then
        _PB_BLOCKED_STAGES+=("${entry}")
    fi
}

pb_set_defect_origin() {
    local origin="${1:-}"
    [[ -n "${origin}" ]] || { _pb_die "pb_set_defect_origin requires <origin>"; return 1; }
    _PB_DEFECT_ORIGIN="${origin}"
}

pb_inc_retry() {
    _PB_RETRY_COUNT=$(( _PB_RETRY_COUNT + 1 ))
}

pb_finish() {
    local verdict="${1:-}"
    [[ -n "${_PB_PROCESS}" ]] || { _pb_die "pb_finish called before pb_init"; return 1; }
    [[ -n "${verdict}" ]] || { _pb_die "pb_finish requires <verdict>"; return 1; }

    local end_ms total_ms over_budget="false" slowest_stage="none" slowest_ms=0 stage_sum=0 s ms
    end_ms="$(_pb_now_ms)"
    total_ms=$(( end_ms - _PB_START_MS ))
    if (( total_ms < 0 )); then total_ms=0; fi
    if (( _PB_BUDGET_MS > 0 && total_ms > _PB_BUDGET_MS )); then
        over_budget="true"
    fi
    if (( ${#_PB_STAGE_ORDER[@]} > 0 )); then
        for s in "${_PB_STAGE_ORDER[@]}"; do
            ms="${_PB_STAGE_MS[${s}]}"
            stage_sum=$(( stage_sum + ms ))
            if [[ "${slowest_stage}" == "none" ]] || (( ms > slowest_ms )); then
                slowest_stage="${s}"
                slowest_ms="${ms}"
            fi
        done
    fi

    local denom="${total_ms}" slowest_pct ts_utc git_sha stages_json="{}" skipped_json blocked_json json_line
    if (( stage_sum > denom )); then denom="${stage_sum}"; fi
    slowest_pct="$(awk -v s="${slowest_ms}" -v d="${denom}" 'BEGIN { printf "%.1f", (d > 0 ? s * 100.0 / d : 0) }')"
    ts_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    git_sha="$(_pb_git_sha)"
    if (( ${#_PB_STAGE_ORDER[@]} > 0 )); then
        stages_json="$(
            for s in "${_PB_STAGE_ORDER[@]}"; do
                printf '%s\t%s\t%s\n' "${s}" "${_PB_STAGE_MS[${s}]}" "${_PB_STAGE_STATUS[${s}]}"
            done | jq -Rsc 'split("\n") | map(select(length > 0) | split("\t")) | map({key: .[0], value: {ms: (.[1] | tonumber), status: .[2]}}) | from_entries'
        )"
    fi
    skipped_json="$(_pb_json_str_array "${_PB_SKIPPED_STAGES[@]}")"
    blocked_json="$(_pb_json_str_array "${_PB_BLOCKED_STAGES[@]}")"

    json_line="$(
        jq -cn \
            --arg ts_utc "${ts_utc}" --arg process "${_PB_PROCESS}" --arg verdict "${verdict}" \
            --argjson total_ms "${total_ms}" --argjson budget_ms "${_PB_BUDGET_MS}" \
            --argjson over_budget "${over_budget}" --arg slowest_stage "${slowest_stage}" \
            --argjson slowest_ms "${slowest_ms}" --argjson slowest_pct "${slowest_pct}" \
            --arg git_sha "${git_sha}" --argjson skipped_stages "${skipped_json}" \
            --argjson blocked_stages "${blocked_json}" --arg defect_origin "${_PB_DEFECT_ORIGIN}" \
            --argjson retry_count "${_PB_RETRY_COUNT}" --argjson stages "${stages_json}" \
            '{ts_utc:$ts_utc,process:$process,verdict:$verdict,total_ms:$total_ms,budget_ms:$budget_ms,over_budget:$over_budget,slowest_stage:$slowest_stage,slowest_ms:$slowest_ms,slowest_pct:$slowest_pct,git_sha:$git_sha,skipped_stages:$skipped_stages,blocked_stages:$blocked_stages,defect_origin:$defect_origin,retry_count:$retry_count,stages:$stages}'
    )"

    local total_sec budget_sec sec pct
    total_sec="$(awk -v m="${total_ms}" 'BEGIN { printf "%.3f", m / 1000.0 }')"
    budget_sec="$(awk -v m="${_PB_BUDGET_MS}" 'BEGIN { printf "%.3f", m / 1000.0 }')"
    printf '[process_bench] process=%s verdict=%s total=%dms (%ss) budget=%dms (%ss) over_budget=%s retries=%d\n' \
        "${_PB_PROCESS}" "${verdict}" "${total_ms}" "${total_sec}" "${_PB_BUDGET_MS}" "${budget_sec}" "${over_budget}" "${_PB_RETRY_COUNT}"
    if (( ${#_PB_STAGE_ORDER[@]} > 0 )); then
        printf '  %-24s %10s %9s %7s  %s\n' "STAGE" "MS" "SEC" "PCT" "STATUS"
        for s in "${_PB_STAGE_ORDER[@]}"; do
            ms="${_PB_STAGE_MS[${s}]}"
            sec="$(awk -v m="${ms}" 'BEGIN { printf "%.3f", m / 1000.0 }')"
            pct="$(awk -v m="${ms}" -v d="${denom}" 'BEGIN { printf "%.1f%%", (d > 0 ? m * 100.0 / d : 0) }')"
            printf '  %-24s %10d %9s %7s  %s\n' "${s}" "${ms}" "${sec}" "${pct}" "${_PB_STAGE_STATUS[${s}]}"
        done
    fi
    printf '  bottleneck: slowest=%s (%dms, %s%%) git_sha=%s\n' \
        "${slowest_stage}" "${slowest_ms}" "${slowest_pct}" "${git_sha}"
    if (( ${#_PB_SKIPPED_STAGES[@]} > 0 )); then
        printf '  skipped: %s\n' "$(IFS=,; printf '%s' "${_PB_SKIPPED_STAGES[*]}")"
    fi
    if (( ${#_PB_BLOCKED_STAGES[@]} > 0 )); then
        printf '  blocked: %s\n' "$(IFS=,; printf '%s' "${_PB_BLOCKED_STAGES[*]}")"
    fi
    if [[ -n "${_PB_DEFECT_ORIGIN}" ]]; then
        printf '  defect_origin: %s\n' "${_PB_DEFECT_ORIGIN}"
    fi

    if [[ "${ESV_PROCESS_BENCH_DISABLE:-0}" != "1" ]]; then
        mkdir -p "$(dirname "${_PB_LOG_PATH}")"
        if command -v flock >/dev/null 2>&1; then
            (
                flock -x 9
                printf '%s\n' "${json_line}" >&9
            ) 9>>"${_PB_LOG_PATH}"
        else
            printf '%s\n' "${json_line}" >> "${_PB_LOG_PATH}"
        fi
    fi
}

_pb_print_top_counts() {
    local log_path="$1" title="$2" col="$3" jq_expr="$4" out
    out="$(jq -sr "${jq_expr} | group_by(.) | map({k: .[0], c: length}) | sort_by(-.c, .k)[] | [.k, .c] | @tsv" "${log_path}")"
    printf '\n%s\n' "${title}"
    if [[ -n "${out}" ]]; then
        printf '%-32s %6s\n' "${col}" "HITS"
        printf '%s\n' "${out}" | awk -F'\t' '{ printf "%-32s %6d\n", $1, $2 }'
    else
        printf '  (none)\n'
    fi
}

_pb_summary() {
    local log_path="${1:-$(_pb_default_log)}"
    [[ -f "${log_path}" && -s "${log_path}" ]] || { _pb_die "log file missing or empty: ${log_path}"; return 1; }
    [[ "$(jq -s 'length' "${log_path}")" -gt 0 ]] || { _pb_die "log file has no JSON entries: ${log_path}"; return 1; }

    printf 'Process Summary (%s)\n' "${log_path}"
    printf '%-24s %6s %10s %10s %10s %10s %12s %8s\n' "PROCESS" "RUNS" "AVG_MS" "P50_MS" "P95_MS" "MAX_MS" "OVER_BUDGET" "RETRIES"
    jq -sr '
        def pctl($p): sort as $s | ($s | length) as $n | (((($n * $p) / 100) | ceil) - 1) as $i | $s[if $i < 0 then 0 else $i end];
        group_by(.process)[] | (map(.total_ms)) as $ts |
        [.[0].process, length, (($ts | add / length) | round), ($ts | pctl(50)), ($ts | pctl(95)), ($ts | max), (map(select(.over_budget == true)) | length), (map(.retry_count // 0) | add)] | @tsv
    ' "${log_path}" | awk -F'\t' '{ printf "%-24s %6d %10d %10d %10d %10d %12d %8d\n", $1, $2, $3, $4, $5, $6, $7, $8 }'

    printf '\nTop Bottleneck Stages\n'
    printf '%-24s %6s %12s %10s %10s\n' "STAGE" "HITS" "TOTAL_MS" "AVG_MS" "MAX_MS"
    jq -sr '
        map(select(.slowest_stage != null and .slowest_stage != "none")) | group_by(.slowest_stage) |
        map({stage: .[0].slowest_stage, hits: length, total_ms: (map(.slowest_ms) | add), avg_ms: ((map(.slowest_ms) | add / length) | round), max_ms: (map(.slowest_ms) | max)}) |
        sort_by(-.hits, -.total_ms)[] | [.stage, .hits, .total_ms, .avg_ms, .max_ms] | @tsv
    ' "${log_path}" | awk -F'\t' '{ printf "%-24s %6d %12d %10d %10d\n", $1, $2, $3, $4, $5 }'

    _pb_print_top_counts "${log_path}" "Top Defect Origins" "DEFECT_ORIGIN" 'map(.defect_origin // "") | map(select(length > 0))'
    _pb_print_top_counts "${log_path}" "Top Blocked Stages" "BLOCKED_STAGE" '[.[] | (.blocked_stages // [])[]]'
    _pb_print_top_counts "${log_path}" "Top Skipped Stages" "SKIPPED_STAGE" '[.[] | (.skipped_stages // [])[]]'
}

_pb_hint_for_stage() {
    case "$1" in
        *gpu_contracts*|*compliance*|*static*) printf '%s\n' "parallelize independent checks via esv_max_cpu_jobs (< 50% host CPU) or single-pass awk" ;;
        *build*|*compile*|*cuda*|*link*|*nvcc*) printf '%s\n' "verify ccache hit rate, esv_make_jobs (< 50% host CPU), ld.lld, and nvcc --threads" ;;
        *test*|*verify*|*e2e*) printf '%s\n' "shard independent tests in parallel and reuse cached fixtures" ;;
        *scorecard*|*scan*|*lint*) printf '%s\n' "merge multi-pass scans into single-pass awk" ;;
        *) printf 'profile sub-steps in %s and parallelize or cache the hot path\n' "$1" ;;
    esac
}
_pb_retro() {
    local log_path="${1:-$(_pb_default_log)}" reg_out con_out total_runs skipped_runs skp_pct cp cs cm cpct
    [[ -f "${log_path}" && -s "${log_path}" ]] || { _pb_die "log file missing or empty: ${log_path}"; return 1; }
    [[ "$(jq -s 'length' "${log_path}")" -gt 0 ]] || { _pb_die "log file has no JSON entries: ${log_path}"; return 1; }
    printf 'Process Retro (%s)\n\nBefore vs After Improvement\n' "${log_path}"
    printf '%-24s %5s %10s %10s %10s %8s %s\n' "PROCESS" "RUNS" "FIRST_MS" "LATEST_MS" "DELTA_PCT" "VERDICT" "STATUS"
    jq -sr '
        def med: sort as $s | ($s | length) as $n | if ($n % 2) == 1 then $s[($n - 1) / 2] else ($s[$n / 2 - 1] + $s[$n / 2]) / 2.0 end;
        group_by(.process)[] | (.[0].total_ms) as $first | (.[-1].total_ms) as $last | length as $n
        | (if $first > 0 then ((($last - $first) * 1000.0 / $first) | round / 10.0) else 0 end) as $dpct
        | (if $n >= 3 then (.[:-1] | map(.total_ms) | med) else 0 end) as $medp
        | (if ($n >= 3 and $medp > 0 and $last > (1.25 * $medp)) then "REGRESSION" elif (.[-1].over_budget == true) then "OVER_BUDGET" elif $dpct < 0 then "FASTER" else "STEADY" end) as $st
        | [.[0].process, $n, $first, $last, $dpct, .[-1].verdict, $st] | @tsv
    ' "${log_path}" | awk -F'\t' '{ printf "%-24s %5d %10d %10d %9.1f%% %8s %s\n", $1, $2, $3, $4, $5, $6, $7 }'
    printf '\nRegressions & Over-Budget\n'
    reg_out="$(jq -sr '
        def med: sort as $s | ($s | length) as $n | if ($n % 2) == 1 then $s[($n - 1) / 2] else ($s[$n / 2 - 1] + $s[$n / 2]) / 2.0 end;
        group_by(.process)[] | length as $n | .[-1] as $last | (if $n >= 3 then (.[:-1] | map(.total_ms) | med) else 0 end) as $medp
        | select(($n >= 3 and $medp > 0 and $last.total_ms > (1.25 * $medp)) or ($last.over_budget == true))
        | [(if ($n >= 3 and $medp > 0 and $last.total_ms > (1.25 * $medp)) then "REGRESSION" else "OVER_BUDGET" end), $last.process, $last.total_ms, ($medp | round), $last.budget_ms, ($last.slowest_stage // "none")] | @tsv
    ' "${log_path}")"
    if [[ -n "${reg_out}" ]]; then
        printf '%s\n' "${reg_out}" | awk -F'\t' '{ printf "  [%s] process=%s latest_ms=%s median_prev_ms=%s budget_ms=%s slowest_stage=%s\n", $1, $2, $3, $4, $5, $6 }'
    else
        printf '  (none)\n'
    fi
    printf '\nConstraint Stages (>=40%% of latest total)\n'
    con_out="$(jq -sr '
        group_by(.process)[] | .[-1]
        | (if (.slowest_pct | type) == "number" and .slowest_pct > 0 then .slowest_pct elif (.slowest_ms | type) == "number" and .total_ms > 0 then ((.slowest_ms * 1000.0 / .total_ms) | round / 10.0) else 0 end) as $pct
        | select((.slowest_stage // "none") != "none" and $pct >= 40.0) | [.process, .slowest_stage, .slowest_ms, $pct] | @tsv
    ' "${log_path}")"
    if [[ -n "${con_out}" ]]; then
        while IFS=$'\t' read -r cp cs cm cpct; do
            [[ -n "${cp}" ]] || continue
            printf '  process=%s stage=%s (%sms, %s%%) hint=%s\n' "${cp}" "${cs}" "${cm}" "${cpct}" "$(_pb_hint_for_stage "${cs}")"
        done <<< "${con_out}"
    else
        printf '  (none)\n'
    fi
    total_runs="$(jq -s 'length' "${log_path}")"
    skipped_runs="$(jq -s 'map(select((.skipped_stages // []) | length > 0)) | length' "${log_path}")"
    skp_pct="$(awk -v s="${skipped_runs}" -v t="${total_runs}" 'BEGIN { printf "%.1f", (t > 0 ? s * 100.0 / t : 0) }')"
    printf '\nFlow & Shortcut Signals (shortcut_rate=%s%% [%d/%d runs])\n' "${skp_pct}" "${skipped_runs}" "${total_runs}"
    _pb_print_top_counts "${log_path}" "Top Defect Origins" "DEFECT_ORIGIN" 'map(.defect_origin // "") | map(select(length > 0))'
    _pb_print_top_counts "${log_path}" "Top Blocked Stages" "BLOCKED_STAGE" '[.[] | (.blocked_stages // [])[]]'
    _pb_print_top_counts "${log_path}" "Top Skipped Stages" "SKIPPED_STAGE" '[.[] | (.skipped_stages // [])[]]'
}

_pb_run() {
    local proc_name="${1:-}" budget_sec="${2:-}" origin_on_fail="" stage_name rc=0 had_e=0
    shift 2 2>/dev/null || { _pb_die "usage: --run <process_name> <budget_sec> [--origin-on-fail <name>] -- <cmd...>"; return 2; }
    while (( $# > 0 )); do
        case "$1" in
            --origin-on-fail)
                [[ $# -ge 2 && -n "${2}" ]] || { _pb_die "--origin-on-fail requires <name>"; return 2; }
                origin_on_fail="$2"
                shift 2 ;;
            --)
                shift
                break ;;
            *)
                _pb_die "unexpected argument before --: $1"
                return 2 ;;
        esac
    done
    (( $# > 0 )) || { _pb_die "--run requires -- <cmd...>"; return 2; }
    stage_name="${proc_name}"
    [[ "${stage_name}" =~ ^[A-Za-z0-9_-]+$ ]] || stage_name="command"
    pb_init "${proc_name}" "${budget_sec}"
    pb_stage_begin "${stage_name}"
    [[ $- == *e* ]] && had_e=1
    set +e
    ( trap - ERR; "$@" )
    rc=$?
    if (( rc == 0 )); then
        pb_stage_end "${stage_name}" "ok"
        pb_finish "GREEN"
    else
        pb_stage_end "${stage_name}" "fail"
        pb_set_defect_origin "${origin_on_fail:-${proc_name}}"
        pb_finish "RED"
    fi
    (( had_e )) && set -e
    return "${rc}"
}

_pb_expect_fail() {
    local label="$1"
    shift
    if ( trap - ERR; "$@" ) >/dev/null 2>&1; then
        printf 'SELF-TEST FAIL [expected non-zero]: %s\n' "${label}" >&2
        return 1
    fi
    printf 'PASS [sabotage]: %s\n' "${label}"
}

_pb_self_test() {
    _PB_SELF_TEST_TMP="$(mktemp -d)"
    trap 'rm -rf "${_PB_SELF_TEST_TMP}"' EXIT
    local log_path="${_PB_SELF_TEST_TMP}/bench.jsonl" dis_path="${_PB_SELF_TEST_TMP}/disabled.jsonl" sum_out

    pb_init "alpha" 1 "${log_path}"
    pb_stage_begin "prep"
    pb_stage_end "prep" "ok"
    pb_record_stage_ms "compile" 1200 "ok"
    pb_record_stage_ms "link" 250 "ok"
    pb_mark_skipped "plateau"
    pb_mark_skipped "plateau"
    pb_mark_blocked "deploy" "gpu_busy"
    pb_set_defect_origin "compliance_gate"
    pb_inc_retry
    pb_inc_retry
    _PB_START_MS=$(( _PB_START_MS - 2500 ))
    pb_finish "RED" >/dev/null
    jq -e '.process == "alpha" and .verdict == "RED" and .budget_ms == 1000 and .over_budget == true and .slowest_stage == "compile" and .slowest_ms == 1200 and .stages.compile.ms == 1200 and .stages.link.ms == 250 and (.stages.prep.ms | type == "number") and .skipped_stages == ["plateau"] and .blocked_stages == ["deploy:gpu_busy"] and .defect_origin == "compliance_gate" and .retry_count == 2' "${log_path}" >/dev/null
    printf 'PASS [pos-1]: extended jsonl emit, dedup skipped, blocked, defect_origin, retry_count\n'

    pb_init "alpha" 30 "${log_path}"
    pb_record_stage_ms "compile" 800 "ok"
    pb_mark_skipped "build"
    pb_inc_retry
    pb_finish "GREEN" >/dev/null
    pb_init "beta" 5 "${log_path}"
    pb_record_stage_ms "verify" 300 "warn"
    pb_finish "PASS" >/dev/null
    sum_out="$(_pb_summary "${log_path}")"
    printf '%s\n' "${sum_out}" | awk '$1=="alpha" && $2==2 && $7==1 && $8==3 { f=1 } END { exit !f }'
    printf '%s\n' "${sum_out}" | awk '$1=="compile" && $2==2 { f=1 } END { exit !f }'
    printf '%s\n' "${sum_out}" | awk '$1=="compliance_gate" && $2==1 { f=1 } END { exit !f }'
    printf '%s\n' "${sum_out}" | awk '$1=="deploy:gpu_busy" && $2==1 { f=1 } END { exit !f }'
    printf '%s\n' "${sum_out}" | awk '$1=="plateau" && $2==1 { f=1 } END { exit !f }'
    printf 'PASS [pos-2]: --summary stats, retries, defect_origin, blocked, skipped\n'

    pb_init "gamma" 0 "${dis_path}"
    pb_record_stage_ms "noop" 10 "ok"
    ESV_PROCESS_BENCH_DISABLE=1 pb_finish "GREEN" >/dev/null
    [[ ! -e "${dis_path}" ]] || { _pb_die "ESV_PROCESS_BENCH_DISABLE=1 still wrote ${dis_path}"; return 1; }
    printf 'PASS [pos-3]: ESV_PROCESS_BENCH_DISABLE=1 suppresses write\n'

    local run_log="${_PB_SELF_TEST_TMP}/run.jsonl" run_rc=0 retro_out=""
    ESV_PROCESS_BENCH_LOG="${run_log}" _pb_run "demo_ok" 5 -- true >/dev/null
    jq -e '.process == "demo_ok" and .verdict == "GREEN" and .defect_origin == ""' "${run_log}" >/dev/null
    set +e
    ESV_PROCESS_BENCH_LOG="${run_log}" _pb_run "demo_fail" 5 --origin-on-fail "unit_x" -- bash -c 'exit 17' >/dev/null
    run_rc=$?
    set -e
    [[ "${run_rc}" -eq 17 ]] || { _pb_die "--run lost exit code (got ${run_rc})"; return 1; }
    jq -se '.[1].process == "demo_fail" and .[1].verdict == "RED" and .[1].defect_origin == "unit_x"' "${run_log}" >/dev/null
    printf 'PASS [pos-4]: --run logs GREEN/RED, defect_origin, and preserves exact exit code\n'

    cat > "${_PB_SELF_TEST_TMP}/retro.jsonl" <<'EOF'
{"ts_utc":"2026-12-20T12:00:00Z","process":"check_compliance","verdict":"GREEN","total_ms":10000,"budget_ms":60000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":6000,"slowest_pct":60.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
{"ts_utc":"2026-12-20T12:01:00Z","process":"check_compliance","verdict":"GREEN","total_ms":10000,"budget_ms":60000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":6000,"slowest_pct":60.0,"git_sha":"abcdef012345","skipped_stages":["plateau"],"blocked_stages":[],"defect_origin":"","retry_count":0,"stages":{}}
{"ts_utc":"2026-12-20T12:02:00Z","process":"check_compliance","verdict":"GREEN","total_ms":15000,"budget_ms":60000,"over_budget":false,"slowest_stage":"gpu_contracts_gate","slowest_ms":9000,"slowest_pct":60.0,"git_sha":"abcdef012345","skipped_stages":[],"blocked_stages":["deploy:busy"],"defect_origin":"lint_gate","retry_count":0,"stages":{}}
EOF
    retro_out="$(_pb_retro "${_PB_SELF_TEST_TMP}/retro.jsonl")"
    [[ "${retro_out}" == *"REGRESSION"* && "${retro_out}" == *"gpu_contracts_gate"* && "${retro_out}" == *"shortcut_rate=33.3%"* ]] || { _pb_die "--retro missing expected diagnostics"; return 1; }
    printf 'PASS [pos-5]: --retro flags regression, constraint hint, and shortcut_rate\n'

    _pb_expect_fail "pb_stage_end unknown stage" pb_stage_end "never_begun"
    _pb_expect_fail "--summary missing log" _pb_summary "${_PB_SELF_TEST_TMP}/missing.jsonl"
    _pb_expect_fail "--retro missing log" _pb_retro "${_PB_SELF_TEST_TMP}/missing.jsonl"
    _pb_expect_fail "--run missing command" _pb_run "p" 5 --
    _pb_expect_fail "pb_record_stage_ms negative" pb_record_stage_ms "bad" "-5"
    _pb_expect_fail "pb_record_stage_ms non-integer" pb_record_stage_ms "bad" "abc"
    _pb_expect_fail "pb_mark_skipped invalid name" pb_mark_skipped "bad stage!"
    _pb_expect_fail "pb_mark_blocked invalid name" pb_mark_blocked "bad stage!" "why"
    _pb_expect_fail "pb_set_defect_origin empty" pb_set_defect_origin ""

    local cw_dir="${_PB_SELF_TEST_TMP}/cw_objs"
    local cw_json="${_PB_SELF_TEST_TMP}/compile_weights.json"
    mkdir -p "${cw_dir}/gemv" "${cw_dir}/kv"
    printf 'kernels/cuda/gemv/a.cu\t1200\n' > "${cw_dir}/gemv/a.compile_ms"
    printf 'kernels/cuda/kv/b.cu\t450\n' > "${cw_dir}/kv/b.compile_ms"
    _pb_merge_compile_weights "${cw_json}" "${cw_dir}"
    printf 'kernels/cuda/gemv/a.cu\t1800\n' > "${cw_dir}/gemv/a.compile_ms"
    _pb_merge_compile_weights "${cw_json}" "${cw_dir}"
    local cw_sum=""
    cw_sum="$(_pb_compile_weights_summary "${cw_json}")"
    [[ "${cw_sum}" == *"count=2"* && "${cw_sum}" == *"total_ms=2250"* && "${cw_sum}" == *"kernels/cuda/gemv/a.cu: 1800ms"* ]] || { _pb_die "compile_weights merge/summary mismatch: ${cw_sum}"; return 1; }
    printf 'PASS [pos-6]: --merge-compile-weights merges sidecars atomically and summarizes LPT order\n'
    printf 'SELF-TEST GREEN\n'
}

_pb_merge_compile_weights() {
    local out_json="${1:-}"
    local obj_dir="${2:-}"
    [[ -n "${out_json}" && -n "${obj_dir}" ]] || { _pb_die "usage: --merge-compile-weights <out_json> <obj_dir>"; return 2; }
    command -v jq >/dev/null 2>&1 || { _pb_die "jq required for --merge-compile-weights"; return 1; }
    mkdir -p "$(dirname "${out_json}")"
    local tmp_tsv="" tmp_json=""
    tmp_tsv="$(mktemp "${out_json}.tsv.XXXXXX")"
    tmp_json="$(mktemp "${out_json}.tmp.XXXXXX")"
    if [[ -s "${out_json}" ]]; then
        jq -r '.weights // {} | to_entries[] | "\(.key)\t\(.value)"' "${out_json}" > "${tmp_tsv}"
    fi
    if [[ -d "${obj_dir}" ]]; then
        local -a sidecars=()
        mapfile -d '' -t sidecars < <(find "${obj_dir}" -type f -name '*.compile_ms' -print0 | LC_ALL=C sort -z)
        local sc=""
        for sc in "${sidecars[@]}"; do
            cat "${sc}" >> "${tmp_tsv}"
        done
    fi
    if [[ ! -s "${tmp_tsv}" ]]; then
        printf '{"schema":"esv-compile-weights","version":1,"weights":{}}\n' > "${tmp_json}"
    else
        awk -F'\t' '
            NF >= 2 && $1 != "" && $2 ~ /^[0-9]+$/ {
                w[$1] = $2 + 0
            }
            END {
                for (k in w) printf "%s\t%d\n", k, w[k]
            }
        ' "${tmp_tsv}" | LC_ALL=C sort -k2,2nr -k1,1 | jq -R -s '
            {
                schema: "esv-compile-weights",
                version: 1,
                weights: (
                    split("\n")
                    | map(select(length > 0) | split("\t"))
                    | map({key: .[0], value: (.[1] | tonumber)})
                    | from_entries
                )
            }
        ' > "${tmp_json}"
    fi
    rm -f "${tmp_tsv}"
    mv -Tf "${tmp_json}" "${out_json}"
}

_pb_compile_weights_summary() {
    local json_path="${1:-build/compile_weights.json}"
    [[ -f "${json_path}" ]] || { _pb_die "missing compile weights file: ${json_path}"; return 1; }
    command -v jq >/dev/null 2>&1 || { _pb_die "jq required for --compile-weights-summary"; return 1; }
    jq -r '
        (.weights // {}) as $w
        | ($w | to_entries | sort_by(-.value, .key)) as $e
        | "COMPILE_WEIGHTS count=\($e | length) total_ms=\($e | map(.value) | add // 0)\n"
          + ($e[:10] | map("  \(.key): \(.value)ms") | join("\n"))
    ' "${json_path}"
}

_pb_cli() {
    case "${1:-}" in
        --summary) _pb_summary "${2:-}" ;;
        --retro) _pb_retro "${2:-}" ;;
        --merge-compile-weights) _pb_merge_compile_weights "${2:-}" "${3:-}" ;;
        --compile-weights-summary) _pb_compile_weights_summary "${2:-}" ;;
        --self-test) _pb_self_test ;;
        -h|--help) printf 'Usage: %s [--summary [log_path] | --retro [log_path] | --merge-compile-weights <out_json> <obj_dir> | --compile-weights-summary [json_path] | --run <name> <budget_sec> [--origin-on-fail <name>] -- <cmd...> | --self-test]\n' "${0}" ;;
        *) _pb_die "unknown argument: ${1:-}" || return 2 ;;
    esac
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail
    trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR
    if [[ "${1:-}" == "--run" ]]; then
        shift
        set +e
        _pb_run "$@"
        exit $?
    fi
    _pb_cli "$@"
fi
