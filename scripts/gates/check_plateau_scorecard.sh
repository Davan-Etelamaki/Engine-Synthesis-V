#!/usr/bin/env bash
# Scope: Rule 28 plateau scorecard validator — enforces >= 2 full-scale
# (width >= 512 && height >= 512; sdxl >= 1024x1024; steps >= 4) measured rounds
# per required architecture, zero latency regressions (last <= prev * 1.02 ALWAYS),
# < 2.0% improvement delta between last two rounds OR roofline_pct in [70.0, 100.0],
# strict numeric parity_failures == 0, non-empty gpu_arch, explicit per-round git_sha
# (no fallback to top-level git_sha), explicit peak TFLOPS (no hardcoded default),
# verified roofline_pct matching achieved_tflops / (roofline_tflops_bound || peak_tflops),
# matching (width, height, steps, gpu_arch, git_sha) across the final 2 rounds,
# max_rel_l2 <= 0.02, and finite non-negative max_abs <= 0.25.
# Pure bash/jq/awk (zero dynamic scripting interpreters).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

CPS_TMP_PATHS=()
cps_register_tmp() {
    if [[ -n "${1:-}" ]]; then
        CPS_TMP_PATHS+=("$1")
    fi
}
cps_cleanup_tmp() {
    local rc=$?
    if [[ ${#CPS_TMP_PATHS[@]} -eq 0 ]]; then
        return "${rc}"
    fi
    local p
    for p in "${CPS_TMP_PATHS[@]}"; do
        if [[ -n "${p}" && -e "${p}" ]]; then
            rm -rf "${p}"
        fi
    done
    return "${rc}"
}
trap 'cps_cleanup_tmp' EXIT

REQUIRED_ARCHES=(
    qwen_image_21
    qwen_image_v1
    flux3_klein
    flux1
    flux2
    sd35
    sdxl
    sd15
)

cps_usage() {
    cat <<'EOF'
Usage: check_plateau_scorecard.sh (--scorecard <path> | --self-test)

Options:
  --scorecard <path>   Path to JSON plateau scorecard
  --self-test          Run positive-control + sabotaged negative-control proofs
  -h, --help           Show this help
EOF
}

validate_scorecard() {
    local path="$1"
    if [[ ! -f "${path}" ]]; then
        echo "  [FAIL] missing scorecard file: ${path}" >&2
        return 1
    fi
    if ! jq -e 'type == "object" and (.architectures | type == "object")' "${path}" >/dev/null 2>&1; then
        echo "  [FAIL] invalid scorecard JSON or missing .architectures object: ${path}" >&2
        return 1
    fi

    local fails=0
    local top_pf_err
    top_pf_err="$(jq -r '
        if (has("parity_failures") | not) then
            "missing top-level parity_failures"
        elif (.parity_failures | type) != "number" then
            "top-level parity_failures must be a number, got \(.parity_failures | type)"
        elif .parity_failures != 0 then
            "top-level parity_failures=\(.parity_failures) != 0"
        else
            "OK"
        end
    ' "${path}")"
    if [[ "${top_pf_err}" != "OK" ]]; then
        echo "  [FAIL] ${top_pf_err}" >&2
        fails=$((fails + 1))
    fi

    local top_arch_val top_sha_val
    top_arch_val="$(jq -r 'if has("gpu_arch") and (.gpu_arch | type) == "string" then .gpu_arch else "" end' "${path}")"
    top_sha_val="$(jq -r 'if has("git_sha") and (.git_sha | type) == "string" then .git_sha else "" end' "${path}")"
    if [[ -z "${top_arch_val}" ]]; then
        if ! jq -e 'all(.architectures[]?.rounds[]?; (.gpu_arch | type) == "string" and (.gpu_arch | length) > 0)' "${path}" >/dev/null 2>&1; then
            echo "  [FAIL] missing top-level .gpu_arch (and not present on every round)" >&2
            fails=$((fails + 1))
        fi
    fi
    if [[ -n "${top_sha_val}" && ! "${top_sha_val}" =~ ^[0-9a-fA-F]{7,64}$ ]]; then
        echo "  [FAIL] invalid top-level .git_sha='${top_sha_val}' (expected 7-64 hex chars)" >&2
        fails=$((fails + 1))
    fi

    local arch
    for arch in "${REQUIRED_ARCHES[@]}"; do
        local arch_err
        arch_err="$(jq -r --arg arch "${arch}" '
            def is_num: (type == "number") and (isnan | not) and (isinfinite | not);
            def is_pos_int: is_num and (. > 0) and (floor == .);
            def is_pos_num: is_num and (. > 0);
            def eff_arch($root; $r):
                if ($r | has("gpu_arch")) and ($r.gpu_arch | type) == "string" and ($r.gpu_arch | length) > 0 then $r.gpu_arch
                elif ($root | has("gpu_arch")) and ($root.gpu_arch | type) == "string" and ($root.gpu_arch | length) > 0 then $root.gpu_arch
                else "" end;
            def round_sha($r):
                if ($r | has("git_sha")) and ($r.git_sha | type) == "string" and ($r.git_sha | length) > 0 then $r.git_sha
                else "" end;
            def eff_peak($root; $r):
                if ($r | has("peak_tflops")) and ($r.peak_tflops | is_pos_num) then $r.peak_tflops
                elif ($r | has("peak_tflops_bf16")) and ($r.peak_tflops_bf16 | is_pos_num) then $r.peak_tflops_bf16
                elif ($root | has("peak_tflops_bf16")) and ($root.peak_tflops_bf16 | is_pos_num) then $root.peak_tflops_bf16
                elif ($root | has("peak_tflops")) and ($root.peak_tflops | is_pos_num) then $root.peak_tflops
                else null end;
            . as $root
            | if (.architectures | has($arch)) | not then
                "missing architecture entry"
              else
                .architectures[$arch] as $a
                | if ($a | type) != "object" then
                    "architecture entry is not an object"
                  elif ($a.rounds | type) != "array" then
                    "missing .rounds array"
                  elif ($a.rounds | length) < 2 then
                    "rounds_count=\($a.rounds | length) < 2"
                  elif ($a | has("parity_failures")) and ((($a.parity_failures | type) != "number") or ($a.parity_failures != 0)) then
                    "parity_failures=\($a.parity_failures) (type=\($a.parity_failures | type)) != numeric 0"
                  else
                    ([range(0; ($a.rounds | length)) as $i
                      | $a.rounds[$i] as $r
                      | (eff_peak($root; $r)) as $peak
                      | (if ($r | has("roofline_tflops_bound")) then $r.roofline_tflops_bound else null end) as $rbound
                      | if ($r | type) != "object" then
                          "round[\($i)] is not an object"
                        elif ($r.width | is_pos_int | not) or ($r.height | is_pos_int | not) then
                          "round[\($i)] missing positive integer width/height"
                        elif ($arch == "sdxl") and ($r.width < 1024 or $r.height < 1024) then
                          "round[\($i)] sub-native sdxl resolution \($r.width)x\($r.height) (< 1024x1024)"
                        elif $r.width < 512 or $r.height < 512 then
                          "round[\($i)] toy resolution \($r.width)x\($r.height) (< 512x512)"
                        elif ($r.steps | is_pos_int | not) then
                          "round[\($i)] missing positive integer steps"
                        elif $r.steps < 4 then
                          "round[\($i)] toy steps=\($r.steps) (< 4)"
                        elif ($r.latency_ms | is_num | not) or $r.latency_ms <= 0 then
                          "round[\($i)] invalid latency_ms"
                        elif ($peak == null) then
                          "round[\($i)] missing positive peak_tflops/peak_tflops_bf16"
                        elif ($r | has("achieved_tflops") | not) or ($r.achieved_tflops | is_pos_num | not) then
                          "round[\($i)] missing or invalid achieved_tflops"
                        elif $r.achieved_tflops > ($peak * 1.01) then
                          "round[\($i)] achieved_tflops=\($r.achieved_tflops) exceeds peak_tflops=\($peak)"
                        elif ($r | has("roofline_pct") | not) or ($r.roofline_pct | is_num | not) or $r.roofline_pct < 0 or $r.roofline_pct > 100.0 then
                          "round[\($i)] roofline_pct=\($r.roofline_pct) out of [0, 100.0]"
                        elif ($rbound != null) and (($rbound | is_pos_num | not) or $rbound > ($peak * 1.01)) then
                          "round[\($i)] invalid roofline_tflops_bound=\($rbound) for peak_tflops=\($peak)"
                        elif (((($r.achieved_tflops / (if $rbound != null then $rbound else $peak end)) * 100.0) - $r.roofline_pct) | fabs) > 1.0 then
                          "round[\($i)] roofline_pct=\($r.roofline_pct) mismatches achieved/denom=\(((($r.achieved_tflops / (if $rbound != null then $rbound else $peak end)) * 100.0 * 100) | round) / 100)"
                        elif ($r.max_rel_l2 | is_num | not) or $r.max_rel_l2 < 0 then
                          "round[\($i)] invalid max_rel_l2"
                        elif $r.max_rel_l2 > 0.02 then
                          "round[\($i)] max_rel_l2=\($r.max_rel_l2) > 0.02"
                        elif ($r | has("max_abs") | not) or ($r.max_abs | is_num | not) or $r.max_abs < 0 then
                          "round[\($i)] missing or invalid max_abs"
                        elif $r.max_abs > 0.25 then
                          "round[\($i)] max_abs=\($r.max_abs) > 0.25"
                        elif (eff_arch($root; $r) | length) == 0 then
                          "round[\($i)] missing non-empty gpu_arch"
                        elif (round_sha($r) | length) == 0 then
                          "round[\($i)] missing per-round git_sha (fallback to top-level git_sha forbidden)"
                        elif (round_sha($r) | test("^[0-9a-fA-F]{7,64}$") | not) then
                          "round[\($i)] invalid git_sha=\(round_sha($r))"
                        else empty end] | join("; ")) as $r_errs
                    | if ($r_errs | length) > 0 then
                        $r_errs
                      else
                        $a.rounds[-2] as $prev
                        | $a.rounds[-1] as $last
                        | eff_arch($root; $prev) as $p_arch
                        | eff_arch($root; $last) as $l_arch
                        | round_sha($prev) as $p_sha
                        | round_sha($last) as $l_sha
                        | (if ($root | has("git_sha")) and ($root.git_sha | type) == "string" then $root.git_sha else "" end) as $root_sha
                        | if ($prev.width != $last.width) or ($prev.height != $last.height) then
                            "mismatched dims across final 2 rounds: \($prev.width)x\($prev.height) vs \($last.width)x\($last.height)"
                          elif $prev.steps != $last.steps then
                            "mismatched steps across final 2 rounds: \($prev.steps) vs \($last.steps)"
                          elif $p_arch != $l_arch then
                            "mismatched gpu_arch across final 2 rounds: \($p_arch) vs \($l_arch)"
                          elif $p_sha != $l_sha then
                            "mismatched git_sha across final 2 rounds: \($p_sha) vs \($l_sha)"
                          elif ($root_sha | length) > 0 and $l_sha != $root_sha then
                            "stale rounds: final round git_sha=\($l_sha) != top-level git_sha=\($root_sha)"
                          else
                            if $last.latency_ms > ($prev.latency_ms * 1.02) then
                              "latency regression: last=\($last.latency_ms)ms > prev*1.02=\(($prev.latency_ms * 1.02 * 100 | round) / 100)ms"
                            else
                              ((($last.latency_ms - $prev.latency_ms) | if . < 0 then -. else . end) / $prev.latency_ms * 100.0) as $delta_pct
                              | if ($delta_pct >= 2.0) and ($last.roofline_pct < 70.0) then
                                  "unplateaued: delta_pct=\(($delta_pct * 100 | round) / 100)% (>= 2.0%) and roofline_pct=\($last.roofline_pct)% (< 70.0%)"
                                else
                                  "OK"
                                end
                            end
                          end
                      end
                  end
              end
        ' "${path}")"
        if [[ "${arch_err}" != "OK" ]]; then
            echo "  [FAIL] [${arch}] ${arch_err}" >&2
            fails=$((fails + 1))
        fi
    done

    if [[ "${fails}" -gt 0 ]]; then
        echo "VERDICT: RED (plateau scorecard failed: ${fails} violation(s))" >&2
        return 1
    fi
    echo "VERDICT: GREEN (all 8 architectures >= 2 full-scale matched rounds, plateaued/roofline-bound, 0 parity failures)"
    return 0
}

cps_make_fixture() {
    local out_path="$1"
    local mutate_jq="$2"
    jq -n '
        {
            parity_failures: 0,
            gpu_arch: "sm_89",
            git_sha: "0123456789ab",
            peak_tflops_bf16: 330.0,
            architectures: {
                qwen_image_21: {rounds: [{width: 512, height: 512, steps: 4, latency_ms: 100.0, achieved_tflops: 201.3, roofline_pct: 61.0, max_rel_l2: 0.004, max_abs: 0.02, git_sha: "0123456789ab"}, {width: 512, height: 512, steps: 4, latency_ms: 99.1, achieved_tflops: 204.6, roofline_pct: 62.0, max_rel_l2: 0.004, max_abs: 0.02, git_sha: "0123456789ab"}]},
                qwen_image_v1: {rounds: [{width: 512, height: 512, steps: 4, latency_ms: 120.0, achieved_tflops: 191.4, roofline_pct: 58.0, max_rel_l2: 0.005, max_abs: 0.03, git_sha: "0123456789ab"}, {width: 512, height: 512, steps: 4, latency_ms: 118.5, achieved_tflops: 194.7, roofline_pct: 59.0, max_rel_l2: 0.005, max_abs: 0.03, git_sha: "0123456789ab"}]},
                flux3_klein:   {rounds: [{width: 512, height: 512, steps: 4, latency_ms: 80.0,  achieved_tflops: 211.2, roofline_pct: 64.0, max_rel_l2: 0.006, max_abs: 0.03, git_sha: "0123456789ab"}, {width: 512, height: 512, steps: 4, latency_ms: 79.2, achieved_tflops: 214.5, roofline_pct: 65.0, max_rel_l2: 0.006, max_abs: 0.03, git_sha: "0123456789ab"}]},
                flux1:         {rounds: [{width: 512, height: 512, steps: 4, latency_ms: 140.0, achieved_tflops: 181.5, roofline_pct: 55.0, max_rel_l2: 0.007, max_abs: 0.04, git_sha: "0123456789ab"}, {width: 512, height: 512, steps: 4, latency_ms: 138.0, achieved_tflops: 184.8, roofline_pct: 56.0, max_rel_l2: 0.007, max_abs: 0.04, git_sha: "0123456789ab"}]},
                flux2:         {rounds: [{width: 512, height: 512, steps: 4, latency_ms: 130.0, achieved_tflops: 198.0, roofline_pct: 60.0, max_rel_l2: 0.008, max_abs: 0.04, git_sha: "0123456789ab"}, {width: 512, height: 512, steps: 4, latency_ms: 128.5, achieved_tflops: 201.3, roofline_pct: 61.0, max_rel_l2: 0.008, max_abs: 0.04, git_sha: "0123456789ab"}]},
                sd35:          {rounds: [{width: 512, height: 512, steps: 4, latency_ms: 90.0,  achieved_tflops: 207.9, roofline_pct: 63.0, max_rel_l2: 0.004, max_abs: 0.02, git_sha: "0123456789ab"}, {width: 512, height: 512, steps: 4, latency_ms: 89.0, achieved_tflops: 211.2, roofline_pct: 64.0, max_rel_l2: 0.004, max_abs: 0.02, git_sha: "0123456789ab"}]},
                sdxl:          {rounds: [{width: 1024, height: 1024, steps: 4, latency_ms: 210.0, achieved_tflops: 217.8, roofline_pct: 66.0, max_rel_l2: 0.003, max_abs: 0.02, git_sha: "0123456789ab"}, {width: 1024, height: 1024, steps: 4, latency_ms: 207.0, achieved_tflops: 221.1, roofline_pct: 67.0, max_rel_l2: 0.003, max_abs: 0.02, git_sha: "0123456789ab"}]},
                sd15:          {rounds: [{width: 512, height: 512, steps: 4, latency_ms: 40.0,  achieved_tflops: 188.1, roofline_pct: 57.0, max_rel_l2: 0.002, max_abs: 0.01, git_sha: "0123456789ab"}, {width: 512, height: 512, steps: 4, latency_ms: 39.5, achieved_tflops: 191.4, roofline_pct: 58.0, max_rel_l2: 0.002, max_abs: 0.01, git_sha: "0123456789ab"}]}
            }
        }
    ' | jq "${mutate_jq}" > "${out_path}"
}

run_cps_self_test() {
    local td
    td="$(mktemp -d)"
    cps_register_tmp "${td}"

    echo "=== check_plateau_scorecard.sh --self-test ==="

    cps_make_fixture "${td}/pos_delta.json" '.'
    validate_scorecard "${td}/pos_delta.json" >/dev/null || {
        echo "SELF-TEST FAIL: positive control (delta < 2%) failed" >&2
        validate_scorecard "${td}/pos_delta.json" || true
        return 1
    }
    echo "  [PASS] Positive control 1 (8/8 arches, >=512x512, matched tuple, <2% delta, max_rel_l2<=0.02): GREEN"

    cps_make_fixture "${td}/pos_roof.json" '.architectures.flux3_klein.rounds[1].latency_ms = 68.0 | .architectures.flux3_klein.rounds[1].achieved_tflops = 239.25 | .architectures.flux3_klein.rounds[1].roofline_pct = 72.5'
    validate_scorecard "${td}/pos_roof.json" >/dev/null || {
        echo "SELF-TEST FAIL: positive control (roofline >= 70%) failed" >&2
        validate_scorecard "${td}/pos_roof.json" || true
        return 1
    }
    echo "  [PASS] Positive control 2 (15% delta accepted when roofline_pct in [70, 100]): GREEN"

    local sha256_ok="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    cps_make_fixture "${td}/pos_sha256.json" ".git_sha = \"${sha256_ok}\" | .architectures[].rounds[].git_sha = \"${sha256_ok}\""
    validate_scorecard "${td}/pos_sha256.json" >/dev/null || {
        echo "SELF-TEST FAIL: positive control (64-hex SHA-256 git_sha) failed" >&2
        validate_scorecard "${td}/pos_sha256.json" || true
        return 1
    }
    echo "  [PASS] Positive control 3 (64-hex SHA-256 per-round git_sha): GREEN"

    cps_make_fixture "${td}/pos_bound.json" '.architectures.qwen_image_21.rounds[1].roofline_tflops_bound = 200.0 | .architectures.qwen_image_21.rounds[1].achieved_tflops = 150.0 | .architectures.qwen_image_21.rounds[1].roofline_pct = 75.0'
    validate_scorecard "${td}/pos_bound.json" >/dev/null || {
        echo "SELF-TEST FAIL: positive control (bandwidth-bound roofline_tflops_bound) failed" >&2
        validate_scorecard "${td}/pos_bound.json" || true
        return 1
    }
    echo "  [PASS] Positive control 4 (roofline_pct matches achieved_tflops / roofline_tflops_bound): GREEN"

    local label expr
    local cases=(
        "missing_arch|del(.architectures.flux2)"
        "toy_dim|.architectures.sd15.rounds[0].width = 256"
        "lt_2_rounds|.architectures.sd35.rounds = [.architectures.sd35.rounds[0]]"
        "unplateaued|.architectures.flux1.rounds[1].latency_ms = 132.0 | .architectures.flux1.rounds[1].achieved_tflops = 181.5 | .architectures.flux1.rounds[1].roofline_pct = 55.0"
        "parity_fail|.architectures.qwen_image_21.rounds[1].max_rel_l2 = 0.025"
        "top_parity_string|.parity_failures = \"0\""
        "top_parity_missing|del(.parity_failures)"
        "arch_parity_string|.architectures.sd15.parity_failures = \"0\""
        "roofline_gt_100|.architectures.sdxl.rounds[1].roofline_pct = 105.0"
        "missing_gpu_arch|del(.gpu_arch)"
        "mismatch_dims|.architectures.flux1.rounds[0].width = 1024 | .architectures.flux1.rounds[0].height = 1024"
        "mismatch_steps|.architectures.flux1.rounds[1].steps = 8"
        "mismatch_gpu_arch|.architectures.flux1.rounds[1].gpu_arch = \"sm_120a\""
        "mismatch_git_sha|.architectures.flux1.rounds[1].git_sha = \"deadbeef1234\""
        "missing_steps|del(.architectures.sd15.rounds[0].steps)"
        "missing_round_git_sha|del(.architectures.sd15.rounds[0].git_sha)"
        "stale_rounds|.git_sha = \"abcdef012345\""
        "missing_peak_tflops|del(.peak_tflops_bf16)"
        "missing_achieved_tflops|del(.architectures.sd15.rounds[1].achieved_tflops)"
        "mismatched_roofline_pct|.architectures.sd15.rounds[1].roofline_pct = 85.0"
        "roofline_bound_gt_peak|.architectures.sd15.rounds[1].roofline_tflops_bound = 400.0"
        "git_sha_65_hex|.git_sha = \"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0\""
        "regression_with_high_roofline|.architectures.flux3_klein.rounds[1].latency_ms = 88.0 | .architectures.flux3_klein.rounds[1].achieved_tflops = 264.0 | .architectures.flux3_klein.rounds[1].roofline_pct = 80.0"
        "sdxl_subnative_512|.architectures.sdxl.rounds[0].width = 512 | .architectures.sdxl.rounds[0].height = 512 | .architectures.sdxl.rounds[1].width = 512 | .architectures.sdxl.rounds[1].height = 512"
        "toy_steps_1|.architectures.sd15.rounds[0].steps = 1 | .architectures.sd15.rounds[1].steps = 1"
        "missing_max_abs|del(.architectures.sd15.rounds[1].max_abs)"
        "high_max_abs|.architectures.sd15.rounds[1].max_abs = 0.5"
    )
    local item
    for item in "${cases[@]}"; do
        label="${item%%|*}"
        expr="${item#*|}"
        cps_make_fixture "${td}/sab_${label}.json" "${expr}"
        if validate_scorecard "${td}/sab_${label}.json" >/dev/null 2>&1; then
            echo "SELF-TEST FAIL: sabotage '${label}' did not fire RED" >&2
            return 1
        fi
        echo "  [PASS] Sabotage (${label}): fired RED as expected"
    done
    echo "VERDICT: SELF-TEST GREEN (4 positive + ${#cases[@]} sabotage arms)"
    return 0
}

MODE=""
SCORECARD_PATH=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --scorecard)
            SCORECARD_PATH="${2:-}"
            [[ -n "${SCORECARD_PATH}" ]] || { echo "FATAL: --scorecard requires a path" >&2; exit 2; }
            shift 2
            ;;
        --self-test)
            MODE="self_test"
            shift
            ;;
        -h|--help)
            cps_usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            cps_usage >&2
            exit 2
            ;;
    esac
done

if [[ "${MODE}" == "self_test" ]]; then
    run_cps_self_test
    exit $?
fi
if [[ -z "${SCORECARD_PATH}" ]]; then
    echo "FATAL: --scorecard <path> or --self-test required" >&2
    cps_usage >&2
    exit 2
fi
validate_scorecard "${SCORECARD_PATH}"
