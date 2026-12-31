#!/usr/bin/env bash
set -euo pipefail
trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=lib/verify_cov/cpu_budget.sh
source "${SCRIPT_DIR}/lib/verify_cov/cpu_budget.sh"
source "${SCRIPT_DIR}/lib/gate_helpers/zero_unwired_cuda_managed_scan.sh"
REPORT_ONLY=0
JSON_OUT=0
SELF_TEST=0
LIVE_COVERAGE_URL=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --report-only)
            REPORT_ONLY=1
            shift
            ;;
        --json)
            JSON_OUT=1
            shift
            ;;
        --self-test)
            SELF_TEST=1
            shift
            ;;
        --live-coverage)
            LIVE_COVERAGE_URL="${2:-}"
            if [[ -z "${LIVE_COVERAGE_URL}" ]]; then
                echo "Missing URL for --live-coverage" >&2
                exit 2
            fi
            shift 2
            ;;
        -h|--help)
            cat <<'EOF'
Usage: check_zero_unwired.sh [--report-only] [--self-test] [--live-coverage <BASE_URL>]
Checks Engine-Synthesis-V for unwired production symbols and static/live watchdogs:
  1. Every es_* export in kernels/include/es_kernels/*.h (plus optional es_kernels.h) has a live non-test caller
     in src/ (excluding src/cuda/) or is called by another .cu kernel.
  2. Every pub fn in src/cuda/**/ffi*.v has a non-test caller in src/ (excluding src/cuda/).
  3. Every field of RuntimeConfig in src/config/runtime_config.v is read in non-test
     production code outside runtime_config.v / knob_descriptors.v.
  4. Static watchdogs: zero .py files, zero sleep in scripts/, no raw C.fork() in src/,
     zero cudaMallocManaged in kernels/, and ISA/CUDA-13.4 guard in es_l2_hint.cuh.
  5. Optional --live-coverage <BASE_URL>: live /debug/kernel-coverage zero-fault watchdog.
  6. Production-only reachability of model entrypoints in src/model/**/*.v
     (Qwen4ExpModel propose_/append_/capture_/forward_/verify_* and
      DFlashDrafter capture_/append_/forward_/propose_*): every entrypoint
     must have >= 1 non-comment call site in non-test production files.
Options:
  --report-only              Print baseline counts and offending symbols, exit 0.
  --live-coverage BASE_URL   Query live server /debug/kernel-coverage for faults/misses.
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done
HEADER_FILE="${REPO_ROOT}/kernels/include/es_kernels.h"
HEADER_DIR="${REPO_ROOT}/kernels/include/es_kernels"
CONFIG_FILE="${REPO_ROOT}/src/config/runtime_config.v"
CUDA_DIR="${REPO_ROOT}/kernels/cuda"
SRC_DIR="${REPO_ROOT}/src"
for req in "${CONFIG_FILE}" "${CUDA_DIR}" "${SRC_DIR}"; do
    if [[ ! -e "${req}" ]]; then
        echo "FATAL: required path missing: ${req}" >&2
        exit 2
    fi
done
if [[ ! -d "${HEADER_DIR}" && ! -f "${HEADER_FILE}" ]]; then
    echo "FATAL: neither ${HEADER_DIR} nor ${HEADER_FILE} exists" >&2
    exit 2
fi
if ! command -v rg >/dev/null 2>&1; then
    echo "FATAL: rg is required" >&2
    exit 2
fi
TMP_DIR="$(mktemp -d)"
ZW_KNOB_LOCK_HELD=0
zw_cleanup() {
    if [[ "${ZW_KNOB_LOCK_HELD}" -eq 1 ]]; then
        flock -u 8 2>/dev/null || :
        exec 8>&- 2>/dev/null || :
        ZW_KNOB_LOCK_HELD=0
    fi
    if [[ -n "${TMP_DIR}" && -d "${TMP_DIR}" ]]; then
        rm -rf "${TMP_DIR}"
    fi
}
trap zw_cleanup EXIT
ZW_RE_RECV='^\([^)]*\)[[:blank:]]+'
ZW_RE_PUBFN='^[[:space:]]*pub fn '
ZW_RE_M1='[])}]\.[a-zA-Z0-9_]+$'
ZW_RE_RECVN='^pub fn \([^)]*\)[[:blank:]]+'
# shellcheck source=scripts/lib/gate_helpers/zero_unwired_helpers.sh
source "${SCRIPT_DIR}/lib/gate_helpers/zero_unwired_helpers.sh"
scan_repo_pub_fn_unwired() {
    local scan_src_dir="$1"
    local out_file="$2"
    local sep=$'\x1f'
    local -A var_type=() var_ret_call=() var_alias=() fn_ret=() struct_field_type=()
    local -A import_alias=() mod_imports=() iface_has_m=() recv_has_m=() mod_refs=()
    local -A free_mod_hit=() free_fn_mods=() untyped_m_mod_hit=() untyped_m_qual_hit=()
    local -A untyped_m_fn_mods=() typed_m_hit=() typed_m_mod_hit=()
    local -A iface_mod=() iface_name=() iface_pub=() iface_methods=()
    local -a iface_keys=() def_fn=() def_mod=() def_recv=() def_pub=() def_loc=()
    local -a mc_mod=() mc_fn=() mc_qual=() mc_chain=() mc_cfn=() mc_qtype=()
    local -a fc_mod=() fc_fn=() interp_q=() interp_brace=() results=()
    local ndefs=0 n_mcalls=0 n_fcalls=0 n_ifaces=0
    local depth=0 cur_fn="" cur_recv="" cur_struct="" cur_iface=""
    local rel="" mod="" cur_mod="" sep_line="" line rest raw_line
    local in_block=0 in_sq=0 in_dq=0 interp_sp=0
    local FNR=0
    local re_iface='^(pub )?interface[[:space:]]+[A-Z][a-zA-Z0-9_]*[[:space:]]*\{'
    local re_iface_pre='^(pub )?interface[[:space:]]+'
    local re_struct='^(pub )?struct[[:space:]]+([A-Z][a-zA-Z0-9_]*)[[:space:]]*\{'
    local re_struct_pre='^(pub )?struct[[:space:]]+'
    local re_fn='^(pub )?fn[[:space:]]+(\([^)]*\)[[:space:]]+)?([a-zA-Z0-9_]+)[[:space:]]*\('
    local re_fn_pre='^(pub )?fn[[:space:]]+(\([^)]*\)[[:space:]]+)?'
    local re_pubfn_only='^(pub )?fn[[:space:]]+$'
    local re_plist='^(pub )?fn[[:space:]]+(\([^)]*\)[[:space:]]+)?[a-zA-Z0-9_]+[[:space:]]*\('
    local re_sig_paren='\([^)]*\)'
    local -a _all=() _files=()
    local f
    zw_collect_sorted "$scan_src_dir" -1 "" '*.v'
    for f in "${ZW_FILES[@]}"; do
        [[ "${f##*/}" == *_test.v ]] && continue
        _files+=("$f")
    done
    if (( ${#_files[@]} == 0 )); then
        : > "$out_file"
        return 0
    fi
    for f in "${_files[@]}"; do
        rel="$f"
        if [[ "$rel" == "$scan_src_dir/"* ]]; then rel="${rel#"$scan_src_dir"/}"; fi
        if [[ "$rel" == */* ]]; then
            mod="${rel%/*}"
        else
            mod="__root__"
        fi
        cur_mod="$mod"
        in_block=0
        in_sq=0
        in_dq=0
        interp_sp=0
        interp_q=()
        interp_brace=()
        depth=0
        cur_fn=""
        cur_recv=""
        cur_struct=""
        cur_iface=""
        FNR=0
        while IFS= read -r raw_line || [[ -n "$raw_line" ]]; do
            FNR=$((FNR + 1))
            _zw_strip "$raw_line"; line="$_zw_strip_out"
            [[ -z "$line" ]] && continue
            if [[ "$line" =~ ^[[:blank:]]*import[[:blank:]]+[A-Za-z0-9_.]+ ]]; then
                local imp="$line" imp_alias="" imp_base="" imp_path="" cut imp_match
                if [[ "$imp" =~ ^[[:blank:]]*import[[:blank:]]+ ]]; then imp="${imp:${#BASH_REMATCH[0]}}"; fi
                if [[ "$imp" =~ [[:blank:]]+as[[:blank:]]+[A-Za-z0-9_]+ ]]; then
                    imp_match="${BASH_REMATCH[0]}"
                    local a="$imp_match"
                    while [[ "$a" == [[:blank:]]* ]]; do a="${a:1}"; done
                    a="${a#as}"
                    while [[ "$a" == [[:blank:]]* ]]; do a="${a:1}"; done
                    imp_alias="$a"
                    imp="${imp%%"$imp_match"*}"
                fi
                if [[ "$imp" == *"{"* ]]; then
                    cut="${imp%%"{"*}"
                    while [[ "$cut" == *" " || "$cut" == *$'\t' ]]; do cut="${cut%?}"; done
                    imp="$cut"
                fi
                while [[ "$imp" == *" " || "$imp" == *$'\t' ]]; do imp="${imp%?}"; done
                imp_base="${imp##*.}"
                imp_path="${imp//./\/}"
                mod_imports["${cur_mod}${sep}${imp}"]=1
                mod_imports["${cur_mod}${sep}${imp_path}"]=1
                if [[ "$imp_path" == src/* ]]; then
                    mod_imports["${cur_mod}${sep}${imp_path#src/}"]=1
                fi
                if [[ "$imp" != *.* ]]; then
                    mod_imports["${cur_mod}${sep}${imp_base}"]=1
                fi
                if [[ -n "$imp_alias" ]]; then
                    import_alias["${cur_mod}${sep}${imp_alias}"]="${imp_path#src/}"
                fi
            fi
            if (( depth == 0 )) && [[ "$line" =~ $re_iface ]]; then
                local iface_full="${BASH_REMATCH[0]}" iname ipub=0 cur_if
                [[ "$iface_full" == pub* ]] && ipub=1
                iname="$iface_full"
                if [[ "$iname" =~ $re_iface_pre ]]; then iname="${iname:${#BASH_REMATCH[0]}}"; fi
                if [[ "$iname" == *"{" ]]; then iname="${iname%?}"; fi
                local tw="${iname##*[![:space:]]}"; iname="${iname%"$tw"}"
                cur_iface="${cur_mod}${sep}${iname}"; n_ifaces=$((n_ifaces + 1)); iface_keys[n_ifaces]="$cur_iface"
                iface_mod["$cur_iface"]="$cur_mod"; iface_name["$cur_iface"]="$iname"; iface_pub["$cur_iface"]="$ipub"
            elif (( depth == 1 )) && [[ -n "$cur_iface" ]]; then
                local iline="$line" imeth imatch
                zw_trim_blank "$iline"; iline="$_zw_trimmed"
                if [[ "$iline" =~ ^[a-z_][a-zA-Z0-9_]*[[:space:]]*\( ]]; then
                    imatch="${BASH_REMATCH[0]}"
                    imeth="${imatch%?}"
                    while [[ "$imeth" == *" " || "$imeth" == *$'\t' ]]; do imeth="${imeth%?}"; done
                    iface_methods["$cur_iface"]="${iface_methods["$cur_iface"]-} ${imeth}"
                    iface_has_m["${cur_iface}${sep}${imeth}"]=1
                fi
            fi
            if (( depth == 0 )) && [[ "$line" =~ $re_struct ]]; then
                local sname="${BASH_REMATCH[0]}"
                if [[ "$sname" =~ $re_struct_pre ]]; then sname="${sname:${#BASH_REMATCH[0]}}"; fi
                if [[ "$sname" == *"{" ]]; then sname="${sname%?}"; fi
                local tw2="${sname##*[![:space:]]}"; sname="${sname%"$tw2"}"
                cur_struct="$sname"
            elif (( depth == 1 )) && [[ -n "$cur_struct" ]]; then
                local sline="$line"
                zw_trim_blank "$sline"; sline="$_zw_trimmed"
                if [[ -n "$sline" ]] && [[ ! "$sline" =~ ^(pub|mut|__global|__offset): ]] && [[ "$sline" != "}"* ]]; then
                    sline="${sline%%=*}"
                    while [[ "$sline" == *" " || "$sline" == *$'\t' ]]; do sline="${sline%?}"; done
                    local -a sftoks=()
                    IFS=$' \t' read -r -a sftoks <<< "$sline"
                    if (( ${#sftoks[@]} >= 2 )) && [[ "${sftoks[0]}" =~ ^[a-z_][a-zA-Z0-9_]*$ ]]; then
                        local sft="${sftoks[1]}"
                        while [[ "$sft" == "&"* || "$sft" == "*"* || "$sft" == "?"* ]]; do sft="${sft:1}"; done
                        sft="${sft##*.}"
                        if [[ "$sft" =~ ^[A-Z][a-zA-Z0-9_]*$ ]]; then
                            local fkey="${cur_struct}${sep}${sftoks[0]}"
                            if [[ -z "${struct_field_type[$fkey]+x}" ]]; then
                                struct_field_type["$fkey"]="$sft"
                            elif [[ "${struct_field_type[$fkey]}" != "$sft" ]]; then
                                struct_field_type["$fkey"]="__AMBIG__"
                            fi
                        fi
                    fi
                fi
            fi
            local is_def_line=0 sig_full is_pub=0 recv_raw="" recv_type="" tmp
            if (( depth == 0 )) && [[ "$line" =~ $re_fn ]]; then
                is_def_line=1
                sig_full="${BASH_REMATCH[0]}"
                [[ "$sig_full" == pub* ]] && is_pub=1
                if [[ "$sig_full" =~ $re_sig_paren ]]; then
                    local rm="${BASH_REMATCH[0]}"
                    local before="${sig_full%%"$rm"*}"
                    if [[ "$before" =~ $re_pubfn_only ]]; then recv_raw="$rm"; fi
                fi
                if [[ -n "$recv_raw" ]]; then
                    _zw_extract_recv_type "$recv_raw"
                    recv_type="$_zw_ret"
                else
                    recv_type=""
                fi
                tmp="$sig_full"
                if [[ "$tmp" =~ $re_fn_pre ]]; then tmp="${tmp:${#BASH_REMATCH[0]}}"; fi
                if [[ "$tmp" == *"(" ]]; then tmp="${tmp%?}"; fi
                while [[ "$tmp" == *" " || "$tmp" == *$'\t' ]]; do tmp="${tmp%?}"; done
                cur_fn="$tmp"; cur_recv="$recv_type"
                if [[ -n "$recv_raw" && -n "$recv_type" ]]; then
                    local rinner="$recv_raw" rvar
                    while [[ "$rinner" == "("* ]]; do rinner="${rinner:1}"; done
                    while [[ "$rinner" == *")" ]]; do rinner="${rinner%?}"; done
                    zw_trim_blank "$rinner"; rinner="$_zw_trimmed"
                    local -a rtoks=()
                    IFS=$' \t' read -r -a rtoks <<< "$rinner"
                    if (( ${#rtoks[@]} >= 2 )); then
                        rvar="${rtoks[${#rtoks[@]}-2]}"
                        if [[ "$rvar" != "mut" ]]; then _zw_record_typed_var "$cur_mod" "$cur_fn" "$rvar" "$recv_type"; fi
                    fi
                fi
                if [[ -z "$recv_raw" ]]; then _zw_record_fn_ret "$cur_mod" "$cur_fn" "$line"; fi
                local plist="$line"
                if [[ "$plist" =~ $re_plist ]]; then
                    plist="${plist:${#BASH_REMATCH[0]}}"
                fi
                if [[ "$plist" == *")"* ]]; then plist="${plist%%")"*}"; fi
                local -a pitems=()
                IFS=',' read -r -a pitems <<< "$plist"
                local pi pi_s ptoks
                for ((pi = 0; pi < ${#pitems[@]}; pi++)); do
                    pi_s="${pitems[pi]}"
                    zw_trim_blank "$pi_s"; pi_s="$_zw_trimmed"
                    if [[ "$pi_s" =~ ^mut[[:blank:]]+ ]]; then pi_s="${pi_s:${#BASH_REMATCH[0]}}"; fi
                    local -a ptoks_a=()
                    IFS=$' \t' read -r -a ptoks_a <<< "$pi_s"
                    if (( ${#ptoks_a[@]} == 2 )); then _zw_record_typed_var "$cur_mod" "$cur_fn" "${ptoks_a[0]}" "${ptoks_a[1]}"; fi
                done
                if [[ -n "$recv_type" ]]; then recv_has_m["${cur_mod}${sep}${recv_type}${sep}${tmp}"]=1; fi
                if [[ "$tmp" != C.* && "$tmp" != "main" && "$tmp" != "str" && "$tmp" != "free" && "$tmp" != "clone" && "$tmp" != "init" ]]; then
                    ndefs=$((ndefs + 1))
                    def_fn[ndefs]="$tmp"
                    def_mod[ndefs]="$cur_mod"
                    def_recv[ndefs]="$recv_type"
                    def_pub[ndefs]="$is_pub"
                    def_loc[ndefs]="${rel}:${FNR}"
                fi
            fi
            if (( depth > 0 )) && [[ -n "$cur_fn" ]]; then
                local tline="$line"
                while [[ "$tline" == " "* || "$tline" == $'\t'* ]]; do tline="${tline:1}"; done
                if [[ "$tline" =~ ^mut[[:blank:]]+ ]]; then tline="${tline:${#BASH_REMATCH[0]}}"; fi
                if [[ "$tline" =~ ^[a-z_][a-zA-Z0-9_]*[[:blank:]]*:=[[:blank:]]*\&?([a-z_][a-zA-Z0-9_]*\.)?[A-Z][a-zA-Z0-9_]*[[:blank:]]*\{ ]]; then
                    local mstr="${BASH_REMATCH[0]}" lv lt
                    if [[ "$mstr" == *"{" ]]; then mstr="${mstr%?}"; fi
                    while [[ "$mstr" == *" " || "$mstr" == *$'\t' ]]; do mstr="${mstr%?}"; done
                    lv="${mstr%%:=*}"; lt="${mstr#*:=}"
                    lv="${lv//[[:blank:]&]/}"; lt="${lt//[[:blank:]&]/}"
                    _zw_record_typed_var "$cur_mod" "$cur_fn" "$lv" "$lt"
                elif [[ "$tline" =~ ^[a-z_][a-zA-Z0-9_]*[[:blank:]]*:=[[:blank:]]*([a-z_][a-zA-Z0-9_]*\.)?[a-z_][a-zA-Z0-9_]*[[:blank:]]*\( ]]; then
                    local mstr="${BASH_REMATCH[0]}" lv rhs_c
                    if [[ "$mstr" == *"(" ]]; then mstr="${mstr%?}"; fi
                    while [[ "$mstr" == *" " || "$mstr" == *$'\t' ]]; do mstr="${mstr%?}"; done
                    lv="${mstr%%:=*}"; rhs_c="${mstr#*:=}"
                    lv="${lv//[[:blank:]]/}"; rhs_c="${rhs_c//[[:blank:]]/}"
                    var_ret_call["${cur_mod}${sep}${cur_fn}${sep}${lv}"]="$rhs_c"
                elif [[ "$tline" =~ ^[a-z_][a-zA-Z0-9_]*[[:blank:]]*:=[[:blank:]]*(unsafe[[:blank:]]*\{[[:blank:]]*)?[a-z_][a-zA-Z0-9_]*(\.[a-z_][a-zA-Z0-9_]*)+[[:blank:]]*(\}|$) ]]; then
                    local mstr="${BASH_REMATCH[0]}" lv rhs_a
                    lv="${mstr%%:=*}"; rhs_a="${mstr#*:=}"
                    lv="${lv//[[:blank:]]/}"
                    if [[ "$rhs_a" =~ ^[[:blank:]]*unsafe[[:blank:]]*\{[[:blank:]]* ]]; then rhs_a="${rhs_a:${#BASH_REMATCH[0]}}"; fi
                    if [[ "$rhs_a" == *"}" ]]; then rhs_a="${rhs_a%?}"; fi
                    rhs_a="${rhs_a//[[:blank:]]/}"
                    var_alias["${cur_mod}${sep}${cur_fn}${sep}${lv}"]="$rhs_a"
                fi
            fi
            local body_line=""
            if (( ! is_def_line )); then
                body_line="$line"
            elif [[ "$line" == *"{"* ]]; then
                body_line="${line#*"{"}"
            fi
            if [[ -n "$body_line" ]] && [[ "$body_line" == *"("* ]]; then
                local cscan="$body_line" cp cname mm tw3
                while [[ "$cscan" == *"("* ]]; do
                    cp="${cscan%%"("*}"
                    cscan="${cscan#*"("*}"
                    tw3="${cp##*[![:space:]]}"; cp="${cp%"$tw3"}"
                    if [[ "$cp" =~ $ZW_RE_M1 ]]; then
                        mm="${BASH_REMATCH[0]}"; cname="${mm:2}"
                        if [[ "$cname" == "$cur_fn" && -n "$cur_recv" ]]; then continue; fi
                        local lit_qt="" lit_seg
                        if [[ "$cp" =~ ([a-z_][a-zA-Z0-9_]*\.)?[A-Z][a-zA-Z0-9_]*[[:blank:]]*\{[^}]*\}\)[[:blank:]]*\.[a-zA-Z0-9_]+$ ]]; then
                            lit_seg="${BASH_REMATCH[0]}"
                            local pre="${lit_seg%%"{"*}"
                            while [[ "$pre" == *" " || "$pre" == *$'\t' ]]; do pre="${pre%?}"; done
                            lit_seg="${pre##*.}"; lit_qt="$lit_seg"
                        fi
                        n_mcalls=$((n_mcalls + 1))
                        mc_mod[n_mcalls]="$cur_mod"
                        mc_fn[n_mcalls]="$cname"
                        mc_qual[n_mcalls]=""
                        mc_chain[n_mcalls]=""
                        mc_cfn[n_mcalls]="$cur_fn"
                        mc_qtype[n_mcalls]="$lit_qt"
                    elif [[ "$cp" =~ ([a-zA-Z0-9_]+\.)+[a-zA-Z0-9_]+$ ]]; then
                        local full_c="${BASH_REMATCH[0]}" chain_s qual qtype=""
                        chain_s="${full_c%.*}"; cname="${full_c##*.}"
                        qual="$chain_s"
                        if [[ "$qual" == *.* ]]; then qual="${qual##*.}"; fi
                        if [[ -n "${var_type["${cur_mod}${sep}${cur_fn}${sep}${qual}"]+x}" ]]; then qtype="${var_type["${cur_mod}${sep}${cur_fn}${sep}${qual}"]}"; fi
                        if [[ "$cname" == "$cur_fn" && -n "$cur_recv" && "$qtype" == "$cur_recv" ]]; then continue; fi
                        n_mcalls=$((n_mcalls + 1))
                        mc_mod[n_mcalls]="$cur_mod"
                        mc_fn[n_mcalls]="$cname"
                        mc_qual[n_mcalls]="$qual"
                        mc_chain[n_mcalls]="$chain_s"
                        mc_cfn[n_mcalls]="$cur_fn"
                        mc_qtype[n_mcalls]="$qtype"
                    elif [[ "$cp" =~ [a-zA-Z0-9_]+$ ]]; then
                        cname="${BASH_REMATCH[0]}"
                        if [[ "$cname" == "$cur_fn" && -z "$cur_recv" ]]; then continue; fi
                        n_fcalls=$((n_fcalls + 1))
                        fc_mod[n_fcalls]="$cur_mod"; fc_fn[n_fcalls]="$cname"
                    fi
                done
            fi
            if [[ -n "$body_line" ]]; then
                local refs="$body_line" tok
                refs="${refs//[!a-zA-Z0-9_]/ }"
                local -a rparts=()
                IFS=' ' read -r -a rparts <<< "$refs"
                for tok in "${rparts[@]}"; do
                    if [[ "$tok" =~ ^[0-9] ]]; then tok="${tok#"${tok%%[!0-9]*}"}"; fi
                    [[ -z "$tok" ]] && continue
                    [[ "$tok" == "$cur_fn" ]] && continue
                    mod_refs["${cur_mod}${sep}${tok}"]=1
                done
            fi
            local o_b c_b
            zw_count_char "$line" '{'; o_b=$_zw_char_count
            zw_count_char "$line" '}'; c_b=$_zw_char_count
            depth=$((depth + o_b - c_b))
            if (( depth <= 0 )); then
                depth=0
                cur_fn=""
                cur_recv=""
                cur_struct=""
                cur_iface=""
            fi
        done < "$f"
    done
    _zw_mod_imported() {
        local caller="$1" target="$2"
        if [[ -n "${mod_imports["${caller}${sep}${target}"]+x}" ]]; then return 0; fi
        if [[ "$target" == */* ]]; then
            local tdot="${target//\//.}"
            if [[ -n "${mod_imports["${caller}${sep}${tdot}"]+x}" ]]; then return 0; fi
        fi
        return 1
    }
    local i ci ii mi j nm_i sat live dm dr dp fn m_mod m_name m_qual m_qt cm
    for ((ci = 1; ci <= n_fcalls; ci++)); do
        local f_mod="${fc_mod[ci]}" f_name="${fc_fn[ci]}"
        free_mod_hit["${f_mod}${sep}${f_name}"]=1
        free_fn_mods["$f_name"]="${free_fn_mods["$f_name"]-} ${f_mod}"
    done
    for ((ci = 1; ci <= n_mcalls; ci++)); do
        local mm_mod="${mc_mod[ci]}" mm_name="${mc_fn[ci]}" mm_qual="${mc_qual[ci]}" mm_qt="${mc_qtype[ci]}"
        if [[ -z "$mm_qt" && -n "${mc_chain[ci]}" ]]; then
            _zw_resolve_chain_type "$mm_mod" "${mc_cfn[ci]}" "${mc_chain[ci]}" 0
            mm_qt="$_zw_ret"
            if [[ "$mm_qt" == "__AMBIG__" ]]; then mm_qt=""; fi
        fi
        if [[ -n "$mm_qt" ]]; then
            typed_m_hit["${mm_qt}${sep}${mm_name}"]=1
            typed_m_mod_hit["${mm_mod}${sep}${mm_qt}${sep}${mm_name}"]=1
        else
            untyped_m_mod_hit["${mm_mod}${sep}${mm_name}"]=1
            if [[ -n "$mm_qual" ]]; then
                local mm_qmod="${import_alias["${mm_mod}${sep}${mm_qual}"]-}"
                [[ -z "$mm_qmod" ]] && mm_qmod="$mm_qual"
                untyped_m_qual_hit["${mm_mod}${sep}${mm_qmod}${sep}${mm_name}"]=1
            fi
            untyped_m_fn_mods["$mm_name"]="${untyped_m_fn_mods["$mm_name"]-} ${mm_mod}"
        fi
    done
    for ((i = 1; i <= ndefs; i++)); do
        fn="${def_fn[i]}"
        dm="${def_mod[i]}"
        dr="${def_recv[i]}"
        dp="${def_pub[i]}"
        live=0
        if [[ -n "$dr" ]]; then
            if [[ -n "${typed_m_mod_hit["${dm}${sep}${dr}${sep}${fn}"]+x}" ]]; then live=1
            elif (( dp )) && [[ -n "${typed_m_hit["${dr}${sep}${fn}"]+x}" ]]; then live=1
            elif [[ -n "${untyped_m_mod_hit["${dm}${sep}${fn}"]+x}" ]]; then live=1
            elif (( dp )) && [[ -n "${untyped_m_fn_mods[$fn]+x}" ]]; then
                local -a mlist=()
                IFS=' ' read -r -a mlist <<< "${untyped_m_fn_mods[$fn]}"
                for cm in "${mlist[@]}"; do
                    [[ -z "$cm" || "$cm" == "$dm" ]] && continue
                    if _zw_mod_imported "$cm" "$dm"; then
                        live=1
                        break
                    fi
                done
            fi
            if (( ! live )) && [[ -n "${mod_refs["${dm}${sep}${fn}"]+x}" ]]; then live=1; fi
            if (( ! live && n_ifaces > 0 )); then
                for ((ii = 1; ii <= n_ifaces; ii++)); do
                    local ik="${iface_keys[ii]}" im="${iface_mod[${iface_keys[ii]}]}" ip="${iface_pub[${iface_keys[ii]}]}" in_n="${iface_name[${iface_keys[ii]}]}"
                    if [[ -z "${iface_has_m["${ik}${sep}${fn}"]+x}" ]]; then continue; fi
                    if [[ "$dm" != "$im" ]] && { (( ! ip )) || ! _zw_mod_imported "$dm" "$im"; }; then
                        continue
                    fi
                    local -a im_list=()
                    IFS=' ' read -r -a im_list <<< "${iface_methods[$ik]-}"
                    nm_i=${#im_list[@]}
                    if (( nm_i == 0 )); then
                        sat=0
                    else
                        sat=1
                    fi
                    for ((mi = 0; mi < nm_i; mi++)); do
                    if [[ -z "${recv_has_m["${dm}${sep}${dr}${sep}${im_list[mi]}"]+x}" ]]; then
                        sat=0
                        break
                    fi
                    done
                    if (( ! sat )); then continue; fi
                    if [[ -n "${typed_m_hit["${in_n}${sep}${fn}"]+x}" || -n "${untyped_m_mod_hit["${im}${sep}${fn}"]+x}" ]]; then
                        live=1
                        break
                    fi
                    if (( ip )) && [[ -n "${untyped_m_fn_mods[$fn]+x}" ]]; then
                        local -a mlist=()
                        IFS=' ' read -r -a mlist <<< "${untyped_m_fn_mods[$fn]}"
                        for cm in "${mlist[@]}"; do
                            if [[ -n "$cm" ]] && _zw_mod_imported "$cm" "$im"; then
                                live=1
                                break
                            fi
                        done
                        if (( live )); then break; fi
                    fi
                done
            fi
        else
            if [[ -n "${free_mod_hit["${dm}${sep}${fn}"]+x}" ]]; then live=1
            elif [[ -n "${mod_refs["${dm}${sep}${fn}"]+x}" ]]; then live=1
            elif (( dp )); then
                if [[ -n "${free_fn_mods[$fn]+x}" ]]; then
                    local -a mlist=()
                    IFS=' ' read -r -a mlist <<< "${free_fn_mods[$fn]}"
                    for cm in "${mlist[@]}"; do
                        if [[ -n "$cm" ]] && _zw_mod_imported "$cm" "$dm"; then
                            live=1
                            break
                        fi
                    done
                fi
                if (( ! live )) && [[ -n "${untyped_m_fn_mods[$fn]+x}" ]]; then
                    local -a mlist=()
                    IFS=' ' read -r -a mlist <<< "${untyped_m_fn_mods[$fn]}"
                    for cm in "${mlist[@]}"; do
                        if [[ -n "$cm" ]] && { _zw_mod_imported "$cm" "$dm" || [[ -n "${untyped_m_qual_hit["${cm}${sep}${dm}${sep}${fn}"]+x}" ]]; }; then
                            live=1
                            break
                        fi
                    done
                fi
            fi
        fi
        if (( ! live )); then results+=("${dm}"$'\t'"${fn}"$'\t'"${def_loc[i]}"); fi
    done
    zw_sort_array results
    : > "$out_file"
    local prev_out="" first_out=1 _l
    for _l in "${results[@]}"; do
        if (( first_out )) || [[ "$_l" != "$prev_out" ]]; then
            printf '%s\n' "$_l" >> "$out_file"
            prev_out="$_l"
            first_out=0
        fi
    done
}
check_module_test_coverage() {
    local scan_src_dir="$1"
    local mod_list="" prod_list="" test_list="" mod_dir rel_mod prod_count test_count _f
    local -a mod_dirs=()
    mod_list="$(find "${scan_src_dir}" -mindepth 1 -type d | LC_ALL=C sort)"
    while IFS= read -r mod_dir; do
        [[ -n "${mod_dir}" ]] && mod_dirs+=("${mod_dir}")
    done <<< "${mod_list}"
    for mod_dir in "${mod_dirs[@]}"; do
        prod_list="$(zw_find_rec "${mod_dir}" 1 0 "" '*.v')"
        prod_count=0
        while IFS= read -r _f; do
            if [[ -n "${_f}" && "${_f##*/}" != *_test.v ]]; then
                prod_count=$((prod_count + 1))
            fi
        done <<< "${prod_list}"
        if [[ "${prod_count}" -eq 0 ]]; then
            continue
        fi
        test_list="$(zw_find_rec "${mod_dir}" 1 0 "" '*_test.v')"
        test_count=0
        while IFS= read -r _f; do
            if [[ -n "${_f}" ]]; then
                test_count=$((test_count + 1))
            fi
        done <<< "${test_list}"
        if [[ "${test_count}" -eq 0 ]]; then
            rel_mod="${mod_dir#"${scan_src_dir}/"}"
            printf '  [FAIL] module src/%s has 0 *_test.v files\n' "${rel_mod}"
        fi
    done
}
if [[ "${SELF_TEST}" -eq 1 ]]; then
    ST_DIR="${TMP_DIR}/self_test_src"
    mkdir -p "${ST_DIR}/arm1" "${ST_DIR}/arm2" "${ST_DIR}/green"
    # Sabotage Arm 1: empty-struct mode:0 no-op dispatcher call
    cat > "${ST_DIR}/arm1/bad_dispatch.v" <<'EOF'
module model
fn bad_step() {
	_ = dispatch_demo_ops(DemoOpsArgs{}, stream)
}
EOF
    ARM1_HITS="$(check_empty_struct_dispatch "${ST_DIR}/arm1")"
    if [[ -z "${ARM1_HITS}" ]]; then
        echo "SELF-TEST FAIL: empty-struct dispatch watchdog did not fire RED on sabotaged input" >&2
        exit 1
    fi
    # Sabotage Arm 2: write-only HostKvStreamPool (put_page without get_page*)
    cat > "${ST_DIR}/arm2/bad_kv.v" <<'EOF'
module kv
fn bad_cache() {
	pt.host_kv_pool.put_page(phash, 0, data) or {}
}
EOF
    ARM2_HITS="$(check_host_kv_write_only "${ST_DIR}/arm2")"
    if [[ -z "${ARM2_HITS}" ]]; then
        echo "SELF-TEST FAIL: HostKvStreamPool write-only watchdog did not fire RED on sabotaged input" >&2
        exit 1
    fi
    # Sabotage Arm 3 (Check 6): test-only wired model entrypoint (no production caller)
    mkdir -p "${ST_DIR}/arm3/src/model"
    cat > "${ST_DIR}/arm3/src/model/_sabotage_testonly_wire.v" <<'EOF'
module model
pub fn (mut m Qwen4ExpModel) propose_sabotage_unwired() {
}
EOF
    cat > "${ST_DIR}/arm3/src/_sabotage_testonly_test.v" <<'EOF'
module main
fn test_sabotage_only_caller() {
	m.propose_sabotage_unwired()
}
EOF
    ARM3_EPS="${TMP_DIR}/arm3_eps.txt"
    extract_model_entrypoints "${ST_DIR}/arm3/src" > "${ARM3_EPS}"
    if [[ ! -s "${ARM3_EPS}" ]]; then
        echo "SELF-TEST FAIL: Check 6 extractor found 0 model entrypoints on Arm 3 sabotage input" >&2
        exit 1
    fi
    ARM3_UNWIRED="$(check_model_entrypoints_unwired "${ST_DIR}/arm3/src" "${ARM3_EPS}")"
    if [[ -z "${ARM3_UNWIRED}" ]]; then
        echo "SELF-TEST FAIL: Check 6 (production-only model reachability) did not fire RED on test-only wired sabotage" >&2
        exit 1
    fi
    # Positive Control (GREEN): populated struct + read/write HostKvStreamPool + prod-wired model entrypoint
    mkdir -p "${ST_DIR}/green/src/model"
    cat > "${ST_DIR}/green/good.v" <<'EOF'
module kv
fn good_step() {
	_ = dispatch_demo_ops(DemoOpsArgs{ mode: 1 }, stream)
	pt.host_kv_pool.put_page(phash, 0, data) or {}
	_ = pt.host_kv_pool.get_page_tracked(phash, 0) or { []u8{} }
}
EOF
    cat > "${ST_DIR}/green/src/model/good_model.v" <<'EOF'
module model
pub fn (mut m Qwen4ExpModel) propose_good_wired() {
}
EOF
    cat > "${ST_DIR}/green/src/prod_caller.v" <<'EOF'
module main
fn prod_step() {
	m.propose_good_wired()
}
EOF
    GREEN1_HITS="$(check_empty_struct_dispatch "${ST_DIR}/green")"
    GREEN2_HITS="$(check_host_kv_write_only "${ST_DIR}/green")"
    GREEN3_EPS="${TMP_DIR}/green3_eps.txt"
    extract_model_entrypoints "${ST_DIR}/green/src" > "${GREEN3_EPS}"
    GREEN3_UNWIRED="$(check_model_entrypoints_unwired "${ST_DIR}/green/src" "${GREEN3_EPS}")"
    if [[ -n "${GREEN1_HITS}" || -n "${GREEN2_HITS}" || ! -s "${GREEN3_EPS}" || -n "${GREEN3_UNWIRED}" ]]; then
        echo "SELF-TEST FAIL: watchdog false-positive on clean positive control" >&2
        exit 1
    fi
    # Sabotage Arm 4 (Check 7): contradictory DFlash2/replay/tool-delta gate
    mkdir -p "${ST_DIR}/arm4/src/model" "${ST_DIR}/arm4/src/scheduler" "${ST_DIR}/arm4/src/server"
    cat > "${ST_DIR}/arm4/src/model/qwen4_forward.v" <<'EOF'
if !batch.dry_run && m.dflash_ready() && !batch.staged_gdn && bsz <= dflash_max_batch {
EOF
    cat > "${ST_DIR}/arm4/src/scheduler/scheduler.v" <<'EOF'
if cfg.suffix_replay_enabled && j.bandit.streak >= rcfg.gate_rounds {
EOF
    ARM4_HITS="$(check_contradictory_gates "${ST_DIR}/arm4/src")"
    if [[ -z "${ARM4_HITS}" ]]; then
        echo "SELF-TEST FAIL: Check 7 (contradictory gate watchdog) did not fire RED on sabotage input" >&2
        exit 1
    fi
    # Sabotage Arm 5 (Check 8): dead pub fn in module
    mkdir -p "${ST_DIR}/arm5/src/demo"
    cat > "${ST_DIR}/arm5/src/demo/dead.v" <<'EOF'
module demo
pub fn completely_unwired_dead_fn() int { return 42 }
EOF
    ARM5_OUT="${TMP_DIR}/arm5_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm5/src" "${ARM5_OUT}"
    if [[ ! -s "${ARM5_OUT}" ]]; then
        echo "SELF-TEST FAIL: Check 8 (whole-repo pub fn dead-code scanner) did not fire RED on sabotage input" >&2
        exit 1
    fi
    # Sabotage Arm 6 (Check 9): src/*/ module with 0 *_test.v files
    mkdir -p "${ST_DIR}/arm6/src/notest"
    cat > "${ST_DIR}/arm6/src/notest/foo.v" <<'EOF'
module notest
pub fn foo() int { return 1 }
EOF
    ARM6_HITS="$(check_module_test_coverage "${ST_DIR}/arm6/src")"
    if [[ -z "${ARM6_HITS}" ]]; then
        echo "SELF-TEST FAIL: Check 9 (module test coverage watchdog) did not fire RED on 0-test module" >&2
        exit 1
    fi
    # Nested Arm 6b: child subpkg with 0 tests despite parent test; Arm 11b: nested import matching
    mkdir -p "${ST_DIR}/arm6b/src/parent/child"
    printf 'module parent\nfn test_p() {}\n' > "${ST_DIR}/arm6b/src/parent/p_test.v"
    printf 'module child\npub fn orphan() int { return 1 }\n' > "${ST_DIR}/arm6b/src/parent/child/c.v"
    if [[ "$(check_module_test_coverage "${ST_DIR}/arm6b/src")" != *"src/parent/child"* ]]; then
        echo "SELF-TEST FAIL: Arm 6b nested 0-test subpkg did not fire RED" >&2
        exit 1
    fi
    mkdir -p "${ST_DIR}/arm11b/src/server/http" "${ST_DIR}/arm11b/src/other/http" "${ST_DIR}/arm11b/src/app"
    printf 'module http\npub fn live_srv() int { return 1 }\npub fn dead_srv() int { return 2 }\n' > "${ST_DIR}/arm11b/src/server/http/h.v"
    printf 'module http\npub fn dead_srv() int { return 3 }\n' > "${ST_DIR}/arm11b/src/other/http/o.v"
    printf 'module app\nimport server.http\npub fn run() int { return http.live_srv() }\n' > "${ST_DIR}/arm11b/src/app/a.v"
    printf 'module main\nimport other.http\nfn main() { _ = http.dead_srv() }\n' > "${ST_DIR}/arm11b/src/main.v"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm11b/src" "${TMP_DIR}/arm11b_unwired.txt"
    if zw_file_line_prefix "${TMP_DIR}/arm11b_unwired.txt" $'server/http\tlive_srv\t'; then
        echo "SELF-TEST FAIL: Arm 11b nested import server.http falsely flagged live_srv" >&2
        exit 1
    fi
    if ! zw_file_line_prefix "${TMP_DIR}/arm11b_unwired.txt" $'server/http\tdead_srv\t'; then
        echo "SELF-TEST FAIL: Arm 11b other.http masked dead server/http.dead_srv" >&2
        exit 1
    fi
    # Sabotage Arm 7 (Check 8): dead private fn in module (0 non-test callers)
    mkdir -p "${ST_DIR}/arm7/src/demo"
    cat > "${ST_DIR}/arm7/src/demo/dead_priv.v" <<'EOF'
module demo
fn completely_unwired_private_fn() int { return 7 }
EOF
    ARM7_OUT="${TMP_DIR}/arm7_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm7/src" "${ARM7_OUT}"
    if [[ ! -s "${ARM7_OUT}" ]]; then
        echo "SELF-TEST FAIL: Check 8 (whole-repo fn dead-code scanner) did not fire RED on dead private fn sabotage" >&2
        exit 1
    fi
    # Sabotage Arm 8 (Check 8 anti-evasion): error-string / comment mentions must NOT mask unwired fn
    mkdir -p "${ST_DIR}/arm8/src/demo"
    cat > "${ST_DIR}/arm8/src/demo/masked_by_strings.v" <<'EOF'
module demo
pub fn store_residual_unwired() ! {
	return error("store_residual_unwired: not implemented")
}
pub fn log_only_single_quoted() string {
	/* log_only_single_quoted() */
	return 'log_only_single_quoted(): ok'
}
pub fn real_called_helper() int { return 9 }
pub fn caller() int {
	return real_called_helper()
}
EOF
    ARM8_OUT="${TMP_DIR}/arm8_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm8/src" "${ARM8_OUT}"
    if ! zw_file_span "${ARM8_OUT}" $'\tstore_residual_unwired\t'; then
        echo "SELF-TEST FAIL: Arm 8 double-quoted string masked unwired fn store_residual_unwired" >&2
        exit 1
    fi
    if ! zw_file_span "${ARM8_OUT}" $'\tlog_only_single_quoted\t'; then
        echo "SELF-TEST FAIL: Arm 8 single-quoted string/block comment masked unwired fn log_only_single_quoted" >&2
        exit 1
    fi
    if zw_file_span "${ARM8_OUT}" $'\treal_called_helper\t'; then
        echo "SELF-TEST FAIL: Arm 8 false-positive flagged real called fn real_called_helper" >&2
        exit 1
    fi
    # Sabotage Arm 9 (Check 8 parser accuracy): V backtick rune literals & ${...} interpolation
    mkdir -p "${ST_DIR}/arm9/src/demo"
    cat > "${ST_DIR}/arm9/src/demo/runes_and_interp.v" <<'EOF'
module demo
pub fn after_backtick_dq() int { return 1 }
pub fn after_backtick_sq() int { return 2 }
pub fn interp_sq_fn() string { return 'a' }
pub fn interp_dq_fn() string { return 'b' }
pub fn plain_str_unwired() string { return 'plain_str_unwired()' }
pub fn rune_caller(c u8) string {
	if c == `"` { _ = after_backtick_dq() }
	if c == `'` { _ = after_backtick_sq() }
	s1 := 'prefix ${interp_sq_fn()} suffix'
	s2 := "prefix ${interp_dq_fn()} suffix"
	return s1 + s2
}
EOF
    ARM9_OUT="${TMP_DIR}/arm9_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm9/src" "${ARM9_OUT}"
    for should_be_live in after_backtick_dq after_backtick_sq interp_sq_fn interp_dq_fn; do
        if zw_file_span "${ARM9_OUT}" $'\t'"${should_be_live}"$'\t'; then
            echo "SELF-TEST FAIL: Arm 9 false-positive flagged live fn ${should_be_live}" >&2
            cat "${ARM9_OUT}" >&2
            exit 1
        fi
    done
    if ! zw_file_span "${ARM9_OUT}" $'\tplain_str_unwired\t'; then
        echo "SELF-TEST FAIL: Arm 9 plain string masked unwired fn plain_str_unwired" >&2
        exit 1
    fi
    # Sabotage Arm 10 (Check 8 anti-evasion): self-recursive dead fn must NOT evade <=1
    mkdir -p "${ST_DIR}/arm10/src/demo"
    cat > "${ST_DIR}/arm10/src/demo/self_rec.v" <<'EOF'
module demo
pub fn dead_self_recursive(n int) int {
	if n <= 0 { return 0 }
	return dead_self_recursive(n - 1)
}
EOF
    ARM10_OUT="${TMP_DIR}/arm10_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm10/src" "${ARM10_OUT}"
    if ! zw_file_span "${ARM10_OUT}" $'\tdead_self_recursive\t'; then
        echo "SELF-TEST FAIL: Arm 10 self-recursive dead fn evaded dead-code scanner" >&2
        exit 1
    fi
    # Sabotage Arm 11 (Check 8 scoping): same-name method on unrelated receiver/module must NOT mask dead method
    mkdir -p "${ST_DIR}/arm11/src/alpha" "${ST_DIR}/arm11/src/beta"
    cat > "${ST_DIR}/arm11/src/alpha/alpha.v" <<'EOF'
module alpha
pub struct Alpha { x int }
pub fn (a Alpha) shared_reset() int { return a.x }
EOF
    cat > "${ST_DIR}/arm11/src/beta/beta.v" <<'EOF'
module beta
pub struct Beta { y int }
pub fn (b Beta) shared_reset() int { return b.y }
pub fn call_beta() int {
	b := Beta{ y: 1 }
	return b.shared_reset()
}
EOF
    ARM11_OUT="${TMP_DIR}/arm11_unwired.txt"
    scan_repo_pub_fn_unwired "${ST_DIR}/arm11/src" "${ARM11_OUT}"
    if ! zw_file_line_prefix "${ARM11_OUT}" $'alpha\tshared_reset\t'; then
        echo "SELF-TEST FAIL: Arm 11 unrelated Beta.shared_reset masked dead Alpha.shared_reset" >&2
        cat "${ARM11_OUT}" >&2
        exit 1
    fi
    if zw_file_line_prefix "${ARM11_OUT}" $'beta\tshared_reset\t'; then
        echo "SELF-TEST FAIL: Arm 11 false-positive flagged live Beta.shared_reset" >&2
        exit 1
    fi
    # Sabotage Arm 12 (4d): comment-split and multi-line cudaMallocManaged
    mkdir -p "${ST_DIR}/arm12/cuda"
    cat > "${ST_DIR}/arm12/cuda/bad_managed.cu" <<'EOF'
void bad1() {
    cudaMallocManaged /* comment split */
        (&p, 16);
}
void ok_comment() {
    // cudaMallocManaged(&p, 16);
    /* cudaMallocManaged(&p, 16); */
}
EOF
    ARM12_HITS="$(check_cuda_malloc_managed "${ST_DIR}/arm12/cuda")"
    if [[ -z "${ARM12_HITS}" ]]; then
        echo "SELF-TEST FAIL: Arm 12 comment-split/multi-line cudaMallocManaged watchdog did not fire RED" >&2
        exit 1
    fi
    echo "=== check_zero_unwired.sh --self-test ==="
    echo "  [PASS] Arm 1 (empty-struct dispatch sabotage): RED fired as expected"
    echo "  [PASS] Arm 2 (HostKvStreamPool write-only sabotage): RED fired as expected"
    echo "  [PASS] Arm 3 (Check 6 test-only wired model entrypoint sabotage): RED fired as expected"
    echo "  [PASS] Arm 4 (Check 7 contradictory gate sabotage): RED fired as expected"
    echo "  [PASS] Arm 5 (Check 8 whole-repo dead pub fn sabotage): RED fired as expected"
    echo "  [PASS] Arm 6 (Check 9 0-test module sabotage): RED fired as expected"
    echo "  [PASS] Arm 7 (Check 8 whole-repo dead private fn sabotage): RED fired as expected"
    echo "  [PASS] Arm 8 (Check 8 string/comment anti-evasion): RED on masked fns, GREEN on real call"
    echo "  [PASS] Arm 9 (Check 8 backtick rune literals + \${...} interp): GREEN on live calls, RED on plain string"
    echo "  [PASS] Arm 10 (Check 8 self-recursive dead fn anti-evasion): RED fired as expected"
    echo "  [PASS] Arm 11 (Check 8 per-receiver/module method scoping): RED on dead Alpha, GREEN on live Beta"
    echo "  [PASS] Arm 12 (4d multi-line/comment-split cudaMallocManaged): RED fired as expected"
    echo "  [PASS] Positive control (populated dispatch + read/write pool + prod-wired model): GREEN"
    echo "VERDICT: SELF-TEST GREEN"
    exit 0
fi

# Delegate heavy repo scan to mmap-backed build/bin/es_gate_scan (zero-unwired).
# shellcheck source=lib/gate_helpers/ensure_gate_scan.sh
source "${REPO_ROOT}/scripts/lib/gate_helpers/ensure_gate_scan.sh"
if [[ -f "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]]; then
    # shellcheck source=lib/gate_helpers/gate_cache.sh
    source "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh"
fi

ZW_SCAN_ARGS=()
if [[ "${REPORT_ONLY}" -eq 1 ]]; then
    ZW_SCAN_ARGS+=(--report-only)
fi
if [[ "${JSON_OUT}" -eq 1 ]]; then
    ZW_SCAN_ARGS+=(--json)
fi

ZW_CACHE_HASH=""
if [[ -z "${LIVE_COVERAGE_URL}" && -f "${REPO_ROOT}/scripts/lib/gate_helpers/gate_cache.sh" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
    ZW_SELF_HASH="$(
        {
            if declare -F gate_cache_emit_sh_source_closure_nul >/dev/null 2>&1; then
                gate_cache_emit_sh_source_closure_nul "${REPO_ROOT}" "scripts/check_zero_unwired.sh"
            else
                printf '%s\0' \
                    "scripts/check_zero_unwired.sh" \
                    "scripts/lib/gate_helpers/zero_unwired_cuda_managed_scan.sh" \
                    "scripts/lib/gate_helpers/ensure_gate_scan.sh" \
                    "scripts/lib/gate_helpers/gate_cache.sh" \
                    "scripts/lib/verify_cov/cpu_budget.sh"
            fi
            [[ -f "${REPO_ROOT}/scripts/gates/data/knob_runtime_manifest.txt" ]] && printf '%s\0' "scripts/gates/data/knob_runtime_manifest.txt"
            [[ -f "${ES_GATE_SCAN}" ]] && printf '%s\0' "${ES_GATE_SCAN}"
        } | gate_cache_hash_nul_stdin "${REPO_ROOT}" "zero_unwired_self_v1"
    )" || ZW_SELF_HASH=""
    if [[ -n "${ZW_SELF_HASH}" ]]; then
        ZW_CACHE_HASH="$(
            (
                cd "${REPO_ROOT}"
                find kernels/include -type f -name '*.h' -print0
                find kernels/cuda -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' -o -name '*.cpp' -o -name '*.hpp' \) -print0
                find src -type f -name '*.v' -print0
                find scripts -maxdepth 1 -type f -name '*.sh' -print0
                find src kernels scripts tests -type f -name '*.py' -print0
            ) | gate_cache_hash_nul_stdin "${REPO_ROOT}" "zero_unwired:${ZW_SELF_HASH}:ro=${REPORT_ONLY}:j=${JSON_OUT}"
        )" || ZW_CACHE_HASH=""
    fi
fi

# Check 10: Real compiled/runtime config & knob behavioral verification (never lexical-only).
run_runtime_config_knob_verification() {
    local repo_root="$1"
    local work_tmp="$2"
    local -a suites=()
    local cand
    for cand in \
        "src/config/runtime_config_test.v" \
        "src/config/runtime_config_perf_knobs_test.v" \
        "src/config/feature_flags_validation_test.v" \
        "src/integration/runtime_knob_wiring_test.v"; do
        [[ -f "${repo_root}/${cand}" ]] && suites+=("${cand}")
    done
    if [[ "${#suites[@]}" -eq 0 ]]; then
        echo "FAIL [runtime_config_knobs] no runtime config/knob test suites found" >&2
        return 1
    fi
    local knob_manifest="${repo_root}/scripts/gates/data/knob_runtime_manifest.txt"
    local knob_hash=""
    if declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        local meta=""
        meta="$(gate_cache_hash_files "${repo_root}" \
            "scripts/check_zero_unwired.sh" \
            "scripts/lib/gate_helpers/gate_cache.sh" \
            "scripts/gates/data/knob_runtime_manifest.txt")" || meta=""
        if [[ -n "${meta}" ]]; then
            local -a pkg_roots=("src/config")
            [[ -f "${repo_root}/src/integration/runtime_knob_wiring_test.v" ]] && pkg_roots+=("src/integration")
            knob_hash="$(gate_cache_emit_v_pkg_closure_nul "${repo_root}" "${pkg_roots[@]}" | \
                gate_cache_hash_nul_stdin "${repo_root}" "zw_runtime_knobs_v1:${meta}")" || knob_hash=""
            if [[ -n "${knob_hash}" ]] && gate_cache_try_hit "${repo_root}" "zw_runtime_knobs" "${knob_hash}"; then
                return 0
            fi
        fi
    fi

    local v_bin=""
    if [[ -n "${V:-}" && -x "${V}" ]]; then v_bin="${V}"
    elif command -v v >/dev/null 2>&1; then v_bin="$(command -v v)"
    elif [[ -x "${HOME}/.local/bin/v" ]]; then v_bin="${HOME}/.local/bin/v"
    else echo "FAIL [runtime_config_knobs] V compiler not found" >&2; return 1; fi

    local cc_mode="gcc_o0" v_real="" v_dir=""
    v_real="$(readlink -f "${v_bin}" 2>/dev/null || printf '%s' "${v_bin}")"
    v_dir="$(dirname "${v_real}")"
    [[ -x "${v_dir}/thirdparty/tcc/tcc.exe" ]] && cc_mode="tcc"

    local cache_base="/tmp"
    if [[ -w /dev/shm ]]; then
        cache_base="/dev/shm"
    elif [[ -n "${TMPDIR:-}" ]]; then
        cache_base="${TMPDIR}"
    fi
    local vcache="${V3CACHE:-${cache_base}/es_vcache_$(id -u)}"
    local receipt_dir="${work_tmp}/knob_receipts"
    local run_out="${work_tmp}/knob_run.out"
    local payload="${work_tmp}/knob_payload.out"
    mkdir -p "${vcache}" "${receipt_dir}" "${work_tmp}/knob_logs"

    local list_file="${work_tmp}/knob_suites.list"
    local runner_bin="${repo_root}/build/bin/es_test_runner"
    local knob_jobs=""
    knob_jobs="$(esv_max_cpu_jobs)"
    local suite_cache_root="${repo_root}/.v3cache/gate_receipts"
    local knob_shared_dir="" knob_shared_h="" reused_srv=0
    local -a run_suites=("${suites[@]}")
    if [[ -f "${repo_root}/src/integration/runtime_knob_wiring_test.v" ]] && declare -F gate_cache_hash_nul_stdin >/dev/null 2>&1; then
        local ks_base="" v_real_ks="" v_dig_ks="ABSENT" r_dig_ks="ABSENT" ks_meta=""
        ks_base="$(gate_cache_hash_files "${repo_root}" "scripts/gates/data/knob_runtime_manifest.txt")" || ks_base=""
        if [[ -n "${ks_base}" ]]; then
            v_real_ks="$(readlink -f "${v_bin}" 2>/dev/null || printf '%s' "${v_bin}")"
            if [[ -f "${v_real_ks}" ]]; then
                local _vd=""
                _vd="$(sha256sum "${v_real_ks}" 2>/dev/null)" || _vd=""
                v_dig_ks="${_vd%% *}"
                [[ -z "${v_dig_ks}" ]] && v_dig_ks="ABSENT"
            fi
            if [[ -f "${runner_bin}" ]]; then
                local _rd=""
                _rd="$(sha256sum "${runner_bin}" 2>/dev/null)" || _rd=""
                r_dig_ks="${_rd%% *}"
                [[ -z "${r_dig_ks}" ]] && r_dig_ks="ABSENT"
            fi
            ks_meta="$(printf '%s:v=%s:runner=%s\n' "${ks_base}" "${v_dig_ks}" "${r_dig_ks}" | sha256sum)" || ks_meta=""
            ks_meta="${ks_meta%% *}"
            if [[ -n "${ks_meta}" ]]; then
                knob_shared_h="$(gate_cache_emit_v_pkg_closure_nul "${repo_root}" "src/integration/runtime_knob_wiring_test.v" \
                    | gate_cache_hash_nul_stdin "${repo_root}" "rbg_knob_shared_v1:${ks_meta}:${cc_mode}" 2>/dev/null || printf '')"
                [[ -n "${knob_shared_h}" ]] && knob_shared_dir="${suite_cache_root}/rbg_knob_shared_${knob_shared_h}"
            fi
        fi
    fi
    if [[ -n "${knob_shared_dir}" ]] && command -v flock >/dev/null 2>&1; then
        mkdir -p "${repo_root}/.v3cache"
        exec 8>"${repo_root}/.v3cache/.rbg_knob_exec.lock"
        ZW_KNOB_LOCK_HELD=1
        if ! flock -w 30 8; then
            echo "FAIL [runtime_config_knobs] timed out waiting 30s for .rbg_knob_exec.lock" >&2
            return 1
        fi
    fi
    if [[ -n "${knob_shared_dir}" && -f "${knob_shared_dir}/.verified" ]]; then
        local _krf=""
        for _krf in "${knob_shared_dir}"/*.receipt; do
            [[ -f "${_krf}" ]] && cp -f "${_krf}" "${receipt_dir}/shared__$(basename "${_krf}")"
        done
        local -a filtered_suites=()
        local _sf=""
        for _sf in "${suites[@]}"; do
            if [[ "${_sf}" != "src/integration/runtime_knob_wiring_test.v" ]]; then
                filtered_suites+=("${_sf}")
            fi
        done
        run_suites=("${filtered_suites[@]}")
        reused_srv=1
    fi
    local rc=0
    if [[ "${#run_suites[@]}" -gt 0 ]]; then
        printf '%s\n' "${run_suites[@]}" > "${list_file}"
        if [[ -x "${runner_bin}" ]]; then
            set +e
            ESV_BEHAVIORAL_RECEIPT_DIR="${receipt_dir}" "${runner_bin}" \
                --repo "${repo_root}" --mode cpu --list "${list_file}" \
                --v-bin "${v_bin}" --vcache "${vcache}" --cache-dir "${repo_root}/.v3cache/test_bins" \
                --work-tmp "${work_tmp}/knob_logs" --fail-fast "${work_tmp}/knob_ff" \
                --jobs "${knob_jobs}" --run-jobs "${knob_jobs}" --cc-mode "${cc_mode}" --timeout 30 --slow-ms 5000 > "${run_out}" 2>&1 8>&-
            rc=$?
            set -e
        else
            local -a cc_flags=()
            [[ "${cc_mode}" == "tcc" ]] && cc_flags=(-cc tcc)
            mkdir -p "${work_tmp}/knob_vtmp"
            set +e
            (cd "${repo_root}" && ESV_BEHAVIORAL_RECEIPT_DIR="${receipt_dir}" \
                VTMP="${work_tmp}/knob_vtmp" V3CACHE="${vcache}" VJOBS="${knob_jobs}" \
                "${v_bin}" "${cc_flags[@]}" -enable-globals -path "src:tools:@vlib:@vmodules" test -timeout 30 "${run_suites[@]}") > "${run_out}" 2>&1 8>&-
            rc=$?
            set -e
        fi
    fi
    if [[ "${rc}" -eq 0 && "${reused_srv}" -eq 0 && -n "${knob_shared_dir}" ]]; then
        local ks_tmp="${knob_shared_dir}.tmp.$$"
        rm -rf "${ks_tmp}"
        mkdir -p "${ks_tmp}"
        local _krf2=""
        for _krf2 in "${receipt_dir}"/*.receipt; do
            [[ -f "${_krf2}" ]] && cp -f "${_krf2}" "${ks_tmp}/$(basename "${_krf2}")"
        done
        printf 'ok\n' > "${ks_tmp}/.verified"
        rm -rf "${knob_shared_dir}"
        mkdir -p "${suite_cache_root}"
        mv -f "${ks_tmp}" "${knob_shared_dir}"
        local _old_ks=""
        for _old_ks in "${suite_cache_root}/rbg_knob_shared_"*; do
            [[ -d "${_old_ks}" ]] || continue
            if [[ "${_old_ks}" != "${knob_shared_dir}" && "${_old_ks}" != *.tmp.* ]]; then
                rm -rf "${_old_ks}"
            fi
        done
    fi
    if [[ "${ZW_KNOB_LOCK_HELD}" -eq 1 ]]; then
        flock -u 8 2>/dev/null || :
        exec 8>&- 2>/dev/null || :
        ZW_KNOB_LOCK_HELD=0
    fi
    if [[ "${rc}" -ne 0 ]]; then
        echo "FAIL [runtime_config_knobs] runtime config/knob suites failed (rc=${rc})" >&2
        tail -n 30 "${run_out}" >&2
        return 1
    fi
    local manifest_msg="manifest=absent"
    if [[ -f "${knob_manifest}" ]]; then
        local expected="" actual="" missing="" exp_cnt=0 miss_cnt=0
        expected="$(awk '!/^[[:space:]]*#/ && NF > 0 { gsub(/^[[:space:]]+|[[:space:]]+$/, ""); print }' "${knob_manifest}" | LC_ALL=C sort -u)"
        exp_cnt="$(printf '%s\n' "${expected}" | awk 'NF > 0 { n++ } END { print n + 0 }')"
        if [[ "${exp_cnt}" -gt 0 ]]; then
            local -a rfiles=()
            local rf
            for rf in "${receipt_dir}"/*.receipt; do [[ -f "${rf}" ]] && rfiles+=("${rf}"); done
            if [[ "${#rfiles[@]}" -gt 0 ]]; then
                actual="$(awk -F'|' '$1 == "PASS" && $2 == "knob" && NF >= 4 && length($3) > 0 { print $3 }' "${rfiles[@]}" | LC_ALL=C sort -u)"
            fi
            missing="$(LC_ALL=C comm -23 <(printf '%s\n' "${expected}") <(printf '%s\n' "${actual}") | awk 'NF > 0')"
            miss_cnt="$(printf '%s\n' "${missing}" | awk 'NF > 0 { n++ } END { print n + 0 }')"
            if [[ "${miss_cnt}" -gt 0 ]]; then
                echo "FAIL [runtime_config_knobs] missing ${miss_cnt}/${exp_cnt} knob runtime receipts: $(printf '%s\n' "${missing}" | head -n 10 | paste -sd ',' -)" >&2
                return 1
            fi
            manifest_msg="knob_receipts=${exp_cnt}/${exp_cnt}"
        fi
    fi
    printf 'PASS [runtime_config_knobs] executed %d live config/knob suite(s) (%s)\n' "${#suites[@]}" "${manifest_msg}" > "${payload}"
    cat "${payload}"
    if [[ -n "${knob_hash}" ]] && declare -F gate_cache_store >/dev/null 2>&1; then
        gate_cache_store "${repo_root}" "zw_runtime_knobs" "${knob_hash}" "${payload}"
    fi
    return 0
}

ZW_RC=0
ZW_OUT="${TMP_DIR}/zw.out"
if [[ -n "${ZW_CACHE_HASH}" && "${JSON_OUT}" -eq 0 && -z "${LIVE_COVERAGE_URL}" ]] && gate_cache_try_hit "${REPO_ROOT}" "zero_unwired_top" "${ZW_CACHE_HASH}"; then
    exit 0
fi
if [[ -n "${ZW_CACHE_HASH}" ]] && gate_cache_try_hit "${REPO_ROOT}" "zero_unwired_gate" "${ZW_CACHE_HASH}" > "${ZW_OUT}"; then
    cat "${ZW_OUT}"
    ZW_RC=0
else
    "${ES_GATE_SCAN}" zero-unwired "${REPO_ROOT}" "${ZW_SCAN_ARGS[@]}" > "${ZW_OUT}" || ZW_RC=$?
    cat "${ZW_OUT}"
    if [[ "${ZW_RC}" -eq 0 && -n "${ZW_CACHE_HASH}" && -z "${LIVE_COVERAGE_URL}" ]]; then
        gate_cache_store "${REPO_ROOT}" "zero_unwired_gate" "${ZW_CACHE_HASH}" "${ZW_OUT}"
    fi
fi

if [[ "${ZW_RC}" -eq 0 && "${JSON_OUT}" -eq 0 ]]; then
    ZW_KNOB_OUT="${TMP_DIR}/zw_knob.out"
    if ! run_runtime_config_knob_verification "${REPO_ROOT}" "${TMP_DIR}" > "${ZW_KNOB_OUT}"; then
        cat "${ZW_KNOB_OUT}"
        if [[ "${REPORT_ONLY}" -eq 0 ]]; then ZW_RC=1; fi
    else
        cat "${ZW_KNOB_OUT}"
        if [[ -n "${ZW_CACHE_HASH}" && -z "${LIVE_COVERAGE_URL}" ]]; then
            ZW_TOP_OUT="${TMP_DIR}/zw_top.out"
            cat "${ZW_OUT}" "${ZW_KNOB_OUT}" > "${ZW_TOP_OUT}"
            gate_cache_store "${REPO_ROOT}" "zero_unwired_top" "${ZW_CACHE_HASH}" "${ZW_TOP_OUT}"
        fi
    fi
fi

# Optional live kernel-coverage watchdog (--live-coverage <BASE_URL>)
if [[ -n "${LIVE_COVERAGE_URL}" ]]; then
    COV_JSON="${TMP_DIR}/live_cov.json"
    COV_CODE="$(curl -sS --max-time 15 -o "${COV_JSON}" -w '%{http_code}' "${LIVE_COVERAGE_URL%/}/debug/kernel-coverage" || printf '000')"
    if [[ "${COV_CODE}" != "200" ]]; then
        printf '  [FAIL] live kernel-coverage HTTP %s from %s\n' "${COV_CODE}" "${LIVE_COVERAGE_URL}" >&2
        if [[ "${REPORT_ONLY}" -eq 0 ]]; then ZW_RC=1; fi
    else
        LIVE_FAULTS="$(jq -r 'if (type == "object") and has("faulted_jobs") and (.faulted_jobs | type == "number" and floor == .) then (.faulted_jobs | tostring) else -1 end' "${COV_JSON}" 2>/dev/null || echo -1)"
        LIVE_GMISS="$(jq -r 'if (type == "object") and has("graph_misses") and (.graph_misses | type == "number" and floor == .) then (.graph_misses | tostring) else -1 end' "${COV_JSON}" 2>/dev/null || echo -1)"
        if [[ "${LIVE_FAULTS}" != "0" || "${LIVE_GMISS}" != "0" ]]; then
            printf '  [FAIL] live kernel-coverage unhealthy: faulted_jobs=%s graph_misses=%s\n' "${LIVE_FAULTS}" "${LIVE_GMISS}" >&2
            if [[ "${REPORT_ONLY}" -eq 0 ]]; then ZW_RC=1; fi
        fi
    fi
fi

exit "${ZW_RC}"
