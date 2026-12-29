#!/usr/bin/env bash
# make_autodep_gate.sh — Verifies A2-B2 (every -MD/-MMD rule compiles 1 TU and
# header changes trigger make rebuild via -W) and A3-#107 (single-owner TU rule:
# no .c/.cu source is explicitly listed across multiple distinct object targets).
set -euo pipefail

trap 'rc=$?; echo "ERROR: ${BASH_SOURCE[0]}:${LINENO}: command failed (rc=${rc}): ${BASH_COMMAND}" >&2; exit ${rc}' ERR

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
REPO_ROOT="${DEFAULT_REPO_ROOT}"
SELF_TEST=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            [[ $# -ge 2 && -n "$2" ]] || { echo "FATAL: --repo requires a path" >&2; exit 2; }
            REPO_ROOT="$2"
            shift 2 ;;
        --self-test)
            SELF_TEST=1
            shift ;;
        -h|--help)
            echo "Usage: make_autodep_gate.sh [--repo <path>] [--self-test]"
            exit 0 ;;
        *)
            echo "FATAL: unknown option: $1" >&2
            exit 2 ;;
    esac
done

check_makefile() {
    local root="$1"
    local mk="${root}/Makefile"
    [[ -f "${mk}" ]] || { echo "FAIL [make_autodep]: missing ${mk}" >&2; return 1; }

    local failed=0
    local md_res=""
    md_res="$(awk '
        BEGIN { rules = 0; bad = 0 }
        /^[[:space:]]*#/ { next }
        {
            line = $0
            start_nr = NR
            while (sub(/\\$/, "", line) && (getline nextl) > 0) {
                line = line " " nextl
            }
            if (line ~ /(^|[[:space:]])-M(M)?D([[:space:]]|$)/) {
                rules++
                single_ok = (line ~ /-c[[:space:]]+\$</)
                direct_ok = (line ~ /-o[[:space:]]+\$@/)
                atomic_ok = (line ~ /-MT[[:space:]]+\$@([[:space:]]|$)/ && line ~ /-o[[:space:]]+"?\$\$objtmp"?([[:space:]]|$)/ && line ~ /mv[[:space:]]+-Tf[[:space:]]+"?\$\$objtmp"?[[:space:]]+"?\$@"?/)
                if (atomic_ok && line ~ /-MF[[:space:]]+"?\$\$dtmp"?([[:space:]]|$)/) {
                    if (line !~ /mv[[:space:]]+-Tf[[:space:]]+"?\$\$dtmp"?[[:space:]]+"?\$\(@:\.o=\.d\)"?/) {
                        atomic_ok = 0
                    }
                }
                if (!single_ok || !(direct_ok || atomic_ok)) {
                    printf "BAD_MD_RULE:%d:%s\n", start_nr, line
                    bad++
                }
                if (line ~ /\$\([A-Z_]*SRCS\)/) {
                    printf "MULTI_TU_MD_RULE:%d:%s\n", start_nr, line
                    bad++
                }
            }
        }
        END {
            printf "SUMMARY:%d:%d\n", rules, bad
        }
    ' "${mk}")"
    local md_rules=0 md_bad=0 line=""
    while IFS= read -r line; do
        case "${line}" in
            BAD_MD_RULE:*|MULTI_TU_MD_RULE:*)
                echo "FAIL [make_autodep:1-tu] ${line}" >&2
                failed=1 ;;
            SUMMARY:*)
                IFS=':' read -r _ md_rules md_bad <<< "${line}" ;;
        esac
    done <<< "${md_res}"
    if [[ "${md_rules}" -eq 0 ]]; then
        echo "FAIL [make_autodep:1-tu] found 0 -MD/-MMD rules in ${mk}" >&2
        failed=1
    fi

    # A3-#107 single-owner TU check: detect any explicit .c/.cu filename listed in >1
    # distinct object-variable assignment (ignoring mutually exclusive ifeq/else branches).
    local dup_res=""
    dup_res="$(awk '
        /^[[:space:]]*#/ { next }
        /^[[:space:]]*ifeq[[:space:]]/ { depth++; branch[depth] = "then"; next }
        /^[[:space:]]*ifneq[[:space:]]/ { depth++; branch[depth] = "then"; next }
        /^[[:space:]]*else([[:space:]]|$)/ { if (depth > 0) branch[depth] = "else"; next }
        /^[[:space:]]*endif([[:space:]]|$)/ { if (depth > 0) depth--; next }
        /^[A-Za-z_][A-Za-z0-9_]*[[:space:]]*(:=|\+=|=)/ {
            lhs = $1
            if (lhs !~ /(OBJS|SRCS)$/) next
            btag = ""
            for (d = 1; d <= depth; d++) btag = btag "/" d ":" branch[d]
            line = $0
            sub(/^[^=]*=/, "", line)
            n = split(line, toks, /[[:space:]]+/)
            for (i = 1; i <= n; i++) {
                t = toks[i]
                if (t ~ /[(*$?]/) continue
                if (t ~ /\.(cu|c)$/) {
                    key = btag "|" t
                    if ((key in owner) && owner[key] != lhs) {
                        printf "DUP_TU:%s:%s:%s:%d\n", t, owner[key], lhs, NR
                    } else {
                        owner[key] = lhs
                    }
                }
            }
        }
    ' "${mk}")"
    if [[ -n "${dup_res}" ]]; then
        while IFS= read -r line; do
            echo "FAIL [make_autodep:single-owner-tu] ${line}" >&2
        done <<< "${dup_res}"
        failed=1
    fi

    # A2-B2 live depfile sanity: check empty dep rules exist for CUDA_DEPS / CUDA_TEST_DEPS if declared.
    local has_cuda_deps=0 has_cuda_deps_empty=0
    if grep -q '^CUDA_DEPS[[:space:]]*:=' "${mk}"; then
        has_cuda_deps=1
        if grep -qE '^\$\(CUDA_DEPS\):[[:space:]]*;' "${mk}"; then
            has_cuda_deps_empty=1
        fi
        if [[ "${has_cuda_deps_empty}" -eq 0 ]]; then
            echo "FAIL [make_autodep:empty-dep-rule] missing \$(CUDA_DEPS): ; in ${mk}" >&2
            failed=1
        fi
    fi

    if [[ "${failed}" -ne 0 ]]; then
        echo "VERDICT: RED" >&2
        return 1
    fi
    echo "PASS [make_autodep] md_rules=${md_rules} single_owner_tu=0 cuda_deps_guard=${has_cuda_deps_empty}"
    return 0
}

_TMP_CLEAN_DIR=""
trap 'if [[ -n "${_TMP_CLEAN_DIR}" && -d "${_TMP_CLEAN_DIR}" ]]; then rm -rf "${_TMP_CLEAN_DIR}"; fi' EXIT

run_self_test() {
    _TMP_CLEAN_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es_make_autodep_st.XXXXXX")"
    local td="${_TMP_CLEAN_DIR}"

    # Positive control + live make -q -W <hdr> rebuild proof.
    local pos="${td}/pos"
    mkdir -p "${pos}"
    printf '#define VAL 1\n' > "${pos}/h.h"
    printf '#include "h.h"\nint f(void){return VAL;}\n' > "${pos}/a.c"
    cat > "${pos}/Makefile" <<'EOF'
CUDA_DEPS := a.d
a.o: a.c
	cc -MD -MP -MF $(@:.o=.d) -c $< -o $@
$(CUDA_DEPS): ;
-include $(CUDA_DEPS)
EOF
    check_makefile "${pos}" >/dev/null || { echo "SELF-TEST FAIL: positive control rejected" >&2; exit 1; }
    make -C "${pos}" -s a.o
    local q_clean=0 q_dirty=0
    set +e
    make -C "${pos}" -q a.o
    q_clean=$?
    make -C "${pos}" -q -W h.h a.o
    q_dirty=$?
    set -e
    if [[ "${q_clean}" -ne 0 || "${q_dirty}" -eq 0 ]]; then
        echo "SELF-TEST FAIL: make -q/-W autodep proof failed (clean=${q_clean} dirty=${q_dirty})" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [positive+make-q-W]: clean=0 dirty=${q_dirty}"

    # Sabotage 1: multi-TU -MD rule.
    local sab1="${td}/sab1"
    mkdir -p "${sab1}"
    cat > "${sab1}/Makefile" <<'EOF'
a.o: a.c b.c
	cc -MMD -MP -c $(SRCS) -o $@
EOF
    if check_makefile "${sab1}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: multi-TU -MMD sabotage was not rejected" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-multi-tu]: rejected RED"

    # Sabotage 2: duplicate TU ownership across two distinct targets (A3-#107).
    local sab2="${td}/sab2"
    mkdir -p "${sab2}"
    cat > "${sab2}/Makefile" <<'EOF'
A_SRCS := kernels/cuda/foo.cu
B_SRCS := kernels/cuda/foo.cu
a.o: a.c
	cc -MD -MP -MF $(@:.o=.d) -c $< -o $@
EOF
    if check_makefile "${sab2}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: duplicate TU ownership sabotage was not rejected" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-dup-tu]: rejected RED"

    # Sabotage 3: missing $(CUDA_DEPS): ; guard.
    local sab3="${td}/sab3"
    mkdir -p "${sab3}"
    cat > "${sab3}/Makefile" <<'EOF'
CUDA_DEPS := a.d
a.o: a.c
	cc -MD -MP -MF $(@:.o=.d) -c $< -o $@
EOF
    if check_makefile "${sab3}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: missing CUDA_DEPS empty rule sabotage was not rejected" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-empty-dep]: rejected RED"
    # Positive control (atomic -MT $@ + objtmp/dtmp rename).
    local pos_atom="${td}/pos_atom"
    mkdir -p "${pos_atom}"
    cat > "${pos_atom}/Makefile" <<'EOF'
CUDA_DEPS := a.d
a.o: a.c
	cc -MD -MP -MF "$$dtmp" -MT $@ -c $< -o "$$objtmp" && mv -Tf "$$objtmp" "$@" && mv -Tf "$$dtmp" "$(@:.o=.d)"
$(CUDA_DEPS): ;
-include $(CUDA_DEPS)
EOF
    check_makefile "${pos_atom}" >/dev/null || { echo "SELF-TEST FAIL: atomic -MT positive control rejected" >&2; exit 1; }
    echo "SELF-TEST PASS [positive-atomic-md]: accepted GREEN"

    # Sabotage 4: atomic objtmp rename missing -MT $@.
    local sab4="${td}/sab4"
    mkdir -p "${sab4}"
    cat > "${sab4}/Makefile" <<'EOF'
CUDA_DEPS := a.d
a.o: a.c
	cc -MD -MP -MF "$$dtmp" -c $< -o "$$objtmp" && mv -Tf "$$objtmp" "$@" && mv -Tf "$$dtmp" "$(@:.o=.d)"
$(CUDA_DEPS): ;
-include $(CUDA_DEPS)
EOF
    if check_makefile "${sab4}" >/dev/null 2>&1; then
        echo "SELF-TEST FAIL: atomic -MD rule missing -MT sabotage was not rejected" >&2
        exit 1
    fi
    echo "SELF-TEST PASS [sabotage-atomic-missing-mt]: rejected RED"

    # Positive control (multi-line backslash-continued atomic -MT $@ recipe).
    local pos_ml="${td}/pos_ml"
    mkdir -p "${pos_ml}"
    cat > "${pos_ml}/Makefile" <<'EOF'
CUDA_DEPS := a.d
a.o: a.c
	rc=0; cc -MD -MP -MF "$$dtmp" -MT $@ -c $< -o "$$objtmp" || rc=$$?; \
	if [ "$$rc" -eq 0 ]; then \
		mv -Tf "$$objtmp" "$@" && mv -Tf "$$dtmp" "$(@:.o=.d)" || rc=$$?; \
	fi; \
	exit "$$rc"
$(CUDA_DEPS): ;
-include $(CUDA_DEPS)
EOF
    check_makefile "${pos_ml}" >/dev/null || { echo "SELF-TEST FAIL: multiline atomic -MT positive control rejected" >&2; exit 1; }
    echo "SELF-TEST PASS [positive-multiline-atomic-md]: accepted GREEN"

    echo "VERDICT: SELF-TEST GREEN"
}

if [[ "${SELF_TEST}" -eq 1 ]]; then
    run_self_test
    exit 0
fi
check_makefile "${REPO_ROOT}"
