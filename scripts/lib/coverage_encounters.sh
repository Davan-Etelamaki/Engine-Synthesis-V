# coverage_encounters.sh — Pure-Bash/awk encounter extraction, #line mapping, and atomic JSON merge.
# Sourced by scripts/check_line_coverage.sh (do not execute directly).

# Extract per-file line and branch encounters from a gcov report file into TSV:
#   file \t covered_ranges_csv \t uncovered_ranges_csv \t covered_branches \t total_branches
# Accurately maps `#line <N> "<path>"`, `#line <N>`, and `# <N> "<path>"` directives from
# generated C back to `.v` (or other repo-relative) source paths and line numbers.
set -o pipefail
extract_gcov_encounters_tsv() {
    local gcov_file="$1"
    local default_rel="$2"
    local repo_root="$3"
    local out_tsv="$4"
    [[ -f "${gcov_file}" ]] || { echo "FATAL: missing gcov file for encounter extraction: ${gcov_file}" >&2; return 1; }

    awk -v default_rel="${default_rel}" -v repo_root="${repo_root}" '
        function sort_nums(arr, n,    gap, i, j, tmp) {
            gap = int(n / 2)
            while (gap > 0) {
                for (i = gap + 1; i <= n; i++) {
                    tmp = arr[i]
                    j = i
                    while (j > gap && arr[j - gap] > tmp) {
                        arr[j] = arr[j - gap]
                        j -= gap
                    }
                    arr[j] = tmp
                }
                gap = int(gap / 2)
            }
        }
        function sort_strs(arr, n,    gap, i, j, tmp) {
            gap = int(n / 2)
            while (gap > 0) {
                for (i = gap + 1; i <= n; i++) {
                    tmp = arr[i]
                    j = i
                    while (j > gap && arr[j - gap] > tmp) {
                        arr[j] = arr[j - gap]
                        j -= gap
                    }
                    arr[j] = tmp
                }
                gap = int(gap / 2)
            }
        }
        function normalize_path(raw, root,    p, r) {
            p = raw
            gsub(/\\+/, "/", p)
            gsub(/\/+/, "/", p)
            r = root
            gsub(/\/+/, "/", r)
            sub(/\/$/, "", r)
            if (r != "" && index(p, r "/") == 1) {
                p = substr(p, length(r) + 2)
            }
            while (index(p, "./") == 1) {
                p = substr(p, 3)
            }
            if (p == "" || substr(p, 1, 1) == "/" || substr(p, 1, 1) == "<") {
                return ""
            }
            if (p == ".." || p ~ /^\.\.\// || p ~ /\/\.\.\// || p ~ /\/\.\.$/) {
                return ""
            }
            return p
        }
        function compact_ranges(nums, n,    i, s, e, res, seg) {
            if (n <= 0) return ""
            res = ""
            s = nums[1]
            e = nums[1]
            for (i = 2; i <= n; i++) {
                if (nums[i] == e) continue
                if (nums[i] == e + 1) {
                    e = nums[i]
                } else {
                    seg = (s == e) ? sprintf("%d", s) : sprintf("%d-%d", s, e)
                    res = (res == "") ? seg : (res "," seg)
                    s = nums[i]
                    e = nums[i]
                }
            }
            seg = (s == e) ? sprintf("%d", s) : sprintf("%d-%d", s, e)
            res = (res == "") ? seg : (res "," seg)
            return res
        }
        BEGIN {
            cur_file = normalize_path(default_rel, repo_root)
            line_offset = 0
            last_branch_file = ""
            nf = 0
        }
        function touch_file(f) {
            if (f == "") return
            if (!(f in seen_file)) {
                seen_file[f] = 1
                nf++
                files[nf] = f
            }
        }
        {
            line = $0
            if (line ~ /^branch[ \t]+[0-9]+[ \t]+/) {
                if (last_branch_file != "") {
                    touch_file(last_branch_file)
                    br_tot[last_branch_file]++
                    if (match(line, /taken[ \t]+[0-9]+/)) {
                        tk = substr(line, RSTART, RLENGTH)
                        sub(/^taken[ \t]+/, "", tk)
                        if ((tk + 0) > 0) {
                            br_cov[last_branch_file]++
                        }
                    }
                }
                next
            }
            c1 = index(line, ":")
            if (c1 <= 0) next
            cnt_str = substr(line, 1, c1 - 1)
            rest = substr(line, c1 + 1)
            c2 = index(rest, ":")
            if (c2 <= 0) next
            lno_str = substr(rest, 1, c2 - 1)
            src_text = substr(rest, c2 + 1)

            gsub(/[ \t]/, "", cnt_str)
            gsub(/[ \t]/, "", lno_str)
            if (lno_str !~ /^[0-9]+$/) next
            c_lno = lno_str + 0
            if (c_lno <= 0) next

            # Detect #line <N> "<path>", #line <N>, or GCC linemarker # <N> "<path>".
            s = src_text
            sub(/^[ \t]+/, "", s)
            if (s ~ /^#[ \t]*line[ \t]+[0-9]+([ \t]+"[^"]+")?/ || s ~ /^#[ \t]+[0-9]+[ \t]+"[^"]+"/) {
                tmp = s
                sub(/^#[ \t]*(line[ \t]+)?/, "", tmp)
                if (match(tmp, /^[0-9]+/)) {
                    mapped_lno = substr(tmp, RSTART, RLENGTH) + 0
                    after_num = substr(tmp, RSTART + RLENGTH)
                    if (match(after_num, /"[^"]+"/)) {
                        mapped_raw = substr(after_num, RSTART + 1, RLENGTH - 2)
                        cur_file = normalize_path(mapped_raw, repo_root)
                    }
                    line_offset = mapped_lno - (c_lno + 1)
                }
                last_branch_file = ""
                next
            }

            if (cur_file == "") {
                last_branch_file = ""
                next
            }

            is_exec = 0
            is_cov = 0
            if (cnt_str == "#####" || cnt_str == "=====") {
                is_exec = 1
                is_cov = 0
            } else if (cnt_str ~ /^[0-9]+\*?$/) {
                cval = cnt_str
                sub(/\*$/, "", cval)
                is_exec = 1
                is_cov = ((cval + 0) > 0) ? 1 : 0
            }
            if (!is_exec) {
                next
            }

            eff_lno = c_lno + line_offset
            if (eff_lno <= 0) {
                last_branch_file = ""
                next
            }
            touch_file(cur_file)
            key = cur_file SUBSEP eff_lno
            if (!(key in exec_set)) {
                exec_set[key] = 1
                ecnt[cur_file]++
                elines[cur_file, ecnt[cur_file]] = eff_lno
            }
            if (is_cov) {
                cov_set[key] = 1
            }
            last_branch_file = cur_file
        }
        END {
            sort_strs(files, nf)
            for (fi = 1; fi <= nf; fi++) {
                f = files[fi]
                n_all = ecnt[f] + 0
                n_cov = 0
                n_unc = 0
                for (i = 1; i <= n_all; i++) {
                    l = elines[f, i]
                    if ((f SUBSEP l) in cov_set) {
                        n_cov++
                        cov_arr[n_cov] = l
                    } else {
                        n_unc++
                        unc_arr[n_unc] = l
                    }
                }
                sort_nums(cov_arr, n_cov)
                sort_nums(unc_arr, n_unc)
                cov_csv = compact_ranges(cov_arr, n_cov)
                unc_csv = compact_ranges(unc_arr, n_unc)
                printf "%s\t%s\t%s\t%d\t%d\n", f, cov_csv, unc_csv, (br_cov[f] + 0), (br_tot[f] + 0)
            }
        }
    ' "${gcov_file}" > "${out_tsv}"
}

# Extract per-file line encounters from V `-coverage` hits + points artifacts into TSV:
#   file \t covered_ranges_csv \t uncovered_ranges_csv \t 0 \t 0
extract_v_encounters_tsv() {
    local hits_file="$1"
    local points_file="$2"
    local repo_root="$3"
    local out_tsv="$4"
    [[ -f "${hits_file}" && -f "${points_file}" ]] || {
        echo "FATAL: missing V coverage hits/points files for encounter extraction" >&2
        return 1
    }

    awk -F'\t' -v root="${repo_root}/" '
        function sort_nums(arr, n,    gap, i, j, tmp) {
            gap = int(n / 2)
            while (gap > 0) {
                for (i = gap + 1; i <= n; i++) {
                    tmp = arr[i]
                    j = i
                    while (j > gap && arr[j - gap] > tmp) {
                        arr[j] = arr[j - gap]
                        j -= gap
                    }
                    arr[j] = tmp
                }
                gap = int(gap / 2)
            }
        }
        function sort_strs(arr, n,    gap, i, j, tmp) {
            gap = int(n / 2)
            while (gap > 0) {
                for (i = gap + 1; i <= n; i++) {
                    tmp = arr[i]
                    j = i
                    while (j > gap && arr[j - gap] > tmp) {
                        arr[j] = arr[j - gap]
                        j -= gap
                    }
                    arr[j] = tmp
                }
                gap = int(gap / 2)
            }
        }
        function compact_ranges(nums, n,    i, s, e, res, seg) {
            if (n <= 0) return ""
            res = ""
            s = nums[1]
            e = nums[1]
            for (i = 2; i <= n; i++) {
                if (nums[i] == e) continue
                if (nums[i] == e + 1) {
                    e = nums[i]
                } else {
                    seg = (s == e) ? sprintf("%d", s) : sprintf("%d-%d", s, e)
                    res = (res == "") ? seg : (res "," seg)
                    s = nums[i]
                    e = nums[i]
                }
            }
            seg = (s == e) ? sprintf("%d", s) : sprintf("%d-%d", s, e)
            res = (res == "") ? seg : (res "," seg)
            return res
        }
        NR == FNR {
            hit[$0] = 1
            next
        }
        {
            f = $4
            if (index(f, root) == 1) {
                f = substr(f, length(root) + 1)
            }
            lno = ($3 ~ /^[0-9]+$/) ? ($3 + 0) : 0
            if (f == "" || lno <= 0) next
            if (!(f in seen_file)) {
                seen_file[f] = 1
                nf++
                files[nf] = f
            }
            key = f SUBSEP lno
            if (!(key in exec_set)) {
                exec_set[key] = 1
                ecnt[f]++
                elines[f, ecnt[f]] = lno
            }
            hk = $1 ":" $2
            if (hk in hit) {
                cov_set[key] = 1
            }
        }
        END {
            sort_strs(files, nf)
            for (fi = 1; fi <= nf; fi++) {
                f = files[fi]
                n_all = ecnt[f] + 0
                n_cov = 0
                n_unc = 0
                for (i = 1; i <= n_all; i++) {
                    l = elines[f, i]
                    if ((f SUBSEP l) in cov_set) {
                        n_cov++
                        cov_arr[n_cov] = l
                    } else {
                        n_unc++
                        unc_arr[n_unc] = l
                    }
                }
                sort_nums(cov_arr, n_cov)
                sort_nums(unc_arr, n_unc)
                cov_csv = compact_ranges(cov_arr, n_cov)
                unc_csv = compact_ranges(unc_arr, n_unc)
                printf "%s\t%s\t%s\t0\t0\n", f, cov_csv, unc_csv
            }
        }
    ' "${hits_file}" "${points_file}" > "${out_tsv}"
}

# Incrementally merge one or more encounter TSVs with any existing encounters JSON file
# and atomically write the updated JSON via `.tmp` + `mv -f`, guarded by `flock`.
# Invalidates stale per-file encounters when the file's SHA256 differs from stored metadata.
# Fails closed if an existing encounters JSON is corrupt or has an incompatible schema.
merge_and_emit_coverage_encounters() {
    local out_json="$1"
    local suite_name="$2"
    local now_ms="$3"
    shift 3
    local -a new_tsvs=("$@")

    [[ -n "${out_json}" ]] || { echo "FATAL: --emit-encounters path is empty" >&2; return 1; }
    [[ -n "${suite_name}" ]] || { echo "FATAL: --suite name is empty" >&2; return 1; }
    [[ "${now_ms}" =~ ^[0-9]+$ ]] || { echo "FATAL: invalid epoch ms timestamp: ${now_ms}" >&2; return 1; }
    command -v jq >/dev/null 2>&1 || { echo "FATAL: jq is required to emit coverage encounters JSON" >&2; return 1; }
    command -v flock >/dev/null 2>&1 || { echo "FATAL: flock is required for safe concurrent encounters merge" >&2; return 1; }

    local out_dir repo_root="${REPO_ROOT:-}"
    out_dir="$(dirname "${out_json}")"
    mkdir -p "${out_dir}"

    local lock_file="${out_json}.lock"
    local lock_fd=""
    exec {lock_fd}>"${lock_file}" || { echo "FATAL: cannot open lock file: ${lock_file}" >&2; return 1; }
    if ! flock -w 60 "${lock_fd}"; then
        exec {lock_fd}>&-
        echo "FATAL: timed out acquiring flock on ${lock_file}" >&2
        return 1
    fi

    local work_dir="${TMP_DIR:-/tmp}/enc_merge_$$_${RANDOM}"
    mkdir -p "${work_dir}"
    local prev_tsv="${work_dir}/prev.tsv"
    local combined_new="${work_dir}/new.tsv"
    local sha_tsv="${work_dir}/sha.tsv"
    : > "${prev_tsv}"
    : > "${combined_new}"
    : > "${sha_tsv}"

    _ce_cleanup() {
        rm -rf "${work_dir}"
        if [[ -n "${lock_fd}" ]]; then
            flock -u "${lock_fd}" || true
            exec {lock_fd}>&-
            lock_fd=""
        fi
    }

    if [[ -f "${out_json}" ]]; then
        if ! jq -e '.schema_version == 1 and (.files | type) == "array"' "${out_json}" >/dev/null 2>&1; then
            _ce_cleanup
            echo "FATAL: invalid or incompatible existing coverage encounters JSON: ${out_json}" >&2
            return 1
        fi
        if ! jq -r '
            .files[] |
            [
                (.file // ""),
                ((.covered_line_ranges // []) | join(",")),
                ((.uncovered_ranges // []) | join(",")),
                ((.covered_branches // 0) | tostring),
                ((.total_branches // 0) | tostring),
                ((.suites // []) | join(",")),
                ((.last_hit_ms // 0) | tostring),
                (.file_sha256 // "")
            ] | @tsv
        ' "${out_json}" > "${prev_tsv}"; then
            _ce_cleanup
            echo "FATAL: failed to parse existing coverage encounters JSON: ${out_json}" >&2
            return 1
        fi
    fi

    local tsv
    for tsv in "${new_tsvs[@]}"; do
        if [[ -f "${tsv}" && -s "${tsv}" ]]; then
            cat "${tsv}" >> "${combined_new}"
        fi
    done

    # Compute current SHA256 for every referenced file so stale encounters are invalidated.
    local -A _ce_sha_cache=()
    local _ce_f _ce_s
    if [[ -n "${repo_root}" && -d "${repo_root}" ]]; then
        while IFS=$'\t' read -r _ce_f _; do
            [[ -n "${_ce_f}" ]] || continue
            [[ -n "${_ce_sha_cache[${_ce_f}]+x}" ]] && continue
            if [[ -f "${repo_root}/${_ce_f}" ]]; then
                _ce_s="$(sha256sum "${repo_root}/${_ce_f}" 2>/dev/null | awk '{print $1}')"
            else
                _ce_s=""
            fi
            _ce_sha_cache["${_ce_f}"]="${_ce_s}"
            printf '%s\t%s\n' "${_ce_f}" "${_ce_s}" >> "${sha_tsv}"
        done < <(cat "${prev_tsv}" "${combined_new}")
    fi

    # Drop any prev entries whose stored file_sha256 does not match the current file SHA256
    # (or is missing when the file exists on disk).
    local prev_valid_tsv="${work_dir}/prev_valid.tsv"
    awk -F'\t' -v sha_file="${sha_tsv}" '
        BEGIN {
            while ((getline sline < sha_file) > 0) {
                sp = split(sline, sf, "\t")
                if (sf[1] != "") cur_sha[sf[1]] = (sp >= 2 ? sf[2] : "")
            }
            close(sha_file)
        }
        {
            f = $1
            if (f == "") next
            old_sha = (NF >= 8 ? $8 : "")
            if (f in cur_sha && cur_sha[f] != "") {
                if (old_sha == "" || old_sha != cur_sha[f]) {
                    next
                }
            }
            print $0
        }
    ' "${prev_tsv}" > "${prev_valid_tsv}"

    local tmp_json="${out_json}.tmp.$$"
    if ! awk -F'\t' -v suite="${suite_name}" -v now_ms="${now_ms}" -v prev_file="${prev_valid_tsv}" -v sha_file="${sha_tsv}" '
        function sort_nums(arr, n,    gap, i, j, tmp) {
            gap = int(n / 2)
            while (gap > 0) {
                for (i = gap + 1; i <= n; i++) {
                    tmp = arr[i]
                    j = i
                    while (j > gap && arr[j - gap] > tmp) {
                        arr[j] = arr[j - gap]
                        j -= gap
                    }
                    arr[j] = tmp
                }
                gap = int(gap / 2)
            }
        }
        function sort_strs(arr, n,    gap, i, j, tmp) {
            gap = int(n / 2)
            while (gap > 0) {
                for (i = gap + 1; i <= n; i++) {
                    tmp = arr[i]
                    j = i
                    while (j > gap && arr[j - gap] > tmp) {
                        arr[j] = arr[j - gap]
                        j -= gap
                    }
                    arr[j] = tmp
                }
                gap = int(gap / 2)
            }
        }
        function json_esc(s) {
            gsub(/\\/, "\\\\", s)
            gsub(/"/, "\\\"", s)
            gsub(/\t/, "\\t", s)
            gsub(/\r/, "\\r", s)
            gsub(/\n/, "\\n", s)
            return s
        }
        function touch_file(f) {
            if (!(f in seen_file)) {
                seen_file[f] = 1
                nf++
                files[nf] = f
                last_hit[f] = "0"
            }
        }
        function add_suite(f, s,    k) {
            if (s == "") return
            k = f SUBSEP s
            if (!(k in suite_seen)) {
                suite_seen[k] = 1
                scnt[f]++
                slist[f, scnt[f]] = s
            }
        }
        function add_ranges(f, csv, is_cov,    nparts, parts, p, dpos, lo, hi, l, key, added_cov) {
            if (csv == "") return 0
            added_cov = 0
            nparts = split(csv, parts, ",")
            for (p = 1; p <= nparts; p++) {
                if (parts[p] == "") continue
                dpos = index(parts[p], "-")
                if (dpos > 0) {
                    lo = substr(parts[p], 1, dpos - 1) + 0
                    hi = substr(parts[p], dpos + 1) + 0
                } else {
                    lo = parts[p] + 0
                    hi = lo
                }
                if (lo <= 0 || hi < lo) continue
                for (l = lo; l <= hi; l++) {
                    key = f SUBSEP l
                    if (!(key in exec_set)) {
                        exec_set[key] = 1
                        ecnt[f]++
                        elines[f, ecnt[f]] = l
                    }
                    if (is_cov) {
                        cov_set[key] = 1
                        added_cov++
                    }
                }
            }
            return added_cov
        }
        function emit_range_array(nums, n,    i, s, e, first, seg) {
            printf "["
            if (n > 0) {
                first = 1
                s = nums[1]
                e = nums[1]
                for (i = 2; i <= n; i++) {
                    if (nums[i] == e) continue
                    if (nums[i] == e + 1) {
                        e = nums[i]
                    } else {
                        seg = (s == e) ? sprintf("%d", s) : sprintf("%d-%d", s, e)
                        printf "%s\"%s\"", (first ? "" : ", "), seg
                        first = 0
                        s = nums[i]
                        e = nums[i]
                    }
                }
                seg = (s == e) ? sprintf("%d", s) : sprintf("%d-%d", s, e)
                printf "%s\"%s\"", (first ? "" : ", "), seg
            }
            printf "]"
        }
        BEGIN {
            nf = 0
            while ((getline sline < sha_file) > 0) {
                sp = split(sline, sf, "\t")
                if (sf[1] != "") file_sha[sf[1]] = (sp >= 2 ? sf[2] : "")
            }
            close(sha_file)
            while ((getline pline < prev_file) > 0) {
                if (pline == "") continue
                np = split(pline, pf, "\t")
                f = pf[1]
                if (f == "") continue
                touch_file(f)
                add_ranges(f, pf[2], 1)
                add_ranges(f, pf[3], 0)
                bc = (pf[4] ~ /^[0-9]+$/) ? (pf[4] + 0) : 0
                bt = (pf[5] ~ /^[0-9]+$/) ? (pf[5] + 0) : 0
                if (bc > (br_cov[f] + 0)) br_cov[f] = bc
                if (bt > (br_tot[f] + 0)) br_tot[f] = bt
                ns = split(pf[6], ps, ",")
                for (si = 1; si <= ns; si++) {
                    add_suite(f, ps[si])
                }
                if (pf[7] ~ /^[0-9]+$/) {
                    if ((pf[7] + 0) > (last_hit[f] + 0)) {
                        last_hit[f] = pf[7]
                    }
                }
            }
            close(prev_file)
        }
        {
            f = $1
            if (f == "") next
            touch_file(f)
            new_cov = add_ranges(f, $2, 1)
            add_ranges(f, $3, 0)
            bc = ($4 ~ /^[0-9]+$/) ? ($4 + 0) : 0
            bt = ($5 ~ /^[0-9]+$/) ? ($5 + 0) : 0
            if (bc > (br_cov[f] + 0)) br_cov[f] = bc
            if (bt > (br_tot[f] + 0)) br_tot[f] = bt
            add_suite(f, suite)
            if (new_cov > 0) {
                if ((now_ms + 0) >= (last_hit[f] + 0)) {
                    last_hit[f] = now_ms
                }
            }
        }
        END {
            sort_strs(files, nf)
            printf "{\n"
            printf "  \"schema_version\": 1,\n"
            printf "  \"generated_at_ms\": %s,\n", now_ms
            printf "  \"suite\": \"%s\",\n", json_esc(suite)
            printf "  \"files\": [\n"
            for (fi = 1; fi <= nf; fi++) {
                f = files[fi]
                n_all = ecnt[f] + 0
                n_cov = 0
                n_unc = 0
                for (i = 1; i <= n_all; i++) {
                    l = elines[f, i]
                    if ((f SUBSEP l) in cov_set) {
                        n_cov++
                        cov_arr[n_cov] = l
                    } else {
                        n_unc++
                        unc_arr[n_unc] = l
                    }
                }
                sort_nums(cov_arr, n_cov)
                sort_nums(unc_arr, n_unc)
                lpct = (n_all > 0) ? sprintf("%.2f", (n_cov * 100.0) / n_all) : "0.00"
                bt = br_tot[f] + 0
                bc = br_cov[f] + 0
                if (bc > bt) bc = bt
                bpct = (bt > 0) ? sprintf("%.2f", (bc * 100.0) / bt) : "0.00"

                ns = scnt[f] + 0
                for (si = 1; si <= ns; si++) {
                    sarr[si] = slist[f, si]
                }
                sort_strs(sarr, ns)

                printf "    {\n"
                printf "      \"file\": \"%s\",\n", json_esc(f)
                printf "      \"covered_lines\": %d,\n", n_cov
                printf "      \"executable_lines\": %d,\n", n_all
                printf "      \"line_pct\": %s,\n", lpct
                printf "      \"covered_branches\": %d,\n", bc
                printf "      \"total_branches\": %d,\n", bt
                printf "      \"branch_pct\": %s,\n", bpct
                printf "      \"uncovered_ranges\": "
                emit_range_array(unc_arr, n_unc)
                printf ",\n"
                printf "      \"covered_line_ranges\": "
                emit_range_array(cov_arr, n_cov)
                printf ",\n"
                printf "      \"suites\": ["
                for (si = 1; si <= ns; si++) {
                    printf "%s\"%s\"", (si > 1 ? ", " : ""), json_esc(sarr[si])
                }
                printf "],\n"
                printf "      \"last_hit_ms\": %s,\n", last_hit[f]
                printf "      \"file_sha256\": \"%s\"\n", json_esc((f in file_sha) ? file_sha[f] : "")
                printf "    }%s\n", (fi < nf ? "," : "")
            }
            printf "  ]\n"
            printf "}\n"
        }
    ' "${combined_new}" > "${tmp_json}"; then
        rm -f "${tmp_json}"
        _ce_cleanup
        echo "FATAL: failed to generate coverage encounters JSON: ${out_json}" >&2
        return 1
    fi

    if ! jq -e '.schema_version == 1 and (.files | type) == "array"' "${tmp_json}" >/dev/null 2>&1; then
        rm -f "${tmp_json}"
        _ce_cleanup
        echo "FATAL: generated invalid coverage encounters JSON: ${out_json}" >&2
        return 1
    fi

    mv -f "${tmp_json}" "${out_json}"
    _ce_cleanup
    return 0
}
