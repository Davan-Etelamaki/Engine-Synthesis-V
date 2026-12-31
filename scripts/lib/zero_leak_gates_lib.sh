# Gate Y zero-leak static regression helpers and self-test suite.
# Sourced by scripts/gates/release_integrity/escape_rca_gates_ext.sh (do not execute directly).

_merge_rc() {
    local cur="$1" nxt="$2"
    if (( nxt == 2 || cur == 2 )); then
        printf '2\n'
    elif (( nxt != 0 || cur != 0 )); then
        printf '1\n'
    else
        printf '0\n'
    fi
}

strip_c_comments() {
    local file="$1"
    awk '
        {
            raw = $0
            n = length(raw)
            out = ""
            for (i = 1; i <= n; i++) {
                ch = substr(raw, i, 1)
                nx = (i < n) ? substr(raw, i + 1, 1) : ""
                if (in_block) {
                    if (ch == "*" && nx == "/") {
                        in_block = 0
                        out = out " "
                        i++
                    }
                    continue
                }
                if (in_s) {
                    out = out ch
                    if (!in_raw && ch == "\\" && i < n) {
                        i++
                        out = out substr(raw, i, 1)
                        continue
                    }
                    if (ch == "\x27") {
                        in_s = 0
                        in_raw = 0
                    }
                    continue
                }
                if (in_d) {
                    out = out ch
                    if (!in_raw && ch == "\\" && i < n) {
                        i++
                        out = out substr(raw, i, 1)
                        continue
                    }
                    if (ch == "\"") {
                        in_d = 0
                        in_raw = 0
                    }
                    continue
                }
                if (ch == "/" && nx == "/") break
                if (ch == "/" && nx == "*") {
                    in_block = 1
                    i++
                    continue
                }
                if (ch == "r" && (nx == "\x27" || nx == "\"")) {
                    prev = (i > 1) ? substr(raw, i - 1, 1) : ""
                    if (prev == "" || prev !~ /[A-Za-z0-9_]/) {
                        in_raw = 1
                        out = out ch nx
                        if (nx == "\x27") in_s = 1
                        else in_d = 1
                        i++
                        continue
                    }
                }
                if (ch == "\x27") in_s = 1
                if (ch == "\"") in_d = 1
                out = out ch
            }
            print out
        }
    ' "${file}"
}

strip_v_strings() {
    awk '
        {
            raw = $0
            n = length(raw)
            out = ""
            for (i = 1; i <= n; i++) {
                ch = substr(raw, i, 1)
                nx = (i < n) ? substr(raw, i + 1, 1) : ""
                if (in_s) {
                    if (!in_raw && ch == "\\" && i < n) { i++; continue }
                    if (ch == "\x27") {
                        in_s = 0
                        in_raw = 0
                        out = out "\x27\x27"
                    }
                    continue
                }
                if (in_d) {
                    if (!in_raw && ch == "\\" && i < n) { i++; continue }
                    if (ch == "\"") {
                        in_d = 0
                        in_raw = 0
                        out = out "\"\""
                    }
                    continue
                }
                if (ch == "r" && (nx == "\x27" || nx == "\"")) {
                    prev = (i > 1) ? substr(raw, i - 1, 1) : ""
                    if (prev == "" || prev !~ /[A-Za-z0-9_]/) {
                        in_raw = 1
                        if (nx == "\x27") in_s = 1
                        else in_d = 1
                        i++
                        continue
                    }
                }
                if (ch == "\x27") { in_s = 1; continue }
                if (ch == "\"") { in_d = 1; continue }
                out = out ch
            }
            print out
        }
    '
}

strip_sh_comments() {
    local file="$1"
    awk '
        {
            raw = $0
            if (hd_delim != "") {
                chk = raw
                if (hd_strip_tabs) sub(/^\t+/, "", chk)
                if (chk == hd_delim) {
                    hd_delim = ""
                    hd_strip_tabs = 0
                }
                next
            }
            n = length(raw)
            out = ""
            for (i = 1; i <= n; i++) {
                ch = substr(raw, i, 1)
                if (in_s) {
                    out = out ch
                    if (ch == "\x27") in_s = 0
                    continue
                }
                if (in_d) {
                    out = out ch
                    if (ch == "\\" && i < n) {
                        i++
                        out = out substr(raw, i, 1)
                        continue
                    }
                    if (ch == "\"") in_d = 0
                    continue
                }
                if (ch == "\\" && i < n) {
                    out = out ch substr(raw, i + 1, 1)
                    i++
                    continue
                }
                if (ch == "\x27") {
                    in_s = 1
                    out = out ch
                    continue
                }
                if (ch == "\"") {
                    in_d = 1
                    out = out ch
                    continue
                }
                if (ch == "<" && substr(raw, i, 2) == "<<") {
                    rest = substr(raw, i + 2)
                    st = 0
                    if (substr(rest, 1, 1) == "-") {
                        st = 1
                        rest = substr(rest, 2)
                    }
                    sub(/^[ \t]+/, "", rest)
                    if (substr(rest, 1, 1) == "\x27" || substr(rest, 1, 1) == "\"") {
                        q = substr(rest, 1, 1)
                        rest = substr(rest, 2)
                        e = index(rest, q)
                        if (e > 1) {
                            hd_delim = substr(rest, 1, e - 1)
                            hd_strip_tabs = st
                        }
                    } else if (match(rest, /^[A-Za-z_][A-Za-z0-9_]*/)) {
                        hd_delim = substr(rest, RSTART, RLENGTH)
                        hd_strip_tabs = st
                    }
                    out = out substr(raw, i)
                    break
                }
                if (ch == "#") {
                    prev = (i > 1) ? substr(raw, i - 1, 1) : ""
                    if (i == 1 || prev == " " || prev == "\t" || prev == ";" || prev == "|" || prev == "&" || prev == "(") break
                }
                out = out ch
            }
            if (out ~ /[^ \t]/) print out
        }
    ' "${file}"
}

extract_v_fn_body() {
    local code="$1" fn_sig="$2"
    awk -v sig="${fn_sig}" '
        function scan_braces(s,    i, n, ch, nx, prev) {
            n = length(s)
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                nx = (i < n) ? substr(s, i + 1, 1) : ""
                if (in_s) {
                    if (!in_raw && ch == "\\" && i < n) { i++; continue }
                    if (ch == "\x27") { in_s = 0; in_raw = 0 }
                    continue
                }
                if (in_d) {
                    if (!in_raw && ch == "\\" && i < n) { i++; continue }
                    if (ch == "\"") { in_d = 0; in_raw = 0 }
                    continue
                }
                if (ch == "r" && (nx == "\x27" || nx == "\"")) {
                    prev = (i > 1) ? substr(s, i - 1, 1) : ""
                    if (prev == "" || prev !~ /[A-Za-z0-9_]/) {
                        in_raw = 1
                        if (nx == "\x27") in_s = 1
                        else in_d = 1
                        i++
                        continue
                    }
                }
                if (ch == "\x27") { in_s = 1; continue }
                if (ch == "\"") { in_d = 1; continue }
                if (in_call && !opened) {
                    if (ch == "(") pdepth++
                    else if (ch == ")") {
                        pdepth--
                        if (pdepth <= 0 && !opened) { no_body = 1; return }
                    }
                }
                if (ch == "{") { depth++; opened = 1 }
                else if (ch == "}" && opened) { depth-- }
            }
        }
        !started {
            pos = index($0, sig)
            if (pos > 0) {
                prev = (pos > 1) ? substr($0, pos - 1, 1) : ""
                if (prev == "" || prev !~ /[A-Za-z0-9_]/) {
                    started = 1
                    in_call = (index(substr($0, pos), "(") > 0)
                    pdepth = 0
                }
            }
        }
        started {
            print
            scan_braces($0)
            if (no_body || (opened && depth == 0)) {
                found = opened
                exit
            }
        }
        END { if (!found) exit 1 }
    ' <<< "${code}"
}

extract_v_fn_def() {
    local code="$1" fn_name="$2"
    awk -v sig="${fn_name}" '
        function scan_braces(s,    i, n, ch, nx, prev) {
            n = length(s)
            for (i = 1; i <= n; i++) {
                ch = substr(s, i, 1)
                nx = (i < n) ? substr(s, i + 1, 1) : ""
                if (in_s) {
                    if (!in_raw && ch == "\\" && i < n) { i++; continue }
                    if (ch == "\x27") { in_s = 0; in_raw = 0 }
                    continue
                }
                if (in_d) {
                    if (!in_raw && ch == "\\" && i < n) { i++; continue }
                    if (ch == "\"") { in_d = 0; in_raw = 0 }
                    continue
                }
                if (ch == "r" && (nx == "\x27" || nx == "\"")) {
                    prev = (i > 1) ? substr(s, i - 1, 1) : ""
                    if (prev == "" || prev !~ /[A-Za-z0-9_]/) {
                        in_raw = 1
                        if (nx == "\x27") in_s = 1
                        else in_d = 1
                        i++
                        continue
                    }
                }
                if (ch == "\x27") { in_s = 1; continue }
                if (ch == "\"") { in_d = 1; continue }
                if (ch == "{") { depth++; opened = 1 }
                else if (ch == "}" && opened) { depth-- }
            }
        }
        !started && $0 ~ /^[[:space:]]*(pub[[:space:]]+)?fn[[:space:]]/ {
            pos = index($0, sig)
            if (pos > 0) {
                prev = (pos > 1) ? substr($0, pos - 1, 1) : ""
                if (prev == "" || prev !~ /[A-Za-z0-9_]/) started = 1
            }
        }
        started {
            print
            scan_braces($0)
            if (opened && depth == 0) {
                found = 1
                exit
            }
        }
        END { if (!found) exit 1 }
    ' <<< "${code}"
}

extract_sh_fn_body() {
    local code="$1" fn_name="$2"
    awk -v fn="${fn_name}" '
        !started && $0 ~ ("^[[:space:]]*" fn "[[:space:]]*\\([[:space:]]*\\)[[:space:]]*\\{") {
            started = 1
        }
        started {
            print
            n = length($0)
            for (i = 1; i <= n; i++) {
                ch = substr($0, i, 1)
                if (in_s) {
                    if (ch == "\x27") in_s = 0
                    continue
                }
                if (in_d) {
                    if (ch == "\\" && i < n) { i++; continue }
                    if (ch == "\"") in_d = 0
                    continue
                }
                if (ch == "\\" && i < n) { i++; continue }
                if (ch == "\x27") { in_s = 1; continue }
                if (ch == "\"") { in_d = 1; continue }
                if (ch == "{") { depth++; opened = 1 }
                else if (ch == "}" && opened) { depth-- }
            }
            if (opened && depth == 0) {
                found = 1
                exit
            }
        }
        END { if (!found) exit 1 }
    ' <<< "${code}"
}

check_y1_dynamic_slot_aux_grow_only() {
    local repo="$1" target="${repo}/src/scheduler/core/dynamic_slot_controller.v"
    if [[ ! -f "${target}" ]]; then
        echo "FAIL [dynamic_slot_aux_grow_only]: missing ${target}" >&2
        return 1
    fi
    local code="" nostr="" eval_body="" bad="" rc=0
    code="$(strip_c_comments "${target}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [dynamic_slot_aux_grow_only]: awk error rc=${rc} reading ${target}" >&2
        return 2
    fi
    nostr="$(strip_v_strings <<< "${code}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [dynamic_slot_aux_grow_only]: awk error rc=${rc} stripping strings" >&2
        return 2
    fi
    rc=0
    bad="$(grep -nE 'aux_cap[[:space:]]*!=[[:space:]]*applied_cap|applied_cap[[:space:]]*!=[[:space:]]*aux_cap|![[:space:]]*\([[:space:]]*(aux_cap[[:space:]]*==[[:space:]]*applied_cap|applied_cap[[:space:]]*==[[:space:]]*aux_cap)[[:space:]]*\)|\(?[[:space:]]*(aux_cap[[:space:]]*-[[:space:]]*applied_cap|applied_cap[[:space:]]*-[[:space:]]*aux_cap)[[:space:]]*\)?[[:space:]]*!=[[:space:]]*0' <<< "${nostr}")" || rc=$?
    if (( rc >= 2 )); then
        echo "FATAL [dynamic_slot_aux_grow_only]: grep error rc=${rc}" >&2
        return 2
    fi
    if (( rc == 0 )) && [[ -n "${bad}" ]]; then
        echo "FAIL [dynamic_slot_aux_grow_only]: exact-equality or grow-only rejection on aux_cap forbidden:" >&2
        printf '%s\n' "${bad}" >&2
        return 1
    fi
    rc=0
    bad="$(awk '
        function cnt(s, ch,    i, n, c) {
            c = 0
            n = length(s)
            for (i = 1; i <= n; i++) if (substr(s, i, 1) == ch) c++
            return c
        }
        !in_gt && $0 ~ /if[[:space:]].*(aux_cap[[:space:]]*>[[:space:]]*applied_cap|applied_cap[[:space:]]*<[[:space:]]*aux_cap)/ && $0 !~ /aux_needs_rollback/ {
            in_gt = 1
            gline = NR
            gdepth = cnt($0, "{") - cnt($0, "}")
            gbody = $0
            if (gdepth <= 0 && index($0, "{") > 0) {
                if (gbody ~ /return|rollback|aux_resize_mismatch|fail_reason/) print gline ": " gbody
                in_gt = 0
            }
            next
        }
        in_gt {
            gbody = gbody " " $0
            gdepth += cnt($0, "{") - cnt($0, "}")
            if (gdepth <= 0) {
                if (gbody ~ /return|rollback|aux_resize_mismatch|fail_reason/) print gline ": " gbody
                in_gt = 0
            }
        }
    ' <<< "${nostr}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [dynamic_slot_aux_grow_only]: awk error rc=${rc}" >&2
        return 2
    fi
    if [[ -n "${bad}" ]]; then
        echo "FAIL [dynamic_slot_aux_grow_only]: reject/rollback branch on aux_cap > applied_cap forbidden:" >&2
        printf '%s\n' "${bad}" >&2
        return 1
    fi
    rc=0
    grep -qE 'aux_cap[[:space:]]*<=[[:space:]]*0[[:space:]]*\|\|[[:space:]]*aux_cap[[:space:]]*<[[:space:]]*applied_cap' <<< "${nostr}" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [dynamic_slot_aux_grow_only]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc != 0 )); then
        echo "FAIL [dynamic_slot_aux_grow_only]: missing grow-only check (aux_cap <= 0 || aux_cap < applied_cap)" >&2
        return 1
    fi
    rc=0
    grep -qE 'rb_aux[[:space:]]*<=[[:space:]]*0[[:space:]]*\|\|[[:space:]]*rb_aux[[:space:]]*<[[:space:]]*prev_aux_cap' <<< "${nostr}" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [dynamic_slot_aux_grow_only]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc != 0 )); then
        echo "FAIL [dynamic_slot_aux_grow_only]: missing rollback grow-only check (rb_aux <= 0 || rb_aux < prev_aux_cap)" >&2
        return 1
    fi
    rc=0
    grep -qE 'record_resize_failure[[:space:]]*\(' <<< "${nostr}" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [dynamic_slot_aux_grow_only]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc != 0 )); then
        echo "FAIL [dynamic_slot_aux_grow_only]: missing record_resize_failure() call" >&2
        return 1
    fi
    rc=0
    grep -qE 'rollback_events\+\+' <<< "${nostr}" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [dynamic_slot_aux_grow_only]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc != 0 )); then
        echo "FAIL [dynamic_slot_aux_grow_only]: missing rollback_events++ increment" >&2
        return 1
    fi
    rc=0
    eval_body="$(extract_v_fn_def "${code}" 'evaluate(')" || rc=$?
    if (( rc != 0 )); then
        echo "FAIL [dynamic_slot_aux_grow_only]: missing evaluate() function" >&2
        return 1
    fi
    rc=0
    grep -qE 'failure_cooldown|cooldown_steps|backoff' <<< "$(strip_v_strings <<< "${eval_body}")" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [dynamic_slot_aux_grow_only]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc != 0 )); then
        echo "FAIL [dynamic_slot_aux_grow_only]: evaluate() missing active failure cooldown/backoff gate" >&2
        return 1
    fi
    return 0
}

check_y2_locked_draft_window_slot_capacity() {
    local repo="$1" target="${repo}/src/main_bootstrap.v"
    if [[ ! -f "${target}" ]]; then
        echo "FAIL [locked_draft_window_slot_capacity]: missing ${target}" >&2
        return 1
    fi
    local code="" nostr="" hook="" hook_nostr="" bad="" rc=0
    code="$(strip_c_comments "${target}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [locked_draft_window_slot_capacity]: awk error rc=${rc} reading ${target}" >&2
        return 2
    fi
    nostr="$(strip_v_strings <<< "${code}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [locked_draft_window_slot_capacity]: awk error rc=${rc}" >&2
        return 2
    fi
    rc=0
    bad="$(grep -nE '(draft_win|draft_windows)[[:space:]]*\.[[:space:]]*pool[[:space:]]*\.[[:space:]]*slots[[:space:]]*\.[[:space:]]*len' <<< "${nostr}")" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [locked_draft_window_slot_capacity]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc == 0 )) && [[ -n "${bad}" ]]; then
        echo "FAIL [locked_draft_window_slot_capacity]: unlocked draft_win*.pool.slots.len forbidden in main_bootstrap.v:" >&2
        printf '%s\n' "${bad}" >&2
        return 1
    fi
    rc=0
    hook="$(extract_v_fn_body "${code}" 'set_aux_slot_resize_hook(')" || rc=$?
    if (( rc != 0 )); then
        echo "FAIL [locked_draft_window_slot_capacity]: missing set_aux_slot_resize_hook block in main_bootstrap.v" >&2
        return 1
    fi
    hook_nostr="$(strip_v_strings <<< "${hook}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [locked_draft_window_slot_capacity]: awk error rc=${rc}" >&2
        return 2
    fi
    rc=0
    bad="$(grep -nE '\.[[:space:]]*pool[[:space:]]*\.[[:space:]]*slots[[:space:]]*\.[[:space:]]*len' <<< "${hook_nostr}")" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [locked_draft_window_slot_capacity]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc == 0 )) && [[ -n "${bad}" ]]; then
        echo "FAIL [locked_draft_window_slot_capacity]: unlocked .pool.slots.len forbidden inside set_aux_slot_resize_hook:" >&2
        printf '%s\n' "${bad}" >&2
        return 1
    fi
    rc=0
    grep -qE '\.slot_capacity[[:space:]]*\([[:space:]]*\)' <<< "${hook_nostr}" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [locked_draft_window_slot_capacity]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc != 0 )); then
        echo "FAIL [locked_draft_window_slot_capacity]: set_aux_slot_resize_hook must return locked .slot_capacity()" >&2
        return 1
    fi
    return 0
}

check_y3_rss_watchdog_emergency_override() {
    local repo="$1" target="${repo}/src/server/http/http_telemetry_snap.v"
    if [[ ! -f "${target}" ]]; then
        echo "FAIL [rss_watchdog_emergency_override]: missing ${target}" >&2
        return 1
    fi
    local code="" body="" fn_nostr="" raw_helpers="" helper="" helpers="" helper_body="" nostr="" bad="" order_ok="" rc=0
    code="$(strip_c_comments "${target}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [rss_watchdog_emergency_override]: awk error rc=${rc} reading ${target}" >&2
        return 2
    fi
    body="$(extract_v_fn_def "${code}" 'check_host_rss_watchdog_at(')" || rc=$?
    if (( rc != 0 )); then
        echo "FAIL [rss_watchdog_emergency_override]: missing check_host_rss_watchdog_at in http_telemetry_snap.v" >&2
        return 1
    fi
    fn_nostr="$(strip_v_strings <<< "${body}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [rss_watchdog_emergency_override]: awk error rc=${rc}" >&2
        return 2
    fi
    rc=0
    raw_helpers="$(grep -oE 'h\.[a-zA-Z0-9_]+\(' <<< "${fn_nostr}")" || rc=$?
    if (( rc >= 2 )); then
        echo "FATAL [rss_watchdog_emergency_override]: grep error rc=${rc}" >&2
        return 2
    fi
    if (( rc == 0 )) && [[ -n "${raw_helpers}" ]]; then
        helpers="$(sed 's/^h\.//; s/($//' <<< "${raw_helpers}" | sort -u)" || {
            echo "FATAL [rss_watchdog_emergency_override]: sed/sort error" >&2
            return 2
        }
    fi
    for helper in ${helpers}; do
        [[ "${helper}" == "is_rss_watchdog_idle" ]] && continue
        rc=0
        helper_body="$(extract_v_fn_def "${code}" "${helper}(" 2>/dev/null)" || rc=$?
        if (( rc == 0 )) && [[ -n "${helper_body}" ]]; then
            body="${body}"$'\n'"${helper_body}"
        fi
    done
    rc=0
    nostr="$(strip_v_strings <<< "${body}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [rss_watchdog_emergency_override]: awk error rc=${rc}" >&2
        return 2
    fi
    rc=0
    bad="$(grep -nE '\|\|[[:space:]]*\(?[[:space:]]*![[:space:]]*\(?[[:space:]]*([a-z_]*idle|h\.is_rss_watchdog_idle[[:space:]]*\([[:space:]]*\))' <<< "${nostr}")" || rc=$?
    if (( rc >= 2 )); then echo "FATAL [rss_watchdog_emergency_override]: grep error rc=${rc}" >&2; return 2; fi
    if (( rc == 0 )) && [[ -n "${bad}" ]]; then
        echo "FAIL [rss_watchdog_emergency_override]: unconditional || !idle bail before emergency/PSI check:" >&2
        printf '%s\n' "${bad}" >&2
        return 1
    fi
    rc=0
    order_ok="$(awk '
        function count_ch(s, ch,    i, c, n) {
            c = 0
            n = length(s)
            for (i = 1; i <= n; i++) if (substr(s, i, 1) == ch) c++
            return c
        }
        {
            if ($0 ~ /is_rss_watchdog_idle[[:space:]]*\(/) has_idle = 1
            if ($0 ~ /is_host_rss_emergency|emergency|high_pressure|psi_trigger|psi_memory/) has_emerg = 1
            is_idle_cond = ($0 ~ /if[[:space:]]+![[:space:]]*\(?[[:space:]]*([a-z_]*idle|h\.is_rss_watchdog_idle[[:space:]]*\([[:space:]]*\))/ || $0 ~ /if[[:space:]].*([a-z_]*idle|h\.is_rss_watchdog_idle[[:space:]]*\([[:space:]]*\))[[:space:]]*==[[:space:]]*false/)
            if (!in_idle_if && is_idle_cond) {
                cond_has_emerg = ($0 ~ /is_host_rss_emergency|emergency|high_pressure|psi_trigger|psi_memory/)
                in_idle_if = 1
                idle_if_depth = count_ch($0, "{") - count_ch($0, "}")
                idle_if_saw_emerg = cond_has_emerg
                if ($0 ~ /return[[:space:]]+false/ && !cond_has_emerg) uncond_bail = NR
                if (idle_if_depth <= 0 && index($0, "{") > 0) in_idle_if = 0
                next
            }
            if (in_idle_if) {
                if ($0 ~ /is_host_rss_emergency|emergency|high_pressure|psi_trigger|psi_memory/) idle_if_saw_emerg = 1
                if ($0 ~ /return[[:space:]]+false/ && !idle_if_saw_emerg) uncond_bail = NR
                idle_if_depth += count_ch($0, "{") - count_ch($0, "}")
                if (idle_if_depth <= 0) in_idle_if = 0
            }
        }
        END {
            if (uncond_bail > 0) { print "UNCOND:" uncond_bail; exit }
            if (!has_emerg) { print "NO_EMERG"; exit }
            if (!has_idle) { print "NO_IDLE"; exit }
            print "OK"
        }
    ' <<< "${nostr}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [rss_watchdog_emergency_override]: awk error rc=${rc}" >&2
        return 2
    fi
    if [[ "${order_ok}" != "OK" ]]; then
        echo "FAIL [rss_watchdog_emergency_override]: lacks real emergency/PSI override guarding idle bail (${order_ok})" >&2
        return 1
    fi
    return 0
}

check_y4_e2e_gate17_zero_leak_burst() {
    local repo="$1" target="${repo}/scripts/e2e_verify.sh"
    if [[ ! -f "${target}" ]]; then
        echo "FAIL [e2e_gate17_zero_leak_burst]: missing ${target}" >&2
        return 1
    fi
    local code="" rc=0
    code="$(strip_sh_comments "${target}")" || rc=$?
    if (( rc != 0 )); then
        echo "FATAL [e2e_gate17_zero_leak_burst]: awk error rc=${rc} reading ${target}" >&2
        return 2
    fi
    local arm="" arm_body=""
    for arm in all prod_matrix; do
        rc=0
        arm_body="$(awk -v a="${arm}" '
            function emit_tail(s,    p, rest, q) {
                p = index(s, ")")
                if (p == 0) return
                rest = substr(s, p + 1)
                q = index(rest, ";;")
                if (q > 0) {
                    print substr(rest, 1, q - 1)
                    in_a = 0
                } else {
                    print rest
                    in_a = 1
                }
            }
            !in_a && $0 ~ ("^[[:space:]]*" a "[[:space:]]*\\)") {
                emit_tail($0)
                next
            }
            in_a {
                q = index($0, ";;")
                if (q > 0) {
                    print substr($0, 1, q - 1)
                    in_a = 0
                } else {
                    print
                }
            }
        ' <<< "${code}")" || rc=$?
        if (( rc != 0 )); then
            echo "FATAL [e2e_gate17_zero_leak_burst]: awk error rc=${rc}" >&2
            return 2
        fi
        rc=0
        grep -qE '\bgate_17_zero_leak_burst\b' <<< "${arm_body}" || rc=$?
        if (( rc >= 2 )); then echo "FATAL [e2e_gate17_zero_leak_burst]: grep error rc=${rc}" >&2; return 2; fi
        if (( rc != 0 )); then
            echo "FAIL [e2e_gate17_zero_leak_burst]: scripts/e2e_verify.sh ${arm}) arm must invoke gate_17_zero_leak_burst" >&2
            return 1
        fi
    done
    local gate_src="${code}" src_mod="${repo}/scripts/e2e/zero_leak_burst_gate.sh"
    local fn_body="" mod_code="" helper_body=""
    rc=0
    fn_body="$(extract_sh_fn_body "${gate_src}" 'gate_17_zero_leak_burst' 2>/dev/null)" || rc=$?
    if (( rc != 0 )); then
        if grep -qE 'zero_leak_burst_gate\.sh' <<< "${code}" && [[ -f "${src_mod}" ]]; then
            rc=0
            mod_code="$(strip_sh_comments "${src_mod}")" || rc=$?
            if (( rc != 0 )); then
                echo "FATAL [e2e_gate17_zero_leak_burst]: awk error rc=${rc} reading ${src_mod}" >&2
                return 2
            fi
            gate_src="${mod_code}"
            rc=0
            fn_body="$(extract_sh_fn_body "${gate_src}" 'gate_17_zero_leak_burst' 2>/dev/null)" || rc=$?
        fi
    fi
    if (( rc != 0 )) || [[ -z "${fn_body}" ]]; then
        echo "FAIL [e2e_gate17_zero_leak_burst]: gate_17_zero_leak_burst definition missing" >&2
        return 1
    fi
    local combined="${fn_body}" hname=""
    for hname in check_zero_leak_burst_metrics_and_rss count_aux_resize_mismatch_text _zlb_check_local_journal_aux parse_cgroup_high_bytes_strict; do
        if grep -qE "\\b${hname}\\b" <<< "${fn_body}"; then
            rc=0
            helper_body="$(extract_sh_fn_body "${gate_src}" "${hname}" 2>/dev/null)" || rc=$?
            if (( rc == 0 )); then
                combined="${combined}"$'\n'"${helper_body}"
            fi
        fi
    done
    if grep -qE '\bcount_aux_resize_mismatch_text\b' <<< "${combined}" && ! grep -qE '^[[:space:]]*count_aux_resize_mismatch_text[[:space:]]*\(\)' <<< "${combined}"; then
        rc=0
        helper_body="$(extract_sh_fn_body "${gate_src}" 'count_aux_resize_mismatch_text' 2>/dev/null)" || rc=$?
        if (( rc == 0 )); then
            combined="${combined}"$'\n'"${helper_body}"
        fi
    fi
    local req=""
    for req in 'aux resize returned' 'aux rollback returned' 'es_rss_anon_bytes' 'cgroup_high'; do
        rc=0
        grep -qF "${req}" <<< "${combined}" || rc=$?
        if (( rc >= 2 )); then echo "FATAL [e2e_gate17_zero_leak_burst]: grep error rc=${rc}" >&2; return 2; fi
        if (( rc != 0 )); then
            echo "FAIL [e2e_gate17_zero_leak_burst]: gate_17_zero_leak_burst body missing '${req}'" >&2
            return 1
        fi
    done
    return 0
}

check_y_zero_leak_guards() {
    local repo="$1" rc=0 sub_rc=0
    sub_rc=0
    check_y1_dynamic_slot_aux_grow_only "${repo}" || sub_rc=$?
    rc="$(_merge_rc "${rc}" "${sub_rc}")"
    sub_rc=0
    check_y2_locked_draft_window_slot_capacity "${repo}" || sub_rc=$?
    rc="$(_merge_rc "${rc}" "${sub_rc}")"
    sub_rc=0
    check_y3_rss_watchdog_emergency_override "${repo}" || sub_rc=$?
    rc="$(_merge_rc "${rc}" "${sub_rc}")"
    sub_rc=0
    check_y4_e2e_gate17_zero_leak_burst "${repo}" || sub_rc=$?
    rc="$(_merge_rc "${rc}" "${sub_rc}")"
    return "${rc}"
}

write_clean_y_fixture() {
    local d="$1"
    mkdir -p "${d}/src/scheduler/core" "${d}/src/server/http" "${d}/scripts"
    cat > "${d}/src/scheduler/core/dynamic_slot_controller.v" <<'EOF'
pub struct DynamicSlotController {
pub mut:
	failure_cooldown_steps u64
	rollback_events        u64
}
pub fn (mut c DynamicSlotController) evaluate() bool {
	return c.failure_cooldown_steps > 0
}
fn rollback(mut s Scheduler, rb_aux int, prev_aux_cap int) bool {
	s.dynamic_slots.rollback_events++
	if rb_aux <= 0 || rb_aux < prev_aux_cap { return false }
	return true
}
fn apply(mut s Scheduler, aux_cap int, applied_cap int) bool {
	if aux_cap <= 0 || aux_cap < applied_cap {
		s.dynamic_slots.record_resize_failure(false)
		return false
	}
	return true
}
EOF
    cat > "${d}/src/main_bootstrap.v" <<'EOF'
fn bootstrap(mut handler Handler) {
	if handler.draft_windows != unsafe { nil } {
		mut draft_win := handler.draft_windows
		handler.sched.set_aux_slot_resize_hook(fn [mut draft_win] (target_slots int) !int {
			draft_win.ensure_slot_capacity(target_slots)!
			return draft_win.slot_capacity()
		})
	}
}
EOF
    cat > "${d}/src/server/http/http_telemetry_snap.v" <<'EOF'
pub fn (mut h Handler) check_host_rss_watchdog_at(now_ms u64, rss_override u64) bool {
	if stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 {
		return false
	}
	emergency := rss_override > 0 && rss_override >= u64(1)
	if !h.is_rss_watchdog_idle() && !emergency {
		return false
	}
	return true
}
EOF
    cat > "${d}/scripts/e2e_verify.sh" <<'EOF'
#!/usr/bin/env bash
gate_17_zero_leak_burst() {
	local metric="es_rss_anon_bytes" cg="cgroup_high" pat="aux resize returned" rb="aux rollback returned"
	printf '%s %s %s %s\n' "${metric}" "${cg}" "${pat}" "${rb}"
}
case "$MODE" in
	prod_matrix)
		gate_17_zero_leak_burst
		;;
	all)
		gate_17_zero_leak_burst
		;;
esac
EOF
}

run_gate_y_self_test() {
    local bt="" pos="" sp_out=""
    bt="$(mktemp -d "${TMPDIR:-/tmp}/escape_rca_gate_y_st.XXXXXX")"
    EXT_TMP_DIRS+=("${bt}")
    pos="${bt}/pos"
    write_clean_y_fixture "${pos}"
    check_y_zero_leak_guards "${pos}" || { echo "SELF-TEST FAIL: pos Gate Y failed" >&2; return 1; }
    echo "SELF-TEST PASS [positive-Y]: Gate Y zero-leak guards GREEN"

    cp -a "${pos}" "${bt}/sab_y1a"
    fixture_replace "${bt}/sab_y1a/src/scheduler/core/dynamic_slot_controller.v" 'aux_cap < applied_cap' 'aux_cap != applied_cap'
    assert_y_sabotage_fails "sabotage-Y1a-aux-cap-ne" "${bt}/sab_y1a" "FAIL [dynamic_slot_aux_grow_only]"
    cp -a "${pos}" "${bt}/sab_y1b"
    fixture_replace "${bt}/sab_y1b/src/scheduler/core/dynamic_slot_controller.v" 'aux_cap <= 0 || aux_cap < applied_cap' '!(aux_cap == applied_cap)'
    assert_y_sabotage_fails "sabotage-Y1b-negated-eq" "${bt}/sab_y1b" "FAIL [dynamic_slot_aux_grow_only]"
    cp -a "${pos}" "${bt}/sab_y1c"
    fixture_replace "${bt}/sab_y1c/src/scheduler/core/dynamic_slot_controller.v" 'return c.failure_cooldown_steps > 0' 'return true'
    assert_y_sabotage_fails "sabotage-Y1c-unused-cooldown-field" "${bt}/sab_y1c" "FAIL [dynamic_slot_aux_grow_only]"
    cp -a "${pos}" "${bt}/sab_y1d"
    fixture_delete_line "${bt}/sab_y1d/src/scheduler/core/dynamic_slot_controller.v" 'rollback_events++'
    assert_y_sabotage_fails "sabotage-Y1d-unused-rollback-field" "${bt}/sab_y1d" "FAIL [dynamic_slot_aux_grow_only]"
    cp -a "${pos}" "${bt}/sab_y1e"
    fixture_replace "${bt}/sab_y1e/src/scheduler/core/dynamic_slot_controller.v" 'rb_aux < prev_aux_cap' 'rb_aux != prev_aux_cap'
    assert_y_sabotage_fails "sabotage-Y1e-rollback-not-grow-only" "${bt}/sab_y1e" "FAIL [dynamic_slot_aux_grow_only]"
    cp -a "${pos}" "${bt}/sab_y2a"
    fixture_replace "${bt}/sab_y2a/src/main_bootstrap.v" 'draft_win.slot_capacity()' 'draft_win.pool.slots.len'
    assert_y_sabotage_fails "sabotage-Y2a-unlocked-pool-slots-len" "${bt}/sab_y2a" "FAIL [locked_draft_window_slot_capacity]"
    cp -a "${pos}" "${bt}/sab_y2b"
    fixture_replace "${bt}/sab_y2b/src/main_bootstrap.v" 'draft_win.slot_capacity()' 'alias_dw.pool.slots.len'
    assert_y_sabotage_fails "sabotage-Y2b-aliased-pool-slots-len" "${bt}/sab_y2b" "FAIL [locked_draft_window_slot_capacity]"
    cp -a "${pos}" "${bt}/sab_y2c"
    fixture_replace "${bt}/sab_y2c/src/main_bootstrap.v" 'draft_win.slot_capacity()' 'target_slots'
    assert_y_sabotage_fails "sabotage-Y2c-missing-slot-capacity" "${bt}/sab_y2c" "FAIL [locked_draft_window_slot_capacity]"
    cp -a "${pos}" "${bt}/sab_y3a"
    fixture_replace "${bt}/sab_y3a/src/server/http/http_telemetry_snap.v" 'stdatomic.load_u64(&h.rss_watchdog_stopping) != 0' 'stdatomic.load_u64(&h.rss_watchdog_stopping) != 0 || !h.is_rss_watchdog_idle()'
    assert_y_sabotage_fails "sabotage-Y3a-uncond-idle-bail-or" "${bt}/sab_y3a" "FAIL [rss_watchdog_emergency_override]"
    cp -a "${pos}" "${bt}/sab_y3b"
    printf 'pub fn (mut h Handler) check_host_rss_watchdog_at(now_ms u64, rss_override u64) bool {\n\tif h.is_rss_watchdog_idle() == false {\n\t\teprintln("emergency")\n\t\treturn false\n\t}\n\treturn true\n}\n' > "${bt}/sab_y3b/src/server/http/http_telemetry_snap.v"
    assert_y_sabotage_fails "sabotage-Y3b-log-string-spoof" "${bt}/sab_y3b" "FAIL [rss_watchdog_emergency_override]"
    cp -a "${pos}" "${bt}/sab_y3c"
    printf 'pub fn (mut h Handler) check_host_rss_watchdog_at(now_ms u64, rss_override u64) bool {\n\treturn h.delegated_wd(now_ms, rss_override)\n}\nfn (mut h Handler) delegated_wd(now_ms u64, rss_override u64) bool {\n\tidle := h.is_rss_watchdog_idle()\n\tif !idle {\n\t\treturn false\n\t}\n\temergency := rss_override > 0\n\treturn emergency\n}\n' > "${bt}/sab_y3c/src/server/http/http_telemetry_snap.v"
    assert_y_sabotage_fails "sabotage-Y3c-delegated-uncond-idle-bail" "${bt}/sab_y3c" "FAIL [rss_watchdog_emergency_override]"
    cp -a "${pos}" "${bt}/sab_y4a"
    fixture_replace "${bt}/sab_y4a/scripts/e2e_verify.sh" 'gate_17_zero_leak_burst' '# gate_17_zero_leak_burst'
    assert_y_sabotage_fails "sabotage-Y4a-commented-call" "${bt}/sab_y4a" "all) arm must invoke gate_17_zero_leak_burst"
    cp -a "${pos}" "${bt}/sab_y4b"
    printf '#!/usr/bin/env bash\ngate_17_zero_leak_burst() { echo ok; }\nunused() { echo "es_rss_anon_bytes cgroup_high aux resize returned aux rollback returned"; }\ncase "$MODE" in\n\tprod_matrix) gate_17_zero_leak_burst ;;\n\tall) gate_17_zero_leak_burst ;;\nesac\n' > "${bt}/sab_y4b/scripts/e2e_verify.sh"
    assert_y_sabotage_fails "sabotage-Y4b-tokens-outside-fn" "${bt}/sab_y4b" "body missing"
    cp -a "${pos}" "${bt}/sab_y4c"
    printf '#!/usr/bin/env bash\ngate_17_zero_leak_burst() { echo "es_rss_anon_bytes cgroup_high aux resize returned aux rollback returned"; }\ncase "$MODE" in\n\tall) gate_17_zero_leak_burst ;;\nesac\n' > "${bt}/sab_y4c/scripts/e2e_verify.sh"
    assert_y_sabotage_fails "sabotage-Y4c-missing-prod-matrix" "${bt}/sab_y4c" "prod_matrix) arm must invoke gate_17_zero_leak_burst"
    cp -a "${pos}" "${bt}/sab_y4d"
    fixture_replace "${bt}/sab_y4d/scripts/e2e_verify.sh" 'aux rollback returned' 'other_rb'
    assert_y_sabotage_fails "sabotage-Y4d-missing-aux-rollback" "${bt}/sab_y4d" "body missing 'aux rollback returned'"
    cp -a "${pos}" "${bt}/sab_y4e"
    printf '#!/usr/bin/env bash\ngate_17_zero_leak_burst() { echo "es_rss_anon_bytes cgroup_high aux resize returned aux rollback returned"; }\ncase "$MODE" in\n\tprod_matrix) echo skip ;;\n\tall) gate_17_zero_leak_burst ;;\nesac\n' > "${bt}/sab_y4e/scripts/e2e_verify.sh"
    assert_y_sabotage_fails "sabotage-Y4e-single-line-prod-matrix-skip" "${bt}/sab_y4e" "prod_matrix) arm must invoke gate_17_zero_leak_burst"
    printf 'fn f() { a/*cmt*/b := r'"'"'hello\nworld'"'"'; _ = a }\n' > "${bt}/splice.v"
    sp_out="$(strip_c_comments "${bt}/splice.v")"
    if [[ "${sp_out}" != *"a b :="* ]]; then
        echo "SELF-TEST FAIL: strip_c_comments spliced tokens: ${sp_out}" >&2
        return 1
    fi
    echo "SELF-TEST PASS [strip_c_comments-token-splice-and-raw-string]"
    if [[ "$(_merge_rc 1 2)" != "2" || "$(_merge_rc 2 1)" != "2" || "$(_merge_rc 0 1)" != "1" ]]; then
        echo "SELF-TEST FAIL: _merge_rc failed rc=2 preservation" >&2
        return 1
    fi
    echo "SELF-TEST PASS [_merge_rc-preserves-fatal-rc2]"
    echo "SELF-TEST VERDICT: Gate Y GREEN (1 positive + 16 sabotage RED + 2 helper proofs passed)"
}
