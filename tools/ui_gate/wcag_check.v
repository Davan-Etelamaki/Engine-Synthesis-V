// tools/ui_gate/wcag_check.v — Static WCAG 2.2 checks backed by the real DOM tree parser.
module main

fn parse_strict_int(raw string) (int, bool) {
	s := raw.trim_space()
	if s.len == 0 {
		return 0, false
	}
	mut neg := false
	mut start := 0
	if s[0] == `-` {
		neg = true
		start = 1
	} else if s[0] == `+` {
		start = 1
	}
	if start >= s.len {
		return 0, false
	}
	mut val := 0
	for i := start; i < s.len; i++ {
		b := s[i]
		if b < `0` || b > `9` {
			return 0, false
		}
		if val > 1000000 {
			return 0, false
		}
		val = val * 10 + int(b - `0`)
	}
	return if neg { -val } else { val }, true
}

fn has_wrapping_label(n &DomNode) bool {
	mut cur := n.parent
	for cur != unsafe { nil } {
		if cur.node_type == .element && cur.tag_name.to_lower() == 'label' {
			return true
		}
		cur = cur.parent
	}
	return false
}

fn check_viewport_meta(content string, line int, mut findings []string) {
	for raw_part in content.split(',') {
		part := raw_part.trim_space().to_lower()
		eq := part.index('=') or { continue }
		key := part[..eq].trim_space()
		val := part[eq + 1..].trim_space()
		if key == 'user-scalable' && (val == 'no' || val == '0' || val == 'false') {
			findings << 'WCAG viewport disables zoom (user-scalable=${val}) at line ${line}'
		}
		if key == 'maximum-scale' {
			num := val.f64()
			if val.len == 0 || (num <= 0.0 && val != '0') || num < 2.0 {
				findings << 'WCAG viewport maximum-scale=${val} (< 2) restricts zoom at line ${line}'
			}
		}
	}
}

fn walk_wcag_collect(n &DomNode, mut id_counts map[string]int, mut id_lines map[string]int, mut label_fors map[string]bool, mut controls []&DomNode, mut buttons []&DomNode, mut titles []&DomNode, mut htmls []&DomNode, mut viewports []&DomNode, mut mains []&DomNode, mut navs []&DomNode, mut findings []string) {
	if n.node_type == .element {
		tag_low := n.tag_name.to_lower()
		if tag_low == 'html' {
			htmls << unsafe { n }
		} else if tag_low == 'title' {
			titles << unsafe { n }
		} else if tag_low == 'main' {
			mains << unsafe { n }
		} else if tag_low == 'nav' {
			navs << unsafe { n }
		} else if tag_low == 'button' {
			buttons << unsafe { n }
		} else if tag_low == 'meta' && n.get_attribute('name').trim_space().to_lower() == 'viewport' {
			viewports << unsafe { n }
		} else if tag_low == 'label' {
			for_id := n.get_attribute('for').trim_space()
			if for_id.len > 0 {
				label_fors[for_id] = true
			}
		}
		if n.has_attribute('autofocus') {
			findings << 'WCAG autofocus attribute banned on <${n.tag_name}> at line ${n.line}'
		}
		if n.has_attribute('id') {
			id_val := n.get_attribute('id')
			if id_val.len > 0 {
				id_counts[id_val] = (id_counts[id_val] or { 0 }) + 1
				if id_counts[id_val] > 1 {
					first_line := id_lines[id_val] or { 0 }
					findings << 'WCAG duplicate id="${id_val}" at line ${n.line} (first seen line ${first_line})'
				} else {
					id_lines[id_val] = n.line
				}
			}
		}
		if n.has_attribute('tabindex') {
			raw_ti := n.get_attribute('tabindex')
			ti, ok := parse_strict_int(raw_ti)
			if !ok {
				findings << 'WCAG non-integer tabindex="${raw_ti}" on <${n.tag_name}> at line ${n.line}'
			} else if ti != 0 && ti != -1 {
				findings << 'WCAG positive/invalid tabindex="${raw_ti}" on <${n.tag_name}> at line ${n.line} (must be 0 or -1)'
			}
		}
		if tag_low == 'input' {
			inp_type := n.get_attribute('type').trim_space().to_lower()
			if inp_type !in ['hidden', 'submit', 'reset', 'button', 'image'] {
				controls << unsafe { n }
			}
		} else if tag_low == 'select' || tag_low == 'textarea' {
			controls << unsafe { n }
		}
	}
	for c in n.children {
		walk_wcag_collect(c, mut id_counts, mut id_lines, mut label_fors, mut controls, mut buttons, mut titles, mut htmls, mut viewports, mut mains, mut navs, mut findings)
	}
}

fn is_bare_non_descriptive_label(name string) bool {
	s := name.trim_space()
	if s.len == 0 {
		return true
	}
	for r in s.runes() {
		if (r >= `a` && r <= `z`) || (r >= `A` && r <= `Z`) || (r >= `0` && r <= `9`) {
			return false
		}
	}
	return true
}

fn button_accessible_name(btn &DomNode, id_nodes map[string]&DomNode) string {
	aria := btn.get_attribute('aria-label').trim_space()
	if aria.len > 0 {
		return aria
	}
	lby := btn.get_attribute('aria-labelledby').trim_space()
	if lby.len > 0 {
		mut parts := []string{}
		for ref in lby.split_any(' \t\r\n') {
			r := ref.trim_space()
			if r.len > 0 {
				if target := id_nodes[r] {
					t := target.text_content().trim_space()
					if t.len > 0 {
						parts << t
					}
				}
			}
		}
		if parts.len > 0 {
			return parts.join(' ')
		}
	}
	txt := btn.text_content().trim_space()
	if txt.len > 0 {
		return txt
	}
	return btn.get_attribute('title').trim_space()
}

fn collect_id_nodes(n &DomNode, mut out map[string]&DomNode) {
	if n.node_type == .element {
		id_val := n.get_attribute('id').trim_space()
		if id_val.len > 0 && id_val !in out {
			out[id_val] = unsafe { n }
		}
	}
	for c in n.children {
		collect_id_nodes(c, mut out)
	}
}

pub fn audit_wcag_html(html_src string) []string {
	mut findings := []string{}
	doc := parse_html(html_src)
	mut id_counts := map[string]int{}
	mut id_lines := map[string]int{}
	mut label_fors := map[string]bool{}
	mut controls := []&DomNode{}
	mut buttons := []&DomNode{}
	mut titles := []&DomNode{}
	mut htmls := []&DomNode{}
	mut viewports := []&DomNode{}
	mut mains := []&DomNode{}
	mut navs := []&DomNode{}
	walk_wcag_collect(doc.root, mut id_counts, mut id_lines, mut label_fors, mut controls, mut buttons, mut titles, mut htmls, mut viewports, mut mains, mut navs, mut findings)
	mut id_nodes := map[string]&DomNode{}
	collect_id_nodes(doc.root, mut id_nodes)

	if mains.len == 0 {
		findings << 'WCAG missing <main> landmark'
	}
	if navs.len == 0 {
		findings << 'WCAG missing <nav> landmark'
	}

	if htmls.len == 0 {
		findings << 'WCAG missing <html> element'
	} else {
		lang := htmls[0].get_attribute('lang').trim_space()
		if lang.len == 0 {
			findings << 'WCAG <html lang> missing or empty at line ${htmls[0].line}'
		}
	}

	if titles.len == 0 {
		findings << 'WCAG missing <title> element'
	} else if titles.len > 1 {
		findings << 'WCAG duplicate <title> elements (count=${titles.len})'
	} else if titles[0].text_content().trim_space().len == 0 {
		findings << 'WCAG empty <title> element at line ${titles[0].line}'
	}

	for vp in viewports {
		check_viewport_meta(vp.get_attribute('content'), vp.line, mut findings)
	}

	for target_id, _ in label_fors {
		if target_id !in id_counts {
			findings << 'WCAG <label for="${target_id}"> references missing element id'
		}
	}

	for ctrl in controls {
		cid := ctrl.get_attribute('id').trim_space()
		has_for := cid.len > 0 && label_fors[cid]
		has_aria := ctrl.get_attribute('aria-label').trim_space().len > 0
		mut has_labelledby := false
		lby := ctrl.get_attribute('aria-labelledby').trim_space()
		if lby.len > 0 {
			mut all_exist := true
			for ref in lby.split_any(' \t\r\n') {
				r := ref.trim_space()
				if r.len > 0 && r !in id_counts {
					all_exist = false
					findings << 'WCAG aria-labelledby="${r}" on <${ctrl.tag_name}> at line ${ctrl.line} references missing id'
				}
			}
			has_labelledby = all_exist
		}
		if !has_for && !has_aria && !has_labelledby && !has_wrapping_label(ctrl) {
			id_desc := if cid.len > 0 { ' id="${cid}"' } else { '' }
			findings << 'WCAG unlabeled <${ctrl.tag_name}${id_desc}> at line ${ctrl.line}'
		}
	}

	mut sibling_btn_names := map[string]int{}
	for btn in buttons {
		b_name := button_accessible_name(btn, id_nodes)
		bid := btn.get_attribute('id').trim_space()
		bdesc := if bid.len > 0 { ' id="${bid}"' } else { '' }
		if is_bare_non_descriptive_label(b_name) {
			findings << 'WCAG <button${bdesc}> missing descriptive accessible name at line ${btn.line}'
			continue
		}
		par_ptr := voidptr(btn.parent)
		scope_key := '${par_ptr}|${b_name.to_lower()}'
		sibling_btn_names[scope_key] = (sibling_btn_names[scope_key] or { 0 }) + 1
		if sibling_btn_names[scope_key] > 1 {
			findings << 'WCAG duplicate sibling <button${bdesc}> accessible name "${b_name}" at line ${btn.line}'
		}
	}

	return findings
}
