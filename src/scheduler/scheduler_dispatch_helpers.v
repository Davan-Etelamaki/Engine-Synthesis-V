module scheduler

fn (mut j Job) ingest_sam_delta(target_len int) {
	n := if target_len < j.tokens.len { target_len } else { j.tokens.len }
	if n < j.sam_ingested {
		j.sam.reset()
		j.sam_ingested = 0
	}
	if n <= j.sam_ingested {
		return
	}
	mut start := j.sam_ingested
	if j.sam.max_window > 0 && n - start > j.sam.max_window {
		j.sam.reset()
		start = n - j.sam.max_window
		j.sam.ingest(j.tokens[start..n])
	} else if start == j.sam.ingested {
		j.sam.ingest(j.tokens[..n])
	} else {
		for i := start; i < n; i++ {
			j.sam.extend(j.tokens[i])
		}
	}
	j.sam_ingested = n
}
