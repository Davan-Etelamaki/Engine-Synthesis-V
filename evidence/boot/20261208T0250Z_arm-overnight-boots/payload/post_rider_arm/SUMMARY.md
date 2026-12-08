POST-RIDER ARM SET SUMMARY (boot: engine 4b58c3ca6cce / kernels 2eddd6b635de)
samples: 72 (36 seq / 36 spec), 6 rounds x 6 variants, temp0 maxtok128
median dt: seq=0.442s spec=0.442s  spec/seq ratio=1.000 (tax side visible; graphs ON whole boot, drafted path eager)
draft windows: accepted=1632 proposed=13440 acc_rate=0.121
acc_by_source deltas: none=0/0, replay=1632/13440, gs_mtp_ride=0/0, mtp=0/0, ngram=0/0
GS lookup truth set: lookup_hits+0 chain_tokens+0 (tokens/hit=0.0)
es_gs_lookup_hit_rate(final)=0.0000 | legacy es_gs_hit_rate(final)=0.0000 | es_gs_misses_total delta=0 => lookup path NEVER EXECUTED this corpus (dormant, not starved); §6 unit-mix stays a structural defect, not demonstrated on this workload
delta es_completed_jobs_total = +72
delta es_decode_tokens_total = +9216
delta es_draft_accepted_total = +1632
delta es_draft_proposed_total = +13440
delta es_mtp_skipped_steps_total = +96
delta es_prefill_tokens_total = +2244
delta es_replay_hits_total = +240
delta es_rewinds_total = +11808
