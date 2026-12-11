# Conformance Vectors (FITQ-style)

Deterministic, model-free binary golden vectors generated from the ExLlamaV3 fork (`tests/cpu/`) and verified by `engine-synthesis --conformance`:

1. `nvfp4_quant_dequant.bin` — E2M1 + E4M3 page quantize/dequantize & SealKV `k_mean` subtraction round-trip.
2. `gdn_step_staged.bin` — Base+Stage GDN commit/discard bit-exactness against reference rewind.
3. `gr_mix_fold.bin` — Hyperconnections `gr_mix` ping-pong slot parity.
4. `page_hash.bin` — Chained KV page-hash continuity across L2/L3 tier boundaries.
