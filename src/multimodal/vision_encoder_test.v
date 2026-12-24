// Scope: VisionWeightScratch pointer/capacity reset invariants on free/reallocation.
// Targets: VisionWeightScratch.free_all and pad_x/pad_y/w_recon nil+zero-cap invariants.
// Invariants: Freeing scratch buffers always clears both device pointer and capacity to nil/0.
module multimodal

fn test_vision_weight_scratch_free_all_clears_pad_and_recon_state() {
	mut ws := VisionWeightScratch{}
	ws.pad_x_cap = 4096
	ws.pad_y_cap = 8192
	ws.w_recon_cap = 16384
	ws.free_all()
	assert ws.pad_x == unsafe { nil } && ws.pad_x_cap == 0
	assert ws.pad_y == unsafe { nil } && ws.pad_y_cap == 0
	assert ws.w_recon == unsafe { nil } && ws.w_recon_cap == 0
}
