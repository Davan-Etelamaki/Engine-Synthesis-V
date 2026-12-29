// Scope: VisionWeightScratch pointer/capacity reset invariants on free/reallocation.
// Targets: VisionWeightScratch.free_all and pad_x/pad_y/w_recon nil+zero-cap invariants.
// Invariants: Freeing scratch buffers always clears both device pointer and capacity to nil/0.
module multimodal

import contracts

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

fn test_vision_encoder_set_device_weights_skips_nil_and_unknown() {
	vidx := VisionTensorIndex{
		tensors: {
			'vision.keep': contracts.VisionTensorLoc{}
			'vision.nil':  contracts.VisionTensorLoc{}
		}
	}
	mut ve := new_vision_encoder('', contracts.EmptyVisionTensorSource{}, vidx, 0, 0)
	defer {
		ve.close()
	}
	mut dummy := u64(0x1234)
	keep_ptr := voidptr(&dummy)
	ve.set_device_weights({
		'vision.keep':    keep_ptr
		'vision.nil':     unsafe { nil }
		'vision.unknown': keep_ptr
	})
	assert ve.device_ptrs.len == 1
	assert 'vision.keep' in ve.device_ptrs
	assert (ve.device_ptrs['vision.keep'] or { unsafe { nil } }) == keep_ptr
	assert 'vision.nil' !in ve.device_ptrs
	assert 'vision.unknown' !in ve.device_ptrs
}
