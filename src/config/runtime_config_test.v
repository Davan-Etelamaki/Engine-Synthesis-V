module config

fn test_draft_mode_knob_descriptor_includes_dflash() {
	descs := knob_descriptors()
	assert 'draft_mode' in descs
	dm := descs['draft_mode']
	assert dm.typ == 'enum'
	assert dm.hot
	assert 'dflash' in dm.enum_values
	assert dm.enum_values == ['mtp', 'dflash', 'ngram', 'off']
}
