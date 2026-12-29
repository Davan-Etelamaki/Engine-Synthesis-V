// Lock-free read-only catalog and metadata snapshot for image routes, tokenize,
// prompt-assist context resolution, and extra-networks listings. Updated under
// ImageServerState.mu on engine configure/clear/load/unload/refresh/upload/delete
// so active inference or preprocessing never blocks catalog or arch lookups.
module image_routes
import server.wire

pub struct ImageCatalogControlNet {
pub:
	name string
	arch string
}

pub struct ImageCatalogSnapshot {
pub:
	enabled            bool
	active_model       string
	active_arch        string
	model_arches       map[string]string
	controlnets        []ImageCatalogControlNet
	lora_names         []string
	ready_neural       []string
	lora_dir           string
	embeddings_dir     string
	controlnet_dir     string
	models_json        string
	loras_json         string
	embeddings_json    string
	controlnets_json   string
	preprocessors_json string
	samplers_json      string
	presets_json       string
	assets_json        string
	sdapi_lora_rows    []string
	sdapi_emb_rows     []string
	sdapi_cn_rows      []string
}

pub fn update_image_catalog_snapshot_locked(st &ImageServerState) {
	mut snap := ImageCatalogSnapshot{
		lora_dir:       st.lora_dir
		embeddings_dir: st.embeddings_dir
		controlnet_dir: st.controlnet_dir
	}
	if st.enabled && st.engine != unsafe { nil } {
		sum := st.engine.health_summary()
		mut model_arches := map[string]string{}
		models := st.engine.list_models()
		mut model_rows := []string{cap: models.len}
		for m in models {
			if m.name.len > 0 && m.arch.len > 0 && m.arch != 'unknown' {
				model_arches[m.name] = m.arch.trim_space().to_lower()
			}
			defs := recommended_image_defaults(m.name, m.arch)
			rec := recommended_defaults_json(&defs)
			model_rows << '{"name":${wire.jstr(m.name)},"arch":${wire.jstr(m.arch)},"size_bytes":${m.size_bytes},"mtime_sec":${m.mtime_sec},"loaded":${m.loaded},"supports_rgba":${m.supports_rgba},"supports_edit":${m.supports_edit},"supports_controlnet":${m.supports_controlnet},"recommended":${rec}}'
		}
		for p in st.pipelines.list() {
			if p.id.len > 0 && p.arch.len > 0 && p.arch != 'unknown' {
				model_arches[p.id] = p.arch.trim_space().to_lower()
			}
		}
		reg_list := st.pipelines.list()
		active_reg := if _ := st.pipelines.get(sum.active_model) { true } else { false }
		loras := st.engine.list_loras()
		mut lora_rows := []string{cap: loras.len}
		mut sdapi_lora_rows := []string{cap: loras.len}
		mut lora_names := []string{cap: loras.len}
		for l in loras {
			if l.name.trim_space().len > 0 {
				lora_names << l.name.trim_space()
			}
			lora_rows << '{"name":${wire.jstr(l.name)},"arch":${wire.jstr(l.arch)},"size_bytes":${l.size_bytes},"mtime_sec":${l.mtime_sec},"cached":${l.cached}}'
			sdapi_lora_rows << '{"name":${wire.jstr(l.name)},"arch":${wire.jstr(l.arch)},"type":"lora","size_bytes":${l.size_bytes},"cached":${l.cached}}'
		}
		embs := st.engine.list_embeddings()
		mut emb_rows := []string{cap: embs.len}
		mut sdapi_emb_rows := []string{cap: embs.len}
		for e in embs {
			emb_rows << '{"name":${wire.jstr(e.name)},"trigger":${wire.jstr(e.trigger)},"size_bytes":${e.size_bytes},"mtime_sec":${e.mtime_sec},"num_tokens":${e.num_tokens},"loaded":${e.loaded}}'
			sdapi_emb_rows << '{"name":${wire.jstr(e.name)},"trigger":${wire.jstr(e.trigger)},"type":"embedding","size_bytes":${e.size_bytes},"loaded":${e.loaded}}'
		}
		cns := st.engine.list_controlnets()
		mut cn_rows := []string{cap: cns.len}
		mut sdapi_cn_rows := []string{cap: cns.len}
		mut cn_meta := []ImageCatalogControlNet{cap: cns.len}
		for c in cns {
			cn_meta << ImageCatalogControlNet{
				name: c.name
				arch: c.arch
			}
			cn_rows << '{"name":${wire.jstr(c.name)},"arch":${wire.jstr(c.arch)},"size_bytes":${c.size_bytes},"mtime_sec":${c.mtime_sec},"cached":${c.cached}}'
			sdapi_cn_rows << '{"name":${wire.jstr(c.name)},"arch":${wire.jstr(c.arch)},"type":"controlnet","size_bytes":${c.size_bytes},"cached":${c.cached}}'
		}
		preprocs := st.engine.list_preprocessors()
		ready_neural := st.engine.ready_neural_preprocessors()
		mut pre_rows := []string{cap: preprocs.len}
		for p in preprocs {
			ready := !p.needs_neural_weights || p.name.trim_space().to_lower() in ready_neural
			pre_rows << '{"name":${wire.jstr(p.name)},"description":${wire.jstr(p.description)},"uses_gpu":${p.uses_gpu},"needs_neural_weights":${p.needs_neural_weights},"ready":${ready}}'
		}
		samplers := st.engine.list_samplers()
		mut samp_rows := []string{cap: samplers.len}
		for s in samplers {
			mut sch := []string{cap: s.schedulers.len}
			for sc in s.schedulers {
				sch << wire.jstr(sc)
			}
			samp_rows << '{"id":${wire.jstr(s.id)},"name":${wire.jstr(s.name)},"schedulers":[${sch.join(',')}]}'
		}
		presets := st.engine.list_presets()
		mut preset_rows := []string{cap: presets.len}
		for p in presets {
			preset_rows << '{"name":${wire.jstr(p.name)},"description":${wire.jstr(p.description)},"stages_count":${p.default_stages.len},"transparent":${p.default_background == .transparent}}'
		}
		snap = ImageCatalogSnapshot{
			enabled:            true
			active_model:       sum.active_model
			active_arch:        sum.active_arch
			model_arches:       model_arches
			controlnets:        cn_meta
			lora_names:         lora_names
			ready_neural:       ready_neural.clone()
			lora_dir:           st.lora_dir
			embeddings_dir:     st.embeddings_dir
			controlnet_dir:     st.controlnet_dir
			models_json:        '{"active_model":${wire.jstr(sum.active_model)},"active_arch":${wire.jstr(sum.active_arch)},"pipelines_count":${reg_list.len},"active_pipeline_registered":${active_reg},"models":[${model_rows.join(',')}]}'
			loras_json:         '{"loras":[${lora_rows.join(',')}]}'
			embeddings_json:    '{"embeddings":[${emb_rows.join(',')}]}'
			controlnets_json:   '{"controlnets":[${cn_rows.join(',')}]}'
			preprocessors_json: '{"preprocessors":[${pre_rows.join(',')}]}'
			samplers_json:      '{"samplers":[${samp_rows.join(',')}]}'
			presets_json:       '{"presets":[${preset_rows.join(',')}]}'
			assets_json:        format_assets_inventory_json(st)
			sdapi_lora_rows:    sdapi_lora_rows
			sdapi_emb_rows:     sdapi_emb_rows
			sdapi_cn_rows:      sdapi_cn_rows
		}
	}
	mut sst := unsafe { st }
	sst.catalog_mu.@lock()
	sst.catalog_snap = snap
	sst.catalog_mu.unlock()
}

pub fn read_image_catalog_snapshot(mut irh ImageRoutesHandler) ImageCatalogSnapshot {
	mut st := irh.image_state
	st.catalog_mu.@lock()
	s := ImageCatalogSnapshot{
		enabled:            st.catalog_snap.enabled
		active_model:       st.catalog_snap.active_model
		active_arch:        st.catalog_snap.active_arch
		model_arches:       st.catalog_snap.model_arches.clone()
		controlnets:        st.catalog_snap.controlnets.clone()
		lora_names:         st.catalog_snap.lora_names.clone()
		ready_neural:       st.catalog_snap.ready_neural.clone()
		lora_dir:           st.catalog_snap.lora_dir
		embeddings_dir:     st.catalog_snap.embeddings_dir
		controlnet_dir:     st.catalog_snap.controlnet_dir
		models_json:        st.catalog_snap.models_json
		loras_json:         st.catalog_snap.loras_json
		embeddings_json:    st.catalog_snap.embeddings_json
		controlnets_json:   st.catalog_snap.controlnets_json
		preprocessors_json: st.catalog_snap.preprocessors_json
		samplers_json:      st.catalog_snap.samplers_json
		presets_json:       st.catalog_snap.presets_json
		assets_json:        st.catalog_snap.assets_json
		sdapi_lora_rows:    st.catalog_snap.sdapi_lora_rows.clone()
		sdapi_emb_rows:     st.catalog_snap.sdapi_emb_rows.clone()
		sdapi_cn_rows:      st.catalog_snap.sdapi_cn_rows.clone()
	}
	st.catalog_mu.unlock()
	return s
}

fn catalog_lookup_model_arch(mut irh ImageRoutesHandler, model_name string) string {
	target := model_name.trim_space()
	snap := read_image_catalog_snapshot(mut irh)
	if !snap.enabled {
		return infer_image_arch_from_name(target)
	}
	if target.len > 0 {
		if arch := snap.model_arches[target] {
			if arch.len > 0 && arch != 'unknown' {
				return arch
			}
		}
		return infer_image_arch_from_name(target)
	}
	if snap.active_arch.len > 0 && snap.active_arch != 'unknown' {
		return snap.active_arch
	}
	return ''
}
