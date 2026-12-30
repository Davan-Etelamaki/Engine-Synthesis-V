// Data-URL multimodal cache regression tests: cache-full registration is best-effort,
// the encoder cache path is reused, and no duplicate raw-cache insertion can evict embeds.
module integration

import config
import contracts
import crypto.sha256
import encoding.base64
import kv.core
import model.qwen4
import multimodal
import net.http as nhttp
import server.http as server_http
import server.infra
import x.json2

fn vdurl_vision_model(limit_mb int) multimodal.VisionEncoder {
	return multimodal.VisionEncoder{
		vcfg:          multimodal.VisionModelConfig{
			patch_size:            16
			temporal_patch_size:   2
			spatial_merge_size:    2
			is_pixtral:            false
			out_hidden_size:       4
			vision_start_token_id: 900
			image_token_id:        901
			vision_end_token_id:   902
			image_mean:            [f32(0.5), f32(0.5), f32(0.5)]!
			image_std:             [f32(0.5), f32(0.5), f32(0.5)]!
		}
		cache:         multimodal.new_multimodal_cache(multimodal.ImagePatchConfig{
			enabled:         true
			sysmem_cache_mb: limit_mb
		})
		encoder_cache: multimodal.new_vision_encoder_cache(8, u64(64 * 1024 * 1024))
	}
}

fn vdurl_model_with_vision() &qwen4.Qwen4ExpModel {
	return &qwen4.Qwen4ExpModel{
		vision_idx: multimodal.VisionTensorIndex{
			tensors: {
				'dummy.vision.weight': contracts.VisionTensorLoc{}
			}
		}
	}
}

fn vdurl_embed_cache_key(raw []u8, vcfg multimodal.VisionModelConfig) u64 {
	cfg_hash := multimodal.vision_cache_config_hash(vcfg)
	raw_sha := multimodal.compute_image_sha256_hex(raw)
	digest := sha256.sum256('raw=${raw_sha}|cfg=${cfg_hash}'.bytes()).hex()
	mut h := u64(0)
	for i := 0; i < 16 && i < digest.len; i++ {
		c := digest[i]
		nib := if c >= `0` && c <= `9` {
			u64(c - `0`)
		} else if c >= `a` && c <= `f` {
			u64(c - `a` + 10)
		} else {
			u64(0)
		}
		h = (h << 4) | nib
	}
	return if h == 0 { u64(1) } else { h }
}

fn vdurl_tokens_for(raw []u8, vcfg multimodal.VisionModelConfig, n_embeds int) (multimodal.EncodedImageTokens, u64, string) {
	img_hash := vdurl_embed_cache_key(raw, vcfg)
	sha := multimodal.compute_image_sha256_hex(raw)
	tok := multimodal.EncodedImageTokens{
		embeds_f16:  []u16{len: n_embeds, init: u16(0x3c00)}
		num_tokens:  4
		hidden_size: 4
		grid_t:      1
		grid_h:      2
		grid_w:      2
		img_hash:    img_hash
	}
	return tok, img_hash, sha
}

fn test_multimodal_data_url_cache_full_is_nonfatal_and_reusable() {
	// A 2 MiB data-URL image exceeds a 1 MiB MultimodalCache. The old path re-fetched the
	// URL and made raw-cache insertion a fatal request error. Now the encoder's embed+sha
	// cache serves the request, and the request is reused without capacity failures.
	raw := []u8{len: 2 * 1024 * 1024, init: u8(7)}
	mut ve := vdurl_vision_model(1)
	tok, img_hash, sha := vdurl_tokens_for(raw, ve.vcfg, 16)
	assert ve.cache.insert_embeds_with_sha256(img_hash, sha, tok)
	mut mdl := vdurl_model_with_vision()
	mdl.vision_enc = &ve
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'vision-cache-test' })
	mut pt := core.new_page_table(8, 256, true, true)
	mut h := server_http.new_handler(mut cs, mut pt, server_http.ServerOptions{
		model:   mdl
		dry_run: true
	})
	defer {
		h.close_resources()
	}
	url := 'data:image/png;base64,' + base64.encode(raw)
	media := [infra.MediaAttachment{
		kind: 'image'
		url:  url
	}]
	ids, spans := h.prepare_multimodal_tokens('look <|esv_media_0|>', media) or {
		assert false, 'cache-full data URL request must not fail: ${err}'
		return
	}
	assert ids.len > 0
	assert spans.len == 1
	assert spans[0].img_hash == img_hash
	assert spans[0].num_tokens == tok.num_tokens
	assert ve.cache.get_embeds_by_sha256(sha) != none
	assert ve.cache.get_embeds(img_hash) != none

	ids2, spans2 := h.prepare_multimodal_tokens('look <|esv_media_0|>', media) or {
		assert false, 'second data URL request must reuse cache: ${err}'
		return
	}
	assert ids2 == ids
	assert spans2.len == 1 && spans2[0].img_hash == img_hash
	assert ve.cache.get_embeds_by_sha256(sha) != none

	// Regression: VisionEncoderCache.len() locks c.mu internally; neither telemetry
	// snapshot (on_vision_cache_len) nor /v1/runtime/multimodal (multimodal_snapshot_fn)
	// may call it while already holding encoder_cache.mu (self-deadlock).
	// prepare_multimodal_tokens promotes the cached embed into encoder_cache via
	// ensure_image_tokens_resident, so refresh_telemetry_snapshot sees 1 + 1 == 2.
	h.refresh_telemetry_snapshot()
	tel_snap := h.get_telemetry_snapshot()
	assert tel_snap.vision_cache_entries == 2
	mm_resp := h.handle_route(nhttp.Request{
		method: .get
		url:    '/v1/runtime/multimodal'
	}, '/v1/runtime/multimodal', map[string]string{})
	assert mm_resp.status_code == 200
	mm_obj := json2.decode[json2.Any](mm_resp.body) or {
		assert false, 'invalid /v1/runtime/multimodal json: ${err}'
		return
	}.as_map()
	assert (mm_obj['vision_attached'] or { json2.Any(false) }).bool() == true
	assert (mm_obj['cached_embeds'] or { json2.Any(-1) }).int() == 1
	assert (mm_obj['ve_entries'] or { json2.Any(-1) }).int() == 1
}

fn test_multimodal_data_url_raw_insert_does_not_evict_embeddings() {
	// Embedding entry is 600 KB (300000 u16) in a 1 MiB cache; the raw 600 KB image would
	// previously be inserted as an auxiliary raw entry and evict the embedding it was
	// meant to accompany. With the unused insertion removed the embed survives reuse.
	raw := []u8{len: 600 * 1024, init: u8(9)}
	mut ve := vdurl_vision_model(1)
	tok, img_hash, sha := vdurl_tokens_for(raw, ve.vcfg, 300000)
	assert ve.cache.insert_embeds_with_sha256(img_hash, sha, tok)
	// Pre-existing raw entry is also preserved/accounted independently.
	mut mdl := vdurl_model_with_vision()
	mdl.vision_enc = &ve
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'vision-cache-test-2' })
	mut pt := core.new_page_table(8, 256, true, true)
	mut h := server_http.new_handler(mut cs, mut pt, server_http.ServerOptions{
		model:   mdl
		dry_run: true
	})
	defer {
		h.close_resources()
	}
	url := 'data:image/png;base64,' + base64.encode(raw)
	media := [infra.MediaAttachment{
		kind: 'image'
		url:  url
	}]
	_, spans := h.prepare_multimodal_tokens('look <|esv_media_0|>', media) or {
		assert false, 'data URL request must succeed while cache is near capacity: ${err}'
		return
	}
	assert spans.len == 1 && spans[0].img_hash == img_hash
	embed := ve.cache.get_embeds_by_sha256(sha) or {
		assert false, 'embedding/sha entry must survive data URL request'
		return
	}
	assert embed.img_hash == img_hash
	assert embed.embeds_f16.len == 300000
}
