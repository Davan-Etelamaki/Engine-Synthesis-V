// Thin libzstd C FFI boundary gated strictly on Linux + `-d zstd` so builds
// without libzstd-dev incur zero `-lzstd` link dependency and fail closed.
module sys

$if linux {
	$if zstd ? {
		#flag linux -lzstd
		#include <zstd.h>
	}
}

$if linux {
	$if zstd ? {
		fn C.ZSTD_createCCtx() voidptr
		fn C.ZSTD_freeCCtx(cctx voidptr) u64
		fn C.ZSTD_createDCtx() voidptr
		fn C.ZSTD_freeDCtx(dctx voidptr) u64
		fn C.ZSTD_compressBound(src_size u64) u64
		fn C.ZSTD_compressCCtx(cctx voidptr, dst voidptr, dst_capacity u64, src voidptr, src_size u64, compression_level int) u64
		fn C.ZSTD_getFrameContentSize(src voidptr, src_size u64) u64
		fn C.ZSTD_decompressDCtx(dctx voidptr, dst voidptr, dst_capacity u64, src voidptr, src_size u64) u64
		fn C.ZSTD_isError(code u64) u32
		fn C.ZSTD_getErrorName(code u64) &char
	}
}

pub const zstd_contentsize_unknown = u64(0xffffffffffffffff)
pub const zstd_contentsize_error = u64(0xfffffffffffffffe)

// zstd_available reports whether real libzstd linking is enabled in this build.
pub fn zstd_available() bool {
	$if linux {
		$if zstd ? {
			return true
		}
	}
	return false
}

pub fn zstd_create_cctx() voidptr {
	$if linux {
		$if zstd ? {
			return C.ZSTD_createCCtx()
		}
	}
	return unsafe { nil }
}

pub fn zstd_free_cctx(cctx voidptr) u64 {
	$if linux {
		$if zstd ? {
			return C.ZSTD_freeCCtx(cctx)
		}
	}
	return 0
}

pub fn zstd_create_dctx() voidptr {
	$if linux {
		$if zstd ? {
			return C.ZSTD_createDCtx()
		}
	}
	return unsafe { nil }
}

pub fn zstd_free_dctx(dctx voidptr) u64 {
	$if linux {
		$if zstd ? {
			return C.ZSTD_freeDCtx(dctx)
		}
	}
	return 0
}

pub fn zstd_compress_bound(src_size u64) u64 {
	$if linux {
		$if zstd ? {
			return C.ZSTD_compressBound(src_size)
		}
	}
	return 0
}

pub fn zstd_compress_cctx(cctx voidptr, dst voidptr, dst_cap u64, src voidptr, src_size u64, level int) u64 {
	if cctx == unsafe { nil } || dst == unsafe { nil } || dst_cap == 0
		|| (src == unsafe { nil } && src_size > 0) {
		return zstd_contentsize_error
	}
	$if linux {
		$if zstd ? {
			return C.ZSTD_compressCCtx(cctx, dst, dst_cap, src, src_size, level)
		}
	}
	return zstd_contentsize_error
}

pub fn zstd_frame_content_size(src voidptr, src_size u64) u64 {
	if src == unsafe { nil } || src_size == 0 {
		return zstd_contentsize_error
	}
	$if linux {
		$if zstd ? {
			return C.ZSTD_getFrameContentSize(src, src_size)
		}
	}
	return zstd_contentsize_error
}

pub fn zstd_decompress_dctx(dctx voidptr, dst voidptr, dst_cap u64, src voidptr, src_size u64) u64 {
	if dctx == unsafe { nil } || (dst == unsafe { nil } && dst_cap > 0)
		|| (src == unsafe { nil } && src_size > 0) || src_size == 0 {
		return zstd_contentsize_error
	}
	$if linux {
		$if zstd ? {
			return C.ZSTD_decompressDCtx(dctx, dst, dst_cap, src, src_size)
		}
	}
	return zstd_contentsize_error
}

pub fn zstd_is_error(code u64) bool {
	$if linux {
		$if zstd ? {
			return C.ZSTD_isError(code) != 0
		}
	}
	return code != 0
}

pub fn zstd_error_name(code u64) string {
	$if linux {
		$if zstd ? {
			return unsafe { cstring_to_vstring(C.ZSTD_getErrorName(code)) }
		}
	}
	return 'zstd unavailable (requires Linux build with -d zstd and libzstd-dev)'
}
