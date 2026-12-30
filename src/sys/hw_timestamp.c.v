// Portable hardware timestamp counter (rdtscp on x86_64 non-tinyc builds,
// CLOCK_MONOTONIC fallback otherwise) and CPU spin-loop pause hint.
module sys

import time

$if amd64 {
	$if !tinyc {
		#include <x86intrin.h>
	}
}

$if amd64 {
	$if !tinyc {
		fn C.__rdtscp(aux &u32) u64
		fn C._mm_pause()
	}
}

// hw_rdtscp_raw returns a raw monotonic timestamp (rdtscp on amd64 non-tinyc,
// time.sys_mono_now() fallback otherwise).
@[inline]
pub fn hw_rdtscp_raw() u64 {
	$if amd64 {
		$if !tinyc {
			mut aux := u32(0)
			return C.__rdtscp(&aux)
		}
	}
	raw_ns := time.sys_mono_now()
	return if raw_ns > 0 { u64(raw_ns) } else { u64(0) }
}

// cpu_relax_pause emits a spin-loop pause hint (_mm_pause on amd64 non-tinyc).
@[inline]
pub fn cpu_relax_pause() {
	$if amd64 {
		$if !tinyc {
			C._mm_pause()
		}
	}
}
