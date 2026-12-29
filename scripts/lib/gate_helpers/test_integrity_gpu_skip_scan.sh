# Scope: scan_silent_gpu_skips extracted from scripts/gates/parity_runtime/test_integrity_gate.sh.
#        Thin wrapper: all scanning is implemented in compiled test_integrity_scan.v.
scan_silent_gpu_skips() {
  local root="$1"
  run_scan_check silent-gpu-skips "${root}"
}
