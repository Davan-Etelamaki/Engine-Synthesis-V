module contracts

// Pure L0 callback contract enabling recovery.RecoveryManager to orchestrate
// durable quarantine-and-rebuild without importing draft.

// MmapRebuildFn reopens or reconstructs an mmap-backed store at `path` with capacity `cap`.
pub type MmapRebuildFn = fn (path string, cap int) !
