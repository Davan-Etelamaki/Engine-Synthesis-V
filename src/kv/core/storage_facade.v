// Thin L2 storage re-export facade inside kv.core so L4 scheduler stays free of
// direct storage imports (docs/ARCHITECTURE_STANDARD.md §4).
module core

import storage

pub type DiskTier = storage.DiskTier
pub type SessionSpillVault = storage.SessionSpillVault
pub type NativeMemoryStore = storage.NativeMemoryStore

pub fn new_disk_tier(dir string, max_mb int) DiskTier {
	return storage.new_disk_tier(dir, max_mb)
}

pub fn new_session_spill_vault(dir string) SessionSpillVault {
	return storage.new_session_spill_vault(dir)
}

pub fn new_native_memory_store(data_dir string) !&NativeMemoryStore {
	return storage.new_native_memory_store(data_dir)!
}

pub fn has_memory_tool_name(tool_names []string) bool {
	return storage.has_memory_tool_name(tool_names)
}
