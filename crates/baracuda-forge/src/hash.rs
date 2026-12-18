// Origin: guoqingbao/cudaforge@aa77db3 src/hash.rs (MIT OR Apache-2.0 per its Cargo.toml; no LICENSE file upstream);
// vs upstream after comment/whitespace stripping: 41 lines differ. See ../NOTICE.
// Credit: original work by Guoqing Bao (cudaforge, https://github.com/guoqingbao/cudaforge), declared `MIT OR Apache-2.0`
// in its Cargo.toml (checked at aa77db3 and 336033a); upstream ships no licence file, so no upstream licence text is reproduced here.
// SPDX-License-Identifier: MIT OR Apache-2.0
//! Build cache for incremental compilation.

use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const CACHE_FILENAME: &str = ".baracuda_forge_cache.json";

/// Build cache for tracking file modifications.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildCache {
    entries: HashMap<String, CacheEntry>,
    version: u32,
}

/// Entry for a single source file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct CacheEntry {
    /// SHA-256 hash of file content.
    pub content_hash: String,
    /// Combined hash of watched paths.
    #[serde(default)]
    pub watch_hash: String,
    /// Last modification time (Unix timestamp).
    pub modified_time: u64,
    /// Path to compiled object file.
    pub object_path: String,
    /// GPU architecture used for compilation (e.g., `"sm_90a"`).
    pub gpu_arch: String,
    /// Hash of extra args.
    pub args_hash: String,
}

impl Default for BuildCache {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            version: 1,
        }
    }
}

impl BuildCache {
    /// Load cache from build directory.
    pub fn load(build_dir: &Path) -> Self {
        let cache_path = build_dir.join(CACHE_FILENAME);

        if cache_path.exists()
            && let Ok(contents) = fs::read_to_string(&cache_path)
            && let Ok(cache) = serde_json::from_str::<BuildCache>(&contents)
        {
            return cache;
        }

        Self::default()
    }

    /// Save cache to build directory.
    pub fn save(&self, build_dir: &Path) -> Result<()> {
        let cache_path = build_dir.join(CACHE_FILENAME);
        let contents = serde_json::to_string_pretty(self)
            .map_err(|e| Error::CacheError(format!("Failed to serialize cache: {}", e)))?;

        fs::write(&cache_path, contents)
            .map_err(|e| Error::CacheError(format!("Failed to write cache: {}", e)))?;

        Ok(())
    }

    /// Check if a file needs recompilation.
    pub fn needs_rebuild(
        &self,
        source_path: &Path,
        object_path: &Path,
        gpu_arch: &str,
        args_hash: &str,
        watch_hash: &str,
    ) -> bool {
        let key = format!("{}:{}", source_path.display(), object_path.display());

        if !object_path.exists() {
            return true;
        }

        let entry = match self.entries.get(&key) {
            Some(e) => e,
            None => return true,
        };

        if entry.gpu_arch != gpu_arch
            || entry.args_hash != args_hash
            || entry.watch_hash != watch_hash
        {
            return true;
        }

        if let Ok(current_hash) = hash_file(source_path) {
            if current_hash != entry.content_hash {
                return true;
            }
        } else {
            return true;
        }

        if entry.object_path != object_path.to_string_lossy() {
            return true;
        }

        false
    }

    /// Update cache entry for a compiled file.
    pub fn update(
        &mut self,
        source_path: &Path,
        object_path: &Path,
        gpu_arch: &str,
        args_hash: &str,
        watch_hash: &str,
    ) -> Result<()> {
        let key = format!("{}:{}", source_path.display(), object_path.display());
        let content_hash = hash_file(source_path)?;

        let modified_time = source_path
            .metadata()
            .and_then(|m| m.modified())
            .map(|t| {
                t.duration_since(SystemTime::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs()
            })
            .unwrap_or(0);

        self.entries.insert(
            key,
            CacheEntry {
                content_hash,
                watch_hash: watch_hash.to_string(),
                modified_time,
                object_path: object_path.to_string_lossy().to_string(),
                gpu_arch: gpu_arch.to_string(),
                args_hash: args_hash.to_string(),
            },
        );

        Ok(())
    }

    /// Remove stale entries (files that no longer exist).
    pub fn cleanup(&mut self) {
        self.entries.retain(|key, entry| {
            let source_exists = source_path_from_key(key, &entry.object_path)
                .map(Path::new)
                .is_some_and(Path::exists);

            source_exists && Path::new(&entry.object_path).exists()
        });
    }
}

fn source_path_from_key<'a>(key: &'a str, object_path: &str) -> Option<&'a str> {
    let suffix = format!(":{}", object_path);
    key.strip_suffix(&suffix)
}

/// Lowercase-hex encode a digest. `sha2` 0.11's `finalize()` returns
/// `hybrid-array`'s `Array<u8, N>`, which (unlike the old `generic-array`
/// `GenericArray`) has no `LowerHex` impl — same bytes, same hex string per
/// input, just spelled out a byte at a time instead of via `{:x}`.
fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Compute SHA-256 hash of a file's contents.
pub(crate) fn hash_file(path: &Path) -> Result<String> {
    let mut file = fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 8192];

    loop {
        let bytes_read = file.read(&mut buffer)?;
        if bytes_read == 0 {
            break;
        }
        hasher.update(&buffer[..bytes_read]);
    }

    Ok(to_hex(&hasher.finalize()))
}

/// Hash a list of arguments for cache comparison.
pub(crate) fn hash_args(args: &[String]) -> String {
    let mut hasher = Sha256::new();
    for arg in args {
        hasher.update(arg.as_bytes());
        hasher.update(b"\0");
    }
    to_hex(&hasher.finalize())
}

/// What the toolchain looked like when an object was compiled. It is folded into the
/// cache's args hash, so a changed compiler, toolkit root or injected flag cannot reuse an
/// object built under the old one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ToolchainKey {
    /// Output of `nvcc --version` (empty when nvcc could not be run).
    pub nvcc_version: String,
    /// The `CUDA_PATH` environment value (empty when unset).
    pub cuda_path: String,
    /// The `NVCC_APPEND_FLAGS` environment value (empty when unset).
    pub nvcc_append_flags: String,
}

impl ToolchainKey {
    /// Read the key from the nvcc binary and the process environment.
    pub(crate) fn detect(nvcc: &Path) -> Self {
        let nvcc_version = std::process::Command::new(nvcc)
            .arg("--version")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        Self {
            nvcc_version,
            cuda_path: std::env::var("CUDA_PATH").unwrap_or_default(),
            nvcc_append_flags: std::env::var("NVCC_APPEND_FLAGS").unwrap_or_default(),
        }
    }
}

/// [`hash_args`] over the arguments plus the toolchain key.
pub(crate) fn hash_args_with_toolchain(args: &[String], toolchain: &ToolchainKey) -> String {
    let mut hasher = Sha256::new();
    hasher.update(hash_args(args).as_bytes());
    hasher.update(b"\0toolchain\0nvcc-version=");
    hasher.update(toolchain.nvcc_version.as_bytes());
    hasher.update(b"\0CUDA_PATH=");
    hasher.update(toolchain.cuda_path.as_bytes());
    hasher.update(b"\0NVCC_APPEND_FLAGS=");
    hasher.update(toolchain.nvcc_append_flags.as_bytes());
    to_hex(&hasher.finalize())
}

/// Compute a combined hash of multiple paths (files or directories).
pub(crate) fn hash_paths(paths: &[PathBuf]) -> String {
    let mut hasher = Sha256::new();

    let mut sorted_paths = paths.to_vec();
    sorted_paths.sort();

    for path in sorted_paths {
        if path.is_file() {
            if let Ok(h) = hash_file(&path) {
                hasher.update(path.to_string_lossy().as_bytes());
                hasher.update(b":");
                hasher.update(h.as_bytes());
                hasher.update(b"\0");
            }
        } else if path.is_dir() {
            let mut entries: Vec<_> = walkdir::WalkDir::new(&path)
                .into_iter()
                .filter_map(|e| e.ok())
                .filter(|e| {
                    let p = e.path();
                    p.is_file()
                        && matches!(
                            p.extension().and_then(|s| s.to_str()),
                            Some("h" | "cuh" | "hpp")
                        )
                })
                .collect();

            entries.sort_by(|a, b| a.path().cmp(b.path()));

            for entry in entries {
                if let Ok(h) = hash_file(entry.path()) {
                    hasher.update(entry.path().to_string_lossy().as_bytes());
                    hasher.update(b":");
                    hasher.update(h.as_bytes());
                    hasher.update(b"\0");
                }
            }
        }
    }

    to_hex(&hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn to_hex_matches_known_sha256_vector() {
        // Pins the cache-key hex format against a fixed NIST test vector, not
        // just internal consistency (see test_hash_args below) -- catches a
        // digest-encoding change (e.g. sha2's 0.10->0.11 generic-array->
        // hybrid-array switch, which dropped LowerHex) that would otherwise
        // silently invalidate every existing on-disk cache entry.
        let mut hasher = Sha256::new();
        hasher.update(b"abc");
        assert_eq!(
            to_hex(&hasher.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_hash_args() {
        let args1 = vec!["-O3".to_string(), "-std=c++17".to_string()];
        let args2 = vec!["-O3".to_string(), "-std=c++17".to_string()];
        let args3 = vec!["-O2".to_string(), "-std=c++17".to_string()];

        assert_eq!(hash_args(&args1), hash_args(&args2));
        assert_ne!(hash_args(&args1), hash_args(&args3));
    }

    fn key() -> ToolchainKey {
        ToolchainKey {
            nvcc_version: "Cuda compilation tools, release 13.3".to_string(),
            cuda_path: "C:/cuda/v13.3".to_string(),
            nvcc_append_flags: "-DX".to_string(),
        }
    }

    #[test]
    fn toolchain_hash_is_stable_and_differs_from_the_plain_args_hash() {
        let args = vec!["-O3".to_string()];
        assert_eq!(
            hash_args_with_toolchain(&args, &key()),
            hash_args_with_toolchain(&args, &key())
        );
        assert_ne!(hash_args_with_toolchain(&args, &key()), hash_args(&args));
    }

    #[test]
    fn each_toolchain_field_changes_the_hash() {
        let args = vec!["-O3".to_string()];
        let base = hash_args_with_toolchain(&args, &key());
        let mut v = key();
        v.nvcc_version = "Cuda compilation tools, release 13.5".to_string();
        assert_ne!(hash_args_with_toolchain(&args, &v), base, "nvcc version");
        let mut v = key();
        v.cuda_path = "C:/cuda/v13.5".to_string();
        assert_ne!(hash_args_with_toolchain(&args, &v), base, "CUDA_PATH");
        let mut v = key();
        v.nvcc_append_flags = String::new();
        assert_ne!(
            hash_args_with_toolchain(&args, &v),
            base,
            "NVCC_APPEND_FLAGS"
        );
    }

    #[test]
    fn a_toolchain_change_forces_a_rebuild_of_a_cached_object() {
        let mut root = std::env::temp_dir();
        root.push(format!(
            "baracuda-forge-toolchain-test-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let source = root.join("kernel.cu");
        let object = root.join("kernel.o");
        fs::write(&source, "__global__ void kernel() {}").unwrap();
        fs::write(&object, "object").unwrap();

        let args = vec!["-O3".to_string()];
        let old = hash_args_with_toolchain(&args, &key());
        let mut cache = BuildCache::default();
        cache
            .update(&source, &object, "sm_80", &old, "watch")
            .unwrap();
        // Control: same toolchain, nothing else changed: the cached object is reused.
        assert!(!cache.needs_rebuild(&source, &object, "sm_80", &old, "watch"));

        for (what, changed) in [
            (
                "nvcc version",
                ToolchainKey {
                    nvcc_version: "release 13.5".into(),
                    ..key()
                },
            ),
            (
                "CUDA_PATH",
                ToolchainKey {
                    cuda_path: "C:/cuda/v13.5".into(),
                    ..key()
                },
            ),
            (
                "NVCC_APPEND_FLAGS",
                ToolchainKey {
                    nvcc_append_flags: String::new(),
                    ..key()
                },
            ),
        ] {
            let new = hash_args_with_toolchain(&args, &changed);
            assert!(
                cache.needs_rebuild(&source, &object, "sm_80", &new, "watch"),
                "{what} changed but the object was reused"
            );
        }
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_cleanup_retains_valid_composite_key_entries() {
        let mut root = std::env::temp_dir();
        root.push(format!("baracuda-forge-hash-test-{}", std::process::id()));

        if root.exists() {
            let _ = fs::remove_dir_all(&root);
        }
        fs::create_dir_all(&root).unwrap();

        let source_path = root.join("kernel.cu");
        let object_path = root.join("kernel.o");
        fs::write(&source_path, "__global__ void kernel() {}").unwrap();
        fs::write(&object_path, "object").unwrap();

        let mut cache = BuildCache::default();
        cache
            .update(&source_path, &object_path, "sm_80", "args", "watch")
            .unwrap();

        cache.cleanup();
        assert_eq!(cache.entries.len(), 1);

        fs::remove_file(&source_path).unwrap();
        cache.cleanup();
        assert!(cache.entries.is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_source_path_from_key_with_colons_in_paths() {
        let key = "/tmp/src:dir/kernel.cu:/tmp/out:dir/kernel.o";
        let object_path = "/tmp/out:dir/kernel.o";

        assert_eq!(
            source_path_from_key(key, object_path),
            Some("/tmp/src:dir/kernel.cu")
        );
    }
}
