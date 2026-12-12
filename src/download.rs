//! Pure-Rust HuggingFace model downloader with streaming progress and SHA-256 verification.

use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Read, Write},
    path::Path,
};

pub const DEFAULT_HF_REPO: &str = "Azreal42/MoveDaRig";
/// Pinned HuggingFace Hub commit matching the `expected_sha256` values below (`v1.1`).
pub const DEFAULT_HF_REVISION: &str = "95924ff4a4750025d6d9e446fd06b2b80c184b3e";
pub const DEFAULT_HF_TAG: &str = "v1.1";
pub const DEFAULT_MODELS_DIR: &str = "models";

fn is_pinned_revision(repo: &str, revision: &str) -> bool {
    repo == DEFAULT_HF_REPO && (revision == DEFAULT_HF_REVISION || revision == DEFAULT_HF_TAG)
}

#[derive(Clone, Copy, Debug)]
pub struct ModelArtifact {
    pub remote_path: &'static str,
    pub local_rel: &'static str,
    pub expected_sha256: Option<&'static str>,
    pub description: &'static str,
}

/// Core weights required for MoveDaRig stereo & monocular inference (unified P1–P4 model + frozen V-JEPA 2.1 ViT-B/16).
pub const CORE_ARTIFACTS: &[ModelArtifact] = &[
    ModelArtifact {
        remote_path: "model_p4_mono.safetensors",
        local_rel: "model_p4_mono.safetensors",
        expected_sha256: Some("bd9cda0fda275359c7ca4e1ab64c62b0e8cbb6d14f6c07721b1f90562048b29f"),
        description: "MoveDaRig unified stereo + monocular weights (FP32 safetensors, ~228 MB)",
    },
    ModelArtifact {
        remote_path: "config_p4_mono.json",
        local_rel: "config_p4_mono.json",
        expected_sha256: None,
        description: "MoveDaRig unified model configuration",
    },
    ModelArtifact {
        remote_path: "vjepa21_vitb16.safetensors",
        local_rel: "vjepa21-vitb16/model.safetensors",
        expected_sha256: Some("5fb693d326248720e33466289a09464f98049a05045b7b640913ddac0562d21e"),
        description: "Frozen V-JEPA 2.1 ViT-B/16 temporal encoder (Meta MIT, safetensors, ~347 MB)",
    },
    ModelArtifact {
        remote_path: "vjepa21_vitb16_config.json",
        local_rel: "vjepa21-vitb16/config.json",
        expected_sha256: None,
        description: "V-JEPA 2.1 ViT-B/16 configuration",
    },
];

/// Optional base stereo-only checkpoint (without the P3/P4 joint kinematic completion prior).
pub const BASE_ARTIFACTS: &[ModelArtifact] = &[
    ModelArtifact {
        remote_path: "model.safetensors",
        local_rel: "model.safetensors",
        expected_sha256: None,
        description: "MoveDaRig base stereo weights (FP32 safetensors, ~178 MB)",
    },
    ModelArtifact {
        remote_path: "config.json",
        local_rel: "config.json",
        expected_sha256: None,
        description: "MoveDaRig base configuration",
    },
];

fn sha256_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn file_sha256(path: &Path) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(sha256_hex(&hasher.finalize()))
}

fn download_one(
    repo: &str,
    revision: &str,
    art: &ModelArtifact,
    dest_dir: &Path,
    force: bool,
    token: Option<&str>,
) -> Result<(), String> {
    let dst = dest_dir.join(art.local_rel);
    let expected_sha = if is_pinned_revision(repo, revision) {
        art.expected_sha256
    } else {
        None
    };
    if !force && dst.is_file() {
        if let Some(expected) = expected_sha {
            let actual = file_sha256(&dst)?;
            if actual == expected {
                println!("[skip] {} (SHA-256 verified)", dst.display());
                return Ok(());
            }
            println!(
                "[warn] {} checksum mismatch ({actual} != {expected}); re-downloading",
                dst.display()
            );
        } else {
            println!("[skip] {} (already present)", dst.display());
            return Ok(());
        }
    }

    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }

    let url = format!(
        "https://huggingface.co/{repo}/resolve/{revision}/{}",
        art.remote_path
    );
    println!("[fetch] {} -> {}", art.description, dst.display());

    let mut req = ureq::get(&url).header("User-Agent", "MoveDaRig/1.0");
    if let Some(tok) = token {
        if !tok.trim().is_empty() {
            req = req.header("Authorization", &format!("Bearer {}", tok.trim()));
        }
    }

    let response = req.call().map_err(|e| format!("GET {url} failed: {e}"))?;

    let content_len: Option<u64> = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    let part_path = dst.with_extension(format!(
        "{}.part",
        dst.extension().and_then(|s| s.to_str()).unwrap_or("bin")
    ));
    let mut out =
        File::create(&part_path).map_err(|e| format!("create {}: {e}", part_path.display()))?;
    let mut reader = response.into_body().into_reader();
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 256 * 1024];
    let mut written: u64 = 0;
    let mut last_mb: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("stream {url}: {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("write {}: {e}", part_path.display()))?;
        hasher.update(&buf[..n]);
        written += n as u64;
        let mb = written / (10 * 1024 * 1024);
        if mb > last_mb {
            last_mb = mb;
            if let Some(total) = content_len {
                let pct = (written as f64 / (total.max(1) as f64)) * 100.0;
                print!(
                    "\r        {:.1} / {:.1} MB ({:.0}%)",
                    written as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0),
                    pct
                );
            } else {
                print!("\r        {:.1} MB", written as f64 / (1024.0 * 1024.0));
            }
            let _ = io::stdout().flush();
        }
    }
    if last_mb > 0 {
        println!();
    }
    out.flush()
        .map_err(|e| format!("flush {}: {e}", part_path.display()))?;
    drop(out);

    let actual_sha = sha256_hex(&hasher.finalize());
    if let Some(expected) = expected_sha {
        if actual_sha != expected {
            let _ = std::fs::remove_file(&part_path);
            return Err(format!(
                "SHA-256 verification failed for {}: expected {expected}, got {actual_sha}",
                art.remote_path
            ));
        }
    } else if art.expected_sha256.is_some() {
        println!(
            "[info]  custom revision '{revision}'; skipped pinned {DEFAULT_HF_TAG} SHA-256 check for {}",
            art.remote_path
        );
    }

    if dst.exists() {
        let _ = std::fs::remove_file(&dst);
    }
    std::fs::rename(&part_path, &dst)
        .map_err(|e| format!("rename {} -> {}: {e}", part_path.display(), dst.display()))?;
    println!(
        "[ok]    {} ({:.2} MB, sha256={}...)",
        dst.display(),
        written as f64 / (1024.0 * 1024.0),
        &actual_sha[..12]
    );
    Ok(())
}

pub fn download_models(
    repo: &str,
    revision: &str,
    dest_dir: &Path,
    include_base: bool,
    force: bool,
) -> Result<(), String> {
    let token = std::env::var("HF_TOKEN").ok();
    std::fs::create_dir_all(dest_dir)
        .map_err(|e| format!("create dir {}: {e}", dest_dir.display()))?;

    for art in CORE_ARTIFACTS {
        download_one(repo, revision, art, dest_dir, force, token.as_deref())?;
    }
    if include_base {
        for art in BASE_ARTIFACTS {
            download_one(repo, revision, art, dest_dir, force, token.as_deref())?;
        }
    }
    println!(
        "\nAll inference weights are ready in {}.\n\
         Run inference with:\n  movedarig infer --canonical <canonical.json> --manifest <observations.json> --output <out.json> --save-arrays",
        dest_dir.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_hf_revision_is_pinned_sha_and_matches_artifacts() {
        assert_eq!(DEFAULT_HF_REVISION.len(), 40);
        assert!(DEFAULT_HF_REVISION
            .chars()
            .all(|c| matches!(c, '0'..='9' | 'a'..='f')));
        assert!(is_pinned_revision(DEFAULT_HF_REPO, DEFAULT_HF_REVISION));
        assert!(is_pinned_revision(DEFAULT_HF_REPO, DEFAULT_HF_TAG));
        assert!(!is_pinned_revision(DEFAULT_HF_REPO, "main"));
        assert!(!is_pinned_revision(DEFAULT_HF_REPO, "v1.0"));
        assert_eq!(
            CORE_ARTIFACTS[0].expected_sha256,
            Some("bd9cda0fda275359c7ca4e1ab64c62b0e8cbb6d14f6c07721b1f90562048b29f")
        );
    }
}
