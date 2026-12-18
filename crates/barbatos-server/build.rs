use std::path::{Path, PathBuf};
use std::process::Command;

fn resolve_git_dir(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start);
    while let Some(dir) = cur {
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            return Some(dot_git);
        }
        if dot_git.is_file() {
            if let Ok(text) = std::fs::read_to_string(&dot_git) {
                if let Some(rest) = text.trim().strip_prefix("gitdir:") {
                    let p = PathBuf::from(rest.trim());
                    return Some(if p.is_absolute() { p } else { dir.join(p) });
                }
            }
        }
        cur = dir.parent();
    }
    None
}

fn common_dir(dir: &Path) -> PathBuf {
    std::fs::read_to_string(dir.join("commondir"))
        .map(|p| dir.join(p.trim()))
        .unwrap_or_else(|_| dir.to_owned())
}
#[test]
fn linked_ref_root() {
    let root = std::env::current_dir()
        .unwrap()
        .join(format!(".git-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let git = root.join("private");
    std::fs::create_dir(&git).unwrap();
    std::fs::write(root.join(".git"), "gitdir: private\n").unwrap();
    assert_eq!(resolve_git_dir(&root), Some(git.clone()));
    assert_eq!(common_dir(&git), git);
    std::fs::write(git.join("commondir"), "../shared\n").unwrap();
    assert_eq!(
        common_dir(&git).join("refs/heads/main"),
        git.join("../shared/refs/heads/main")
    );
    std::fs::remove_dir_all(root).unwrap();
}
fn main() {
    let manifest_dir =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string()));
    if let Some(git_dir) = resolve_git_dir(&manifest_dir) {
        let head = git_dir.join("HEAD");
        println!("cargo:rerun-if-changed={}", head.display());
        if let Ok(head_text) = std::fs::read_to_string(&head) {
            if let Some(ref_path) = head_text.trim().strip_prefix("ref:") {
                let ref_file = common_dir(&git_dir).join(ref_path.trim());
                {
                    println!("cargo:rerun-if-changed={}", ref_file.display());
                }
            }
        }
        let packed = common_dir(&git_dir).join("packed-refs");
        if packed.exists() {
            println!("cargo:rerun-if-changed={}", packed.display());
        }
    }

    let git_sha = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(&manifest_dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());

    let commit_ts = Command::new("git")
        .args(["show", "-s", "--format=%cI", "HEAD"])
        .current_dir(&manifest_dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());

    println!("cargo:rustc-env=BARBATOS_BUILD_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=BARBATOS_BUILD_COMMIT_AT={commit_ts}");
}
