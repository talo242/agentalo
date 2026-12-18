//! The project's AGENTS.md files: finding them, and wording them for the model
//! and the user. Files from the repo root down to the working directory count.

use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use crate::context::{format_count, tokens};

const FILE_NAME: &str = "AGENTS.md";

pub struct File {
    pub path: PathBuf,
    /// The path relative to the repo root, for display.
    pub label: String,
    pub content: String,
}

#[derive(Default)]
pub struct Instructions {
    /// Repo root first, so the closest file comes last.
    pub files: Vec<File>,
    /// Files that exist but could not be read.
    pub problems: Vec<String>,
}

/// Read every AGENTS.md from the repo root down to `cwd`, or only the one in
/// `cwd` outside a repo. Missing and blank files are skipped.
pub fn load(cwd: &Path) -> Instructions {
    // `.git` is a file in a linked worktree.
    let root = cwd
        .ancestors()
        .find(|dir| dir.join(".git").exists())
        .unwrap_or(cwd);
    let mut dirs: Vec<&Path> = cwd
        .ancestors()
        .take_while(|dir| dir.starts_with(root))
        .collect();
    dirs.reverse();

    let mut found = Instructions::default();
    for path in dirs.into_iter().map(|dir| dir.join(FILE_NAME)) {
        match std::fs::read_to_string(&path) {
            Ok(text) if text.trim().is_empty() => {}
            Ok(text) => found.files.push(File {
                label: path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .display()
                    .to_string(),
                content: text.trim().to_owned(),
                path,
            }),
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => found
                .problems
                .push(format!("could not read {}: {e}", path.display())),
        }
    }
    found
}

impl Instructions {
    /// The section to add to the system prompt.
    pub fn prompt(&self) -> Option<String> {
        if self.files.is_empty() {
            return None;
        }
        let mut out = String::from(
            "The project provides the instructions below in AGENTS.md files. Follow them. \
             If they conflict, the later file wins. The user's messages win over all of them.",
        );
        for file in &self.files {
            out += &format!("\n\n# {}\n\n{}", file.path.display(), file.content);
        }
        Some(out)
    }

    /// What to tell the user was loaded, and how big it is.
    pub fn notice(&self) -> Option<String> {
        if self.files.is_empty() {
            return None;
        }
        let labels: Vec<&str> = self.files.iter().map(|f| f.label.as_str()).collect();
        let size = self.files.iter().map(|f| tokens(&f.content)).sum();
        Some(format!(
            "loaded {} (~{} tokens)",
            labels.join(", "),
            format_count(size)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh directory holding `files`; a name ending in `/` is a directory.
    fn tree(test: &str, files: &[(&str, &[u8])]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "agentalo-instructions-{test}-{}-{}",
            std::process::id(),
            rand::random::<u32>()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, content) in files {
            let path = dir.join(name);
            if name.ends_with('/') {
                std::fs::create_dir_all(path).unwrap();
            } else {
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, content).unwrap();
            }
        }
        dir
    }

    fn labels(i: &Instructions) -> Vec<&str> {
        i.files.iter().map(|f| f.label.as_str()).collect()
    }

    #[test]
    fn loads_root_first_then_nested() {
        let dir = tree(
            "nested",
            &[
                (".git/", b""),
                ("AGENTS.md", b"root"),
                ("packages/AGENTS.md", b"packages"),
                ("packages/api/AGENTS.md", b"api"),
            ],
        );
        let i = load(&dir.join("packages/api"));
        assert_eq!(
            labels(&i),
            ["AGENTS.md", "packages/AGENTS.md", "packages/api/AGENTS.md"]
        );
        let contents: Vec<&str> = i.files.iter().map(|f| f.content.as_str()).collect();
        assert_eq!(contents, ["root", "packages", "api"]);
    }

    #[test]
    fn finds_the_root_file_from_a_subdirectory() {
        let dir = tree(
            "subdir",
            &[(".git/", b""), ("AGENTS.md", b"x"), ("src/", b"")],
        );
        assert_eq!(labels(&load(&dir.join("src"))), ["AGENTS.md"]);
    }

    #[test]
    fn accepts_a_git_file() {
        let dir = tree(
            "worktree",
            &[(".git", b"gitdir: x"), ("AGENTS.md", b"x"), ("src/", b"")],
        );
        assert_eq!(labels(&load(&dir.join("src"))), ["AGENTS.md"]);
    }

    #[test]
    fn stops_at_the_repo_root() {
        let dir = tree("above", &[("AGENTS.md", b"x"), ("repo/.git/", b"")]);
        let i = load(&dir.join("repo"));
        assert!(i.files.is_empty());
        assert!(i.problems.is_empty());
    }

    #[test]
    fn without_a_repo_reads_only_the_working_directory() {
        let dir = tree(
            "norepo",
            &[("AGENTS.md", b"outer"), ("a/AGENTS.md", b"inner")],
        );
        let i = load(&dir.join("a"));
        assert_eq!(i.files.len(), 1);
        assert_eq!(i.files[0].path, dir.join("a/AGENTS.md"));
    }

    #[test]
    fn skips_missing_and_blank_files() {
        let dir = tree(
            "blank",
            &[(".git/", b""), ("AGENTS.md", b" \n"), ("src/", b"")],
        );
        let i = load(&dir.join("src"));
        assert!(i.files.is_empty());
        assert!(i.problems.is_empty());
        assert_eq!(i.prompt(), None);
        assert_eq!(i.notice(), None);
    }

    #[test]
    fn reports_unreadable_files_and_loads_the_rest() {
        let dir = tree(
            "unreadable",
            &[
                (".git/", b""),
                ("AGENTS.md/", b""),
                ("a/AGENTS.md", &[0xff, 0xfe]),
                ("a/b/AGENTS.md", b"ok"),
            ],
        );
        let i = load(&dir.join("a/b"));
        assert_eq!(labels(&i), ["a/b/AGENTS.md"]);
        assert_eq!(i.problems.len(), 2);
        for (problem, name) in i.problems.iter().zip(["AGENTS.md", "a/AGENTS.md"]) {
            let path = dir.join(name).display().to_string();
            assert!(problem.contains(&path), "{problem}");
        }
    }

    #[test]
    fn formats_prompt_and_notice() {
        let file = |label: &str, content: &str| File {
            path: Path::new("/r").join(label),
            label: label.into(),
            content: content.into(),
        };
        let i = Instructions {
            files: vec![
                file("AGENTS.md", "use tabs"),
                file("a/AGENTS.md", "use spaces"),
            ],
            problems: vec![],
        };
        assert_eq!(
            i.prompt().unwrap(),
            "The project provides the instructions below in AGENTS.md files. Follow them. \
             If they conflict, the later file wins. The user's messages win over all of them.\
             \n\n# /r/AGENTS.md\n\nuse tabs\n\n# /r/a/AGENTS.md\n\nuse spaces"
        );
        assert_eq!(
            i.notice().unwrap(),
            "loaded AGENTS.md, a/AGENTS.md (~5 tokens)"
        );
    }
}
