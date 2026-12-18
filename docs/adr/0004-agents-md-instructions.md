# 4. Load AGENTS.md from the repo root down to the working directory

- Status: accepted
- Date: 2026-12-18

## Context

`AGENTS.md` is the common place for a project to tell coding agents how to
work in it: plain Markdown, usually at the repo root, with optional nested
files where the closest one wins. agentalo ignored it. The goal is minimal
support for that convention, not a feature set of our own.

## Decision

- Walk up from the working directory to the nearest folder with a `.git`
  (a directory, or a file in a linked worktree). Read every `AGENTS.md` from
  there down. Outside a repo, read only the one in the working directory.
- Append them to the system prompt, root first, each under its path, with a
  note that the later file wins and the user's messages win over all.
- Read them at startup and again on `/clear`.
- Always show which files were loaded and their estimated size.
- Skip blank files. Report an unreadable one and carry on without it.

## Alternatives rejected

- **Only `./AGENTS.md`.** Starting agentalo in a subdirectory would silently
  miss the file at the repo root.
- **Nested files on demand**, when the model reads something in their folder.
  Closest to the convention, but it ties the tools to the prompt, adds
  instructions mid-conversation, and can't tell which folders a `bash`
  command touches.
- **A personal global file, `CLAUDE.md` as a fallback, `@file` imports.**
  These belong to particular tools, not to the convention.

## Consequences

- Nested files below the working directory are not loaded. Start agentalo in
  that folder to use them.
- Files are never cut off, and every request carries them. A long one takes a
  real share of a small local model's window. The size shown at load, the
  status-line gauge and the nearly-full notice make that visible.
- Edits reach the model only after `/clear` or a restart.
- Text from the repository goes into the system prompt. In an untrusted repo
  that is a prompt-injection path: `bash` still needs approval, but
  `read_file` does not.
- Langfuse traces record the full request, so they include the files' text.
