# 5. Decide per command whether to run, ask or refuse

- Status: accepted
- Date: 2026-12-18

## Context

Every `bash` command needed approval, even `ls`, which trains you to press `y`
without reading. `read_file` could open any path without asking. The goal is to
run harmless commands right away, keep asking for the rest, and keep the agent
inside the directory it was started in.

## Decision

- Check each command before the approval step. It runs, asks or is refused, and
  the strictest part of a compound command decides.
- Commands run as `sh -c`, so matching on how one starts is not enough
  (`ls; rm x`). Split it with a small lexer that knows words, quotes and
  `| && || ;`, plus redirects to `/dev/null`, stdout and stderr. Everything
  else, such as other redirects, `$`, globs and escapes, asks.
- Allow three things models write all the time: `cd` to the start directory,
  `$?` in an `echo`, and backslashes in double quotes. A `cd` with `..` still
  asks, because through a symlink the shell may not end up where it seems to.
- Run only programs known to read, with flags known to be harmless. Unknown
  flags ask.
- Refuse paths outside the start directory, following symlinks, in `bash` and
  in `read_file`. Approval can't override this. An outside path that doesn't
  exist asks instead, since it may be a search pattern (`rg /api/users`).
- Users add `allow`, `ask` and `deny` rules under `[policy]`, matched on leading
  words. `./agentalo.toml` can't set them, because it may come with a cloned
  repository.
- Give the model the reason for a refusal, so it can try something else. Show
  the user every reason for asking, starting with what the command runs.
- When asking, also show what the model says the command does (`description` in
  the `bash` tool). It is labelled as the model's words and never affects the
  decision, because a model can be wrong or misled.
- Stop waiting for an answer after 2 minutes (`ask_timeout`, 0 to wait forever).
  The command is not run. The model is told not to ask again, also not with a
  variation, unless the task depends on it, and otherwise to stop and say what
  it needs.
  For a second after that, the next prompt ignores `y`, which may have been
  meant for the old one.

## Alternatives rejected

- **External hook scripts.** Flexible, but each one would have to parse shell
  itself. Rules cover "ask" and "never".
- **`sandbox-exec`.** The only option that really enforces the boundary, and it
  worked in a quick test. But it is macOS-only and deprecated, and builds need
  exceptions such as `~/.cargo`. It can be added under this policy later.
- **A list of dangerous commands.** It would miss whatever it doesn't name.

## Consequences

- The boundary covers what the command text shows. A script, `make` or
  `cargo test` can still reach outside once approved or allowed.
- Some harmless commands still ask, for example `ls *.rs`.
- Files inside the directory, such as `.env`, can be read without asking.
- `git log`, `git diff` and `git show` can show files from the whole repository,
  also when agentalo was started in a subfolder. They also follow the
  repository's git config, which can name programs to run.
- A broad `allow` rule is trusted: `git` would also allow `git -C . push`, which
  a `deny` rule for `git push` doesn't match.
