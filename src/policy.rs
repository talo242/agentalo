//! Decides what happens to a command the model wants to run: run it, ask the
//! user, or refuse it.
//!
//! It judges the text of the command, so it can't see what a script or a build
//! does once it runs. When in doubt it asks. See docs/adr/0005-command-policy.md.

use std::collections::HashSet;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

/// How many dangling symlinks to follow before giving up on a path.
const MAX_LINKS: usize = 40;
/// How long to wait for the user to approve a command, unless configured.
const ASK_TIMEOUT_SECS: u64 = 120;

/// The user's own rules: the leading words of a command, e.g. `cargo test`.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Rules {
    pub allow: Vec<String>,
    pub ask: Vec<String>,
    pub deny: Vec<String>,
    /// Seconds to wait for an answer before telling the model to try something
    /// else. 0 waits forever.
    pub ask_timeout: Option<u64>,
}

impl Rules {
    /// Rejects rules that could never match, or that would match everything.
    pub fn validate(&self) -> Result<()> {
        for rule in self.allow.iter().chain(&self.ask).chain(&self.deny) {
            let script = lex(rule);
            if !script.unclear.is_empty() || script.commands.len() != 1 {
                bail!(
                    "policy rule {rule:?} must be the plain leading words of one command, like \"cargo test\""
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Allow,
    /// The user decides, with the reasons to show them.
    Ask(String),
    /// Refused, with the reason to give the model.
    Deny(String),
}

pub struct Policy {
    /// Where agentalo was started, with symlinks resolved.
    root: PathBuf,
    home: Option<PathBuf>,
    rules: Rules,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Place {
    Inside,
    Outside,
    /// It points outside, but at nothing that exists: perhaps not a path at all.
    OutsideMissing,
}

impl Policy {
    pub fn new(root: &Path, rules: Rules) -> Result<Self> {
        Ok(Self {
            root: root
                .canonicalize()
                .with_context(|| format!("could not resolve {}", root.display()))?,
            home: std::env::var_os("HOME").map(PathBuf::from),
            rules,
        })
    }

    /// How long to wait for the user's answer; `None` waits forever.
    pub fn ask_timeout(&self) -> Option<Duration> {
        let secs = self.rules.ask_timeout.unwrap_or(ASK_TIMEOUT_SECS);
        (secs > 0).then(|| Duration::from_secs(secs))
    }

    /// Whether a shell command may run. The strictest part decides.
    pub fn check(&self, command: &str) -> Decision {
        let script = lex(command);

        for words in &script.commands {
            if let Some(rule) = matching(&self.rules.deny, after_prefixes(words)) {
                return Decision::Deny(format!("the user's policy denies `{rule}`"));
            }
        }

        let changes_dir = script.commands.iter().any(|words| self.changes_dir(words));
        // What the command runs comes first: it matters most to the user.
        let mut reasons: Vec<String> = script
            .commands
            .iter()
            .filter_map(|words| self.why_ask(words))
            .collect();
        if script.commands.is_empty() {
            reasons.push("there is no command to check".into());
        }
        reasons.extend(script.unclear.iter().cloned());
        let args = script.commands.iter().flat_map(|words| {
            // A program given by absolute path, like /usr/bin/env, only asks.
            let skip = usize::from(words[0].text.starts_with('/'));
            &words[skip..]
        });
        for word in args.chain(&script.targets) {
            for path in self.paths_in(word) {
                match self.place(&path) {
                    Place::Inside => {}
                    Place::OutsideMissing => reasons.push(format!(
                        "{} looks like a path outside the working directory",
                        quote(&word.text)
                    )),
                    // Relative to a folder we don't track, so it may be inside.
                    Place::Outside if changes_dir && path.is_relative() => reasons.push(format!(
                        "{} may be outside the working directory after the change of directory",
                        quote(&word.text)
                    )),
                    Place::Outside => return Decision::Deny(self.outside(&word.text)),
                }
            }
        }

        let mut seen = HashSet::new();
        reasons.retain(|reason| seen.insert(reason.clone()));
        if reasons.is_empty() {
            Decision::Allow
        } else {
            Decision::Ask(reasons.join("; "))
        }
    }

    /// Why one simple command can't run by itself; `None` if it can.
    fn why_ask(&self, words: &[Word]) -> Option<String> {
        if self.changes_dir(words) {
            return Some(format!("{} changes the directory", quote(&words[0].text)));
        }
        if let Some(rule) = matching(&self.rules.ask, words) {
            return Some(format!("your policy asks for `{rule}`"));
        }
        // Only a number, but it could still name a file: `cat $?`.
        if words[0].text != "echo" && words.iter().any(|word| word.status) {
            return Some(variable_note("?"));
        }
        if is_cd(words) || matching(&self.rules.allow, words).is_some() {
            return None;
        }
        why_not_read_only(words)
    }

    /// Whether a command may leave the start folder for another one. Models
    /// often begin with a `cd` to where they already are, which is fine.
    fn changes_dir(&self, words: &[Word]) -> bool {
        if !is_cd(words) {
            return false;
        }
        let [cd, target] = words else {
            return true;
        };
        // A bare name could be looked up in $CDPATH. With `..`, the shell and
        // the kernel can disagree about where a path through a symlink leads.
        let path = Path::new(&target.text);
        let plain = (path.is_absolute() || path.starts_with("."))
            && !path.components().any(|part| part == Component::ParentDir);
        !(cd.text == "cd"
            && plain
            && resolve(&self.root, path, &mut 0).as_deref() == Some(self.root.as_path()))
    }

    /// Whether a tool may open `path`. The error is for the model.
    pub fn check_path(&self, path: &str) -> Result<(), String> {
        match self.place(Path::new(path)) {
            Place::Inside => Ok(()),
            Place::Outside | Place::OutsideMissing => Err(self.outside(path)),
        }
    }

    fn outside(&self, path: &str) -> String {
        format!(
            "{path} is outside the working directory ({}), which is off limits",
            self.root.display()
        )
    }

    /// What in a word could be a path: the word, `--flag=path`, `-fpath`.
    fn paths_in(&self, word: &Word) -> Vec<PathBuf> {
        let text = word.text.as_str();
        let mut found = vec![text];
        if let Some((_, value)) = text.split_once('=') {
            found.push(value);
        }
        if text.starts_with('-') && !text.starts_with("--") {
            found.extend(text.char_indices().nth(2).map(|(i, _)| &text[i..]));
        }
        found
            .into_iter()
            .map(|text| {
                let in_home = ["~", "$HOME", "${HOME}"].into_iter().find_map(|home| {
                    let rest = text.strip_prefix(home).filter(|_| word.expands)?;
                    (rest.is_empty() || rest.starts_with('/')).then_some(rest)
                });
                match (in_home, &self.home) {
                    (Some(rest), Some(home)) => home.join(rest.trim_start_matches('/')),
                    _ => PathBuf::from(text),
                }
            })
            .collect()
    }

    fn place(&self, path: &Path) -> Place {
        if path == Path::new("/dev/null") {
            return Place::Inside;
        }
        let Some(real) = resolve(&self.root, path, &mut 0) else {
            return Place::Outside;
        };
        if real.starts_with(&self.root) {
            return Place::Inside;
        }
        let in_real_folder = real
            .parent()
            .is_some_and(|parent| parent != Path::new("/") && parent.exists());
        if real.exists() || in_real_folder {
            Place::Outside
        } else {
            Place::OutsideMissing
        }
    }
}

/// Where `path` really leads from `base`, which must be resolved already.
/// Follows symlinks before applying `..`, as the kernel does, and also the ones
/// whose target doesn't exist yet. `None` if there are too many of those.
fn resolve(base: &Path, path: &Path, links: &mut usize) -> Option<PathBuf> {
    let mut real = base.to_owned();
    for part in path.components() {
        match part {
            Component::Prefix(_) | Component::RootDir => real = PathBuf::from("/"),
            Component::CurDir => {}
            Component::ParentDir => {
                real.pop();
            }
            Component::Normal(name) => {
                let next = real.join(name);
                if let Ok(found) = next.canonicalize() {
                    real = found;
                } else if let Ok(target) = next.read_link() {
                    *links += 1;
                    if *links > MAX_LINKS {
                        return None;
                    }
                    real = resolve(&real, &target, links)?;
                } else {
                    real = next;
                }
            }
        }
    }
    Some(real)
}

// --- Reading shell -------------------------------------------------------

#[derive(Debug, Default, Clone, PartialEq)]
struct Word {
    text: String,
    /// The shell may expand `~` or `$` in it.
    expands: bool,
    /// Part of it is in quotes.
    quoted: bool,
    /// It contains `$?`, the exit code of the last command.
    status: bool,
}

/// A command line split into simple commands, as far as we can tell.
#[derive(Debug, Default)]
struct Script {
    /// Never contains an empty command.
    commands: Vec<Vec<Word>>,
    /// Files named by redirects.
    targets: Vec<Word>,
    /// The syntax we don't analyse. If there is any, it must not run without asking.
    unclear: Vec<String>,
}

#[derive(Default)]
struct Lexer {
    script: Script,
    words: Vec<Word>,
    word: Option<Word>,
    redirect: bool,
}

impl Lexer {
    fn unclear(&mut self, note: impl Into<String>) {
        self.script.unclear.push(note.into());
    }

    fn push(&mut self, c: char) {
        self.word.get_or_insert_default().text.push(c);
    }

    fn push_expanding(&mut self, c: char) {
        self.push(c);
        self.word.get_or_insert_default().expands = true;
    }

    fn push_status(&mut self) {
        self.push('$');
        self.push('?');
        self.word.get_or_insert_default().status = true;
    }

    fn end_word(&mut self) {
        if let Some(word) = self.word.take() {
            if std::mem::take(&mut self.redirect) {
                self.script.targets.push(word);
            } else {
                self.words.push(word);
            }
        }
    }

    fn end_command(&mut self) {
        self.end_word();
        self.redirect = false;
        if !self.words.is_empty() {
            self.script.commands.push(std::mem::take(&mut self.words));
        }
    }
}

/// Splits a command line into words the way `sh` would. Anything beyond plain
/// words, quotes, `| && || ;` and harmless redirects is noted as unclear; what can still be
/// read is kept, so it can be checked against deny rules and the boundary.
fn lex(text: &str) -> Script {
    let mut lx = Lexer::default();
    let mut heredoc = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            ' ' | '\t' => lx.end_word(),
            '\n' => {
                lx.end_command();
                if heredoc {
                    // The rest starts with the heredoc's text, not commands.
                    break;
                }
            }
            ';' => lx.end_command(),
            '|' => {
                lx.end_command();
                chars.next_if_eq(&'|');
            }
            '&' if chars.peek() == Some(&'>') => {}
            '&' => {
                lx.end_command();
                if chars.next_if_eq(&'&').is_none() {
                    lx.unclear("it runs something in the background");
                }
            }
            '<' | '>' => {
                // The 2 in `2>file` is not an argument. Longer numbers may be.
                if lx.word.as_ref().is_some_and(|w| {
                    !w.quoted && w.text.len() == 1 && w.text.as_bytes()[0].is_ascii_digit()
                }) {
                    lx.word = None;
                }
                lx.end_word();
                if c == '>'
                    && let Some(len) = harmless_redirect(&chars.clone().collect::<String>())
                {
                    chars.nth(len - 1);
                    continue;
                }
                lx.unclear(if c == '>' {
                    "it redirects output to a file"
                } else {
                    "it redirects input"
                });
                if c == '<' && chars.peek() == Some(&'<') {
                    heredoc = true;
                }
                while chars
                    .next_if(|c| matches!(c, '<' | '>' | '&' | '|'))
                    .is_some()
                {}
                lx.redirect = true;
            }
            '(' | ')' | '`' => {
                lx.unclear("it runs a command inside another");
                lx.end_command();
            }
            '#' if lx.word.is_none() => {
                lx.unclear("it has a comment");
                while chars.next_if(|c| *c != '\n').is_some() {}
            }
            '\'' => {
                lx.word.get_or_insert_default().quoted = true;
                loop {
                    match chars.next() {
                        Some('\'') => break,
                        Some(c) => lx.push(c),
                        None => {
                            lx.unclear("it has an unclosed quote");
                            break;
                        }
                    }
                }
            }
            '"' => {
                lx.word.get_or_insert_default().quoted = true;
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => {
                            // Before any other character it is an ordinary backslash.
                            if chars.next_if_eq(&'\n').is_none() {
                                match chars.next_if(|c| matches!(c, '$' | '`' | '"' | '\\')) {
                                    Some(c) => lx.push(c),
                                    None => lx.push('\\'),
                                }
                            }
                        }
                        Some('$') if chars.next_if_eq(&'?').is_some() => lx.push_status(),
                        Some(c @ ('$' | '`')) => {
                            if c == '`' || chars.peek() == Some(&'(') {
                                lx.unclear("it runs a command inside another");
                            } else {
                                lx.unclear(variable_note(&chars.clone().collect::<String>()));
                            }
                            lx.push_expanding(c);
                        }
                        Some(c) => lx.push(c),
                        None => {
                            lx.unclear("it has an unclosed quote");
                            break;
                        }
                    }
                }
            }
            '\\' => {
                lx.unclear("it uses a backslash, which changes how the next character is read");
                if let Some(c) = chars.next().filter(|c| *c != '\n') {
                    lx.push(c);
                }
            }
            '$' if chars.next_if_eq(&'?').is_some() => lx.push_status(),
            '$' => {
                if chars.peek() != Some(&'(') {
                    lx.unclear(variable_note(&chars.clone().collect::<String>()));
                }
                lx.push_expanding(c);
            }
            '~' => {
                // `~name` is another user's home folder.
                if lx.word.is_none()
                    && chars
                        .peek()
                        .is_some_and(|c| !matches!(c, '/' | ' ' | '\t' | '\n' | ';' | '|' | '&'))
                {
                    lx.unclear("it names another user's home folder");
                }
                lx.push_expanding(c);
            }
            '*' | '?' | '[' | '{' => {
                lx.unclear("it has an unquoted wildcard or brace, which the shell replaces with names not shown here");
                lx.push(c);
            }
            c if c.is_control() || c.is_whitespace() => {
                lx.unclear("it has an unusual character");
                lx.push(c);
            }
            c => lx.push(c),
        }
    }
    lx.end_command();
    lx.script
}

/// The length of what follows a `>` if it only discards output or sends it to
/// stdout or stderr: `/dev/null`, `&1`, `&2`.
fn harmless_redirect(rest: &str) -> Option<usize> {
    let after = if let Some(after) = ["&1", "&2"].iter().find_map(|fd| rest.strip_prefix(fd)) {
        after
    } else {
        rest.strip_prefix('>')
            .unwrap_or(rest)
            .trim_start_matches([' ', '\t'])
            .strip_prefix("/dev/null")?
    };
    // It has to end there: `>/dev/null/../x` and `>&1x` are other files.
    let ends = after.is_empty() || after.starts_with([' ', '\t', '\n', ';', '|', '&']);
    ends.then_some(rest.len() - after.len())
}

/// `rest` is what follows the `$`.
fn variable_note(rest: &str) -> String {
    let is_name = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let len = match rest.chars().next() {
        Some('{') => rest.find('}').map_or(rest.len(), |end| end + 1),
        Some(c) if is_name(c) => rest.find(|c| !is_name(c)).unwrap_or(rest.len()),
        Some(c) if "?!#@*$-".contains(c) => 1,
        _ => 0,
    };
    format!(
        "it uses {}, whose value is only known when it runs",
        quote(&format!("${}", &rest[..len]))
    )
}

fn is_cd(words: &[Word]) -> bool {
    matches!(words[0].text.as_str(), "cd" | "pushd" | "popd")
}

/// Part of the command, for a reason shown to the user.
fn quote(text: &str) -> String {
    format!("`{}`", one_line(text, 40))
}

/// Text the model wrote, cut to one line of at most `max` characters, so it
/// can't push the rest of a message out of sight or imitate it.
pub fn one_line(text: &str, max: usize) -> String {
    let mut shown: String = text
        .chars()
        .take(max)
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    if text.chars().count() > max {
        shown.push('…');
    }
    shown
}

/// Skips what can stand before a command's name: `if`, `!`, `VAR=value`.
fn after_prefixes(words: &[Word]) -> &[Word] {
    let is_prefix = |word: &Word| {
        matches!(
            word.text.as_str(),
            "!" | "{" | "if" | "then" | "elif" | "else" | "while" | "until" | "do" | "time"
        ) || word.text.split_once('=').is_some_and(|(name, _)| {
            !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        })
    };
    let start = words.iter().position(|word| !is_prefix(word));
    &words[start.unwrap_or(words.len())..]
}

/// The first rule whose words `words` starts with.
fn matching<'a>(rules: &'a [String], words: &[Word]) -> Option<&'a str> {
    rules.iter().map(String::as_str).find(|rule| {
        let script = lex(rule);
        let Some(rule) = script.commands.first() else {
            return false;
        };
        words.len() >= rule.len() && rule.iter().zip(words).all(|(r, w)| r.text == w.text)
    })
}

// --- Built-in list -------------------------------------------------------

/// Flags of a program that can't write, run anything, follow symlinks or wait
/// forever.
struct Flags {
    /// Letters allowed in `-abc`.
    short: &'static str,
    /// Names allowed in `--name` and `--name=value`, separated by spaces.
    long: &'static str,
}

impl Flags {
    /// The first flag that isn't known to be harmless.
    fn unknown<'a>(&self, args: &'a [Word]) -> Option<&'a str> {
        args.iter()
            .map(|word| word.text.as_str())
            .take_while(|arg| *arg != "--")
            .find(|arg| {
                let known = if let Some(long) = arg.strip_prefix("--") {
                    let name = long.split('=').next().unwrap_or(long);
                    self.long.split_whitespace().any(|known| known == name)
                } else if let Some(short) = arg.strip_prefix('-') {
                    short.chars().all(|c| self.short.contains(c))
                } else {
                    true
                };
                !known
            })
    }
}

const FIND: &str = "-name -iname -path -ipath -regex -iregex -type -size -empty -newer -mtime -mmin \
     -maxdepth -mindepth -depth -prune -print -print0 -not -and -or -a -o";

/// Why this isn't a command we know only reads; `None` if it is one.
fn why_not_read_only(words: &[Word]) -> Option<String> {
    let (program, args) = words.split_first()?;
    let name = program.text.as_str();
    let unknown = match name {
        "echo" => None,
        "pwd" => Flags {
            short: "LP",
            long: "",
        }
        .unknown(args),
        "ls" => Flags {
            short: "1AaBCcdFfGghiklmnopqRrSsTtuxe@",
            long: "all almost-all color human-readable recursive reverse",
        }
        .unknown(args),
        "cat" => Flags {
            short: "AbeEnstTuv",
            long: "number",
        }
        .unknown(args),
        "head" | "tail" => Flags {
            short: "0123456789ncqv",
            long: "lines bytes quiet verbose",
        }
        .unknown(args),
        "wc" => Flags {
            short: "clmwL",
            long: "bytes chars lines words max-line-length",
        }
        .unknown(args),
        "grep" => Flags {
            short: "0123456789ABCEFGHLPabcehilmnoqrsvwxyzZ",
            long: "include exclude exclude-dir color colour ignore-case line-number recursive count \
                   files-with-matches files-without-match context after-context before-context \
                   word-regexp line-regexp fixed-strings extended-regexp perl-regexp \
                   only-matching invert-match max-count regexp text no-messages null \
                   with-filename no-filename",
        }
        .unknown(args),
        "rg" => Flags {
            short: "0123456789ABCFHINPSTUVcegilmnopqrstuvwx.",
            long: "after-context before-context context case-sensitive color column count \
                   count-matches files files-with-matches files-without-match fixed-strings glob \
                   heading hidden iglob ignore-case invert-match json line-number max-columns \
                   max-count max-depth multiline multiline-dotall no-config no-filename \
                   no-heading no-ignore no-line-number no-messages null only-matching pcre2 \
                   pretty quiet regexp replace smart-case sort sortr stats trim type type-list \
                   type-not unrestricted vimgrep with-filename word-regexp line-regexp",
        }
        .unknown(args),
        "find" => args
            .iter()
            .map(|word| word.text.as_str())
            .find(|arg| match arg.strip_prefix('-') {
                Some(rest) if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) => false,
                Some(_) => !FIND.split_whitespace().any(|known| known == *arg),
                None => false,
            }),
        "git" => return why_not_read_only_git(args),
        _ => return Some(format!("{} is not a known read-only command", quote(name))),
    };
    unknown.map(|flag| unknown_flag(name, flag))
}

fn unknown_flag(program: &str, flag: &str) -> String {
    format!(
        "{} is not known to be harmless for `{program}`",
        quote(flag)
    )
}

fn why_not_read_only_git(args: &[Word]) -> Option<String> {
    let flags = Flags {
        short: "0123456789BCGMSUabinpqsuwz",
        long: "abbrev-commit after ahead-behind all author before branch branches cached color \
               date decorate diff-filter find-renames first-parent follow format graph grep \
               ignore-all-space ignore-space-change ignored long max-count merge-base merges \
               minimal name-only name-status no-color no-decorate no-ext-diff no-merges no-patch \
               no-renames no-textconv numstat oneline patch porcelain pretty remotes reverse \
               short shortstat show-stash since skip staged stat summary tags unified until \
               untracked-files word-diff",
    };
    let ls_files = Flags {
        short: "cdikmostuvz",
        long: "cached deleted directory error-unmatch exclude-standard full-name ignored killed \
               modified others stage unmerged",
    };
    let subcommand = args.first().map_or("", |word| word.text.as_str());
    let flags = if subcommand == "ls-files" {
        ls_files
    } else {
        flags
    };
    if !matches!(subcommand, "status" | "log" | "diff" | "show" | "ls-files") {
        let name = format!("git {subcommand}");
        return Some(format!(
            "{} is not a known read-only command",
            quote(name.trim_end())
        ));
    }
    if let Some(flag) = flags.unknown(args) {
        return Some(unknown_flag(&format!("git {subcommand}"), flag));
    }
    // `HEAD:../file` reads a file of the repository above the start folder.
    args.iter()
        .find(|word| word.text.contains(':') && word.text.contains(".."))
        .map(|word| {
            format!(
                "{} may name a file outside the working directory",
                quote(&word.text)
            )
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    fn rules(allow: &[&str], ask: &[&str], deny: &[&str]) -> Rules {
        let own = |list: &[&str]| list.iter().map(|s| s.to_string()).collect();
        Rules {
            allow: own(allow),
            ask: own(ask),
            deny: own(deny),
            ask_timeout: None,
        }
    }

    /// `<tmp>/project` with a file, a folder and some symlinks, next to
    /// `<tmp>/outside`, which is also the parent of the pretend home folder.
    fn policy(rules: Rules) -> Policy {
        let tmp = std::env::temp_dir().join(format!(
            "agentalo-policy-{}-{}",
            std::process::id(),
            rand::random::<u64>()
        ));
        let root = tmp.join("project");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(tmp.join("outside/home/.ssh")).unwrap();
        std::fs::create_dir_all(tmp.join("project-2")).unwrap();
        std::fs::write(root.join("a.txt"), "a").unwrap();
        std::fs::write(tmp.join("outside/secret"), "s").unwrap();
        symlink("../outside", root.join("link")).unwrap();
        symlink("../outside/new", root.join("dangling")).unwrap();
        symlink("loop-b", root.join("loop-a")).unwrap();
        symlink("loop-a", root.join("loop-b")).unwrap();
        symlink("src", root.join("inner")).unwrap();
        let mut policy = Policy::new(&root, rules).unwrap();
        policy.home = Some(tmp.join("outside/home"));
        policy
    }

    fn assert_all(policy: &Policy, expected: &str, commands: &[&str]) {
        for command in commands {
            let got = match policy.check(command) {
                Decision::Allow => "allow",
                Decision::Ask(_) => "ask",
                Decision::Deny(_) => "deny",
            };
            assert_eq!(got, expected, "{command:?}");
        }
    }

    #[test]
    fn read_only_commands_run() {
        assert_all(
            &policy(Rules::default()),
            "allow",
            &[
                "ls",
                "ls -la src",
                "cat a.txt | head -n 5",
                "cat 'a.txt' && wc -l \"a.txt\"; pwd",
                "pwd\nls",
                "echo 'rm -rf / > $HOME; `x`'",
                "grep -rn 'fn main' src",
                "grep -A3 x a.txt",
                "rg -n --glob '*.rs' 'a|b' src",
                "find . -name '*.rs' -type f -mtime -1",
                "git status --short",
                "git log --oneline -10",
                "git diff HEAD~1 -- src",
                "git diff main..feature",
                "git show HEAD:src/main.rs",
                "git ls-files --error-unmatch a.txt 2>&1",
                "git status --short && git ls-files -o --exclude-standard",
                "ls inner/..",
                "cat /dev/null",
            ],
        );
    }

    #[test]
    fn root_itself_may_be_named_absolutely() {
        let p = policy(Rules::default());
        let root = p.root.display().to_string();
        assert_all(&p, "allow", &[&format!("ls {root}/src")]);
        assert_all(&p, "deny", &[&format!("ls {root}-2")]);
    }

    #[test]
    fn other_commands_ask() {
        assert_all(
            &policy(Rules::default()),
            "ask",
            &[
                "",
                "   ",
                "rm a.txt",
                "ls; rm a.txt",
                "ls && rm a.txt",
                "ls || rm a.txt",
                "ls | xargs rm",
                "ls\nrm a.txt",
                "ls & rm a.txt",
                "/bin/ls",
                "./ls",
                "sudo ls",
                "LD_PRELOAD=x ls",
                "cargo test",
                "cd src && ls",
                "cd",
                "cd ..; ls",
                "unknown",
            ],
        );
    }

    #[test]
    fn syntax_we_do_not_analyse_asks() {
        assert_all(
            &policy(Rules::default()),
            "ask",
            &[
                "ls $(rm a.txt)",
                "ls `rm a.txt`",
                "echo \"$(rm a.txt)\"",
                "echo \"`rm a.txt`\"",
                "echo $X",
                "echo x > a.txt",
                "echo x >> a.txt",
                "ls &> a.txt",
                "ls >& a.txt",
                "ls 2>&1x",
                "ls 2>&-",
                "ls >>a.txt 2>/dev/null",
                "ls 2>/dev/null >a.txt",
                "ls 2>/dev/null; rm a.txt",
                "ls 2>&1 & rm a.txt",
                "rm a.txt 2>/dev/null",
                "cat < a.txt",
                "(ls)",
                "{ ls; }",
                "ls *.rs",
                "ls a.{txt,rs}",
                "l\\s",
                "ls \u{a0}",
                "ls\r",
                "echo 'open",
                "echo \"open",
                "ls # note",
                "ls ~root",
            ],
        );
    }

    #[test]
    fn harmless_redirects_run() {
        let p = policy(Rules::default());
        assert_all(
            &p,
            "allow",
            &[
                "ls 2>/dev/null",
                "ls 2> /dev/null",
                "ls >>/dev/null",
                "ls src >/dev/null 2>&1",
                "ls 2>&1 | head",
                "ls 2>&1|head",
                "echo x >&2",
                "cat a.txt 2>/dev/null || echo no",
            ],
        );
        // Only an unquoted single digit is a file descriptor, not an argument.
        symlink("../outside/secret", p.root.join("2")).unwrap();
        symlink("../outside/secret", p.root.join("99")).unwrap();
        assert_all(
            &p,
            "deny",
            &[
                "cat 2 >/dev/null",
                "cat '2'>/dev/null",
                "cat 99>/dev/null",
                "cat ../outside/secret 2>/dev/null",
                "ls >/dev/nullx",
                "ls >/dev/null$X",
                "ls >/dev/null/../../etc/hosts",
            ],
        );
    }

    #[test]
    fn exit_codes_and_quoted_backslashes_run() {
        let p = policy(rules(&["cargo test"], &[], &[]));
        assert_all(
            &p,
            "allow",
            &[
                "ls; echo $?",
                r#"grep -rniE "test|describe\(|it\(|assert" src/ | head -20; echo "---exit: $?""#,
                r#"grep "a\"b\\c\$d\`e" a.txt"#,
                // The escaped quote doesn't end the string: this prints `rm`.
                r#"echo "\"; rm a.txt""#,
            ],
        );
        assert_all(
            &p,
            "ask",
            &[
                "cat $?",
                "cat \"$?\"",
                "head -$? a.txt",
                "cargo test $?",
                "$?",
                "echo $? > a.txt",
                "echo $$",
                "echo \"$?$X\"",
                "echo ${?}",
                // An escaped backslash doesn't escape the quote after it.
                r#"echo "\\"; rm a.txt"#,
                r#"echo "\\$(rm a.txt)""#,
                r#"echo "a\"#,
                r"cat \a.txt",
            ],
        );
        // Escaped, so it isn't the home folder but a name in this one.
        assert_all(&p, "allow", &[r#"cat "\$HOME/x""#]);
        assert_all(&p, "deny", &[r#"cat "../outside/\(x""#]);
    }

    #[test]
    fn cd_to_the_start_folder_runs() {
        let p = policy(rules(&[], &[], &[]));
        let root = p.root.display().to_string();
        assert_all(
            &p,
            "allow",
            &[
                &format!("cd {root} && ls"),
                &format!("cd '{root}/'; cat a.txt"),
                "cd . && ls",
                &format!(
                    "cd {root} && grep -rniE 'test|spec' . 2>/dev/null | head -40; echo \"exit=$?\""
                ),
            ],
        );
        // Physically the start folder, but the shell ends up above it.
        std::fs::create_dir_all(p.root.join("src/deep")).unwrap();
        symlink("src/deep", p.root.join("deep")).unwrap();
        assert_all(
            &p,
            "ask",
            &[
                "cd ./deep/../.. && cat outside/secret",
                "cd src && ls",
                "cd ./src && ls",
                "cd",
                "cd -",
                "cd -P .",
                "pushd .",
                "cd $X && ls",
                &format!("cd {root} && rm a.txt"),
                &format!("cd {root}/src && ls"),
            ],
        );
        assert_all(
            &p,
            "deny",
            &[
                &format!("cd {root} && cat ../outside/secret"),
                &format!("cd {root}-2 && ls"),
                &format!("cd {root}/link && ls"),
            ],
        );
    }

    #[test]
    fn harmful_flags_ask() {
        assert_all(
            &policy(Rules::default()),
            "ask",
            &[
                "find . -delete",
                "find . -exec rm a.txt ';'",
                "find . -fprint a.txt",
                "find -L .",
                "rg --pre ./x foo",
                "rg --pre=./x foo",
                "rg -L foo",
                "rg -z foo",
                "grep -R x .",
                "grep -f a.txt src",
                "tail -f a.txt",
                "tail -5f a.txt",
                "ls -L",
                "git",
                "git push",
                "git -c core.pager=x log",
                "git diff --output=a.txt",
                "git diff --outpu=a.txt",
                "git diff --ext-diff",
                "git diff --no-index a.txt src",
                "git show HEAD:../secret",
                "git branch new",
                "git ls-files -X a.txt",
                "git ls-files --exclude-from=a.txt",
                // Fine for ls-files only.
                "git diff -o a.txt",
            ],
        );
    }

    #[test]
    fn paths_outside_are_denied() {
        assert_all(
            &policy(Rules::default()),
            "deny",
            &[
                "ls ..",
                "ls /",
                "cat ../outside/secret",
                "cat '../outside/secret'",
                "cat src/../../outside/secret",
                "cat link/secret",
                "git ls-files ../outside",
                "ls link",
                "ls link/..",
                "touch dangling",
                "cat loop-a",
                "ls ~",
                "cat ~/.ssh/id_rsa",
                "cat $HOME/.ssh/id_rsa",
                "cat \"${HOME}/.ssh/id_rsa\"",
                "cat /etc/passwd",
                "rm ../outside/secret",
                "touch ../new",
                "ls && cat ../outside/secret",
                "echo $(cat ../outside/secret)",
                "echo x > ../outside/new",
                "echo x 2>../outside/new",
                "cat < ../outside/secret",
                "grep --file=../outside/secret x",
                "grep -f../outside/secret x",
                "dd if=../outside/secret",
                "../outside/run",
                "cat ~/.ssh/id_rsa; cd src",
            ],
        );
    }

    #[test]
    fn things_that_only_look_like_outside_paths_are_not_denied() {
        let p = policy(Rules::default());
        assert_all(
            &p,
            "ask",
            &[
                "rg /agentalo-no-such/users",
                "/usr/bin/env ls",
                "cd src && cat ../a.txt",
                "cat > a.txt <<EOF\nsee ../outside/secret\nrm -rf x\nEOF",
                "ls # see ../outside/secret",
            ],
        );
        assert_all(&p, "allow", &["rg '~/x' src", "echo 'see ../x'"]);
    }

    #[test]
    fn user_rules_apply() {
        let p = policy(rules(
            &["cargo test", "git push", "rm"],
            &["git show"],
            &["rm -rf", "git push --force"],
        ));
        assert_all(&p, "allow", &["cargo test --all", "git push", "rm a.txt"]);
        assert_all(
            &p,
            "ask",
            &[
                "cargo testing",
                "cargo",
                "cargo test; make",
                "cargo test > a.txt",
                "git show HEAD",
            ],
        );
        assert_all(
            &p,
            "deny",
            &[
                "rm -rf src",
                "ls; rm -rf src",
                "ls $(rm -rf src)",
                "r\\m -rf src",
                "'rm' \"-rf\" src",
                "X=1 rm -rf src",
                "if ls; then rm -rf src; fi",
                "git push --force",
                // Allowed programs still have to stay inside.
                "cargo test ../outside",
            ],
        );
    }

    #[test]
    fn asking_says_why() {
        let p = policy(rules(&["cargo test"], &["git show"], &[]));
        for (command, reason) in [
            ("", "there is no command to check"),
            ("rm a.txt", "`rm` is not a known read-only command"),
            ("git push", "`git push` is not a known read-only command"),
            ("git", "`git` is not a known read-only command"),
            (
                "find . -delete",
                "`-delete` is not known to be harmless for `find`",
            ),
            (
                "git diff --output=x",
                "`--output=x` is not known to be harmless for `git diff`",
            ),
            ("git show HEAD", "your policy asks for `git show`"),
            ("cd src", "`cd` changes the directory"),
            ("cargo test > a.txt", "it redirects output to a file"),
            ("ls &> a.txt", "it redirects output to a file"),
            (
                "ls *.rs *.txt",
                "it has an unquoted wildcard or brace, which the shell replaces with names not shown here",
            ),
            (
                "echo $X/a",
                "it uses `$X`, whose value is only known when it runs",
            ),
            (
                "echo \"${X}\"",
                "it uses `${X}`, whose value is only known when it runs",
            ),
            (
                "cat $?",
                "it uses `$?`, whose value is only known when it runs",
            ),
            ("echo \"$(pwd)\"", "it runs a command inside another"),
            (
                "rg /agentalo-no-such/users",
                "`/agentalo-no-such/users` looks like a path outside the working directory",
            ),
            // Every reason is given, what it runs first, and each only once.
            (
                "ls $(rm a.txt; rm b) > c",
                "`rm` is not a known read-only command; it runs a command inside another; \
                 it redirects output to a file",
            ),
        ] {
            assert_eq!(
                p.check(command),
                Decision::Ask(reason.into()),
                "{command:?}"
            );
        }
    }

    #[test]
    fn reasons_quote_the_command_on_one_short_line() {
        assert_eq!(quote("a\nb"), "`a b`");
        assert_eq!(quote(&"x".repeat(50)), format!("`{}…`", "x".repeat(40)));
    }

    #[test]
    fn denial_says_why() {
        let p = policy(rules(&[], &[], &["rm -rf"]));
        assert_eq!(
            p.check("rm -rf src"),
            Decision::Deny("the user's policy denies `rm -rf`".into())
        );
        let Decision::Deny(reason) = p.check("cat ../outside/secret") else {
            panic!("expected a denial");
        };
        assert!(reason.starts_with("../outside/secret is outside the working directory"));
    }

    #[test]
    fn tool_paths_stay_inside() {
        let p = policy(Rules::default());
        for path in ["a.txt", "src/new.rs", "inner/../a.txt", "./a.txt"] {
            assert!(p.check_path(path).is_ok(), "{path}");
        }
        for path in [
            "..",
            "link/secret",
            "dangling",
            "/etc/passwd",
            "/agentalo-no-such/x",
        ] {
            assert!(p.check_path(path).is_err(), "{path}");
        }
    }

    #[test]
    fn ask_timeout_has_a_default_and_can_be_turned_off() {
        let timeout = |ask_timeout| {
            policy(Rules {
                ask_timeout,
                ..Rules::default()
            })
            .ask_timeout()
        };
        assert_eq!(timeout(None), Some(Duration::from_secs(120)));
        assert_eq!(timeout(Some(30)), Some(Duration::from_secs(30)));
        assert_eq!(timeout(Some(0)), None);
    }

    #[test]
    fn rules_must_be_plain_words() {
        assert!(rules(&["cargo test"], &[], &["rm -rf"]).validate().is_ok());
        for bad in ["", " ", "rm *", "ls | head", "ls; rm", "$X"] {
            assert!(rules(&[], &[], &[bad]).validate().is_err(), "{bad:?}");
        }
    }
}
