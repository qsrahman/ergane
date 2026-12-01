# Changelog

All notable changes to ergane are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions follow
[Semantic Versioning](https://semver.org/): while the major version is 0, a minor version
may change how ergane is used (a flag, a `config.json` key, what a tool does), and a patch
version only fixes things.

The version is `version` in `pyproject.toml`, and `ergane --version` prints it. To release:
move what is under Unreleased to a new heading with the version and the date, change
`version` in `pyproject.toml`, run `uv lock`, commit, and tag the commit `vX.Y.Z`.

## [Unreleased]

### Fixed

- `edit_file` finds the first line of a file that starts with a byte order mark when
  the text differs in trailing spaces or typographic characters, as it does on the
  other lines, and no longer writes a second mark.

## [0.4.0] - 2026-11-29

### Changed

- "Show full arguments" prints a text of several lines, such as a script in a
  command, as its lines; before, it was one string with `\n` in it.
- `/context` shows the history's reasoning on a line of its own, since a server may not
  count it (Ollama does not count the reasoning of earlier turns).
- An edit or write that cannot be made is no longer asked about: the model is told why.
- "Show the change" prints the whole diff; before, it stopped after 120 lines.
- When the arguments of `write_file` or `edit_file` do not fit the question, it names
  the file and counts the lines added and removed, instead of cutting the texts.
- A call to a tool that does not exist, or with invalid arguments, is followed by a
  line saying that it was not run; before, it looked like a call that ran without
  asking.

### Fixed

- `web_fetch` no longer asks about an address that is not `http://` or `https://`,
  which it was bound to refuse after you allowed it.
- The context total no longer drops too low, even below zero, after a turn with long
  reasoning, which made summarizing start late.
- "Show the change" no longer says "No change" for a write that only changes line
  endings or the final newline.
- A call's line that is too wide cuts the long values first, so the path of the file
  in an edit's question is no longer shortened while its text can be.
- `run_command` runs in the working directory when the model gives an empty `cwd`,
  instead of failing after you allowed the call.
- The note on an unfinished or stopped turn says "1 model call", not "1 model calls".

## [0.3.0] - 2026-11-29

### Added

- The conversation is saved while a turn runs, before each request to the model, so a
  crash or a closed terminal no longer loses the turn; a session resumed after one ends
  with a note that the turn is unfinished.

### Changed

- The todo list no longer changes the instructions while a turn runs, which made the
  server read the whole conversation again after each change: a server with a prompt
  cache reuses much more of each request. OpenAI is also sent a `prompt_cache_key`.
- `/context` says how many tokens of the last request came from the server's cache.
- A reply that reaches the model's output limit while it calls tools no longer ends the
  turn: the calls are not run, and the model is told to make them again, twice in a row
  at most.

## [0.2.1] - 2026-11-28

### Fixed

- A session save that fails is tried again at the next prompt or on exit instead of
  being treated as saved, and `/reset` and `/sessions` leave the conversation as it is
  while it cannot be saved; before, turns could be lost after a disk error.
- Two `ergane`s that save the same session at once no longer write the same temporary
  file, which could leave a mixed session or make one of them fail.

## [0.2.0] - 2026-11-27

### Added

- `/model` lists the models the server offers, and Tab completes their names after it.

### Fixed

- Spaces and line ends around the API key are taken off. Before, a key that ended in one
  was reported as a connection error.
- The message of an error from a compatible server is read from more shapes of response
  (such as `{"error": "..."}` or `detail`), so it is shown, and a refusal for length or
  for pictures is recognized.
- A streamed reply that the server ends with an error that passes (overloaded, a rate
  limit, a server error) before any text is asked for again, twice, after a pause.
- A request refused as too long inside a stream, and more of the ways servers word it,
  are recognized: the request is shortened and sent again.
- Keys typed while the model works no longer answer the next permission question. Before,
  a `y` or an `a` typed ahead, even inside a sentence, allowed the call before it was
  seen. What is typed before a question is now discarded.
- A tool that asks is now denied when input is not a terminal (a pipe or a file). Before,
  the next line of the input answered the question, so a line `y` or `a` allowed the call;
  a script that answered this way no longer can.
- `edit_file` no longer edits a blank line when `old_text` is only whitespace that is not
  in the file.
- `edit_file` reports `old_text` that matches two overlapping places as ambiguous,
  instead of editing the first.
- `edit_file` keeps the blank lines that `new_text` ends with when `old_text` matches only
  after trailing whitespace and typographic characters are ignored.
- A malformed link (such as `http://[`) on a page no longer fails the whole `web_fetch`
  or `web_search`.
- `web_fetch` reads a raw deflate response whose first piece is a single byte.
- Text with a character that cannot be encoded (a lone surrogate, from a web page or a
  server's reply) no longer ends the turn, or leaves a session that cannot be saved or
  read; it is sent and saved as `?`.

## [0.1.0] - 2026-11-25

The first release. ergane began on 2026-10-16 as `muagent`, and was renamed on 2026-11-19.

### Added

**Chat**
- A terminal chat agent on the OpenAI Responses API, for OpenAI and for any compatible
  endpoint (`--base-url`), with streaming (`--no-streaming` to turn it off) and a
  `reasoning_effort` setting.
- A history kept on the client within a token budget (`max_context_tokens`): when it gets
  long the oldest turns are summarized by the model and the newest kept (`auto_compact`,
  `compact_at`, `keep_recent_tokens`), a long tool result is shortened to its start and
  end, and a request that is refused as too long is sent again, shorter.
- A loop guard that tells a model it is repeating itself, and ends a turn that is stuck.
- A stream that breaks before any text is sent again, and a turn stopped with Ctrl-C keeps
  the work it had done.
- Saved conversations: one file for each, in the state directory, the newest 50 kept;
  `--resume [ID]` and `/sessions` continue one.

**Tools**
- Built-in tools: `read_file` (text, and png, jpeg, webp and gif pictures for models that
  take them), `write_file`, `edit_file`,
  `run_command`, `web_fetch` and `web_search` (DuckDuckGo, no key). `builtin_tools`
  (`true` or `false`) and `--no-builtin` offer all of them or none. There is no tool to
  list a directory or to search files: the model uses `run_command` (`ls`, `grep`), which
  asks first.
- A `todo` tool for tasks of three or more steps, shown as a checklist, and `/todo`.
- A tool that changes anything asks first, in a menu with the change shown as a diff;
  "always allow" lasts for the session. Calls that only read run at the same time.
- Tools in `src/ergane/builtin/` are found without being listed; `TOOLS.md` is the guide.

**MCP servers**
- Servers listed under `mcpServers` in `config.json`, run over stdio or reached over
  streamable HTTP, started at the same time and, at a terminal, in the background while
  you type. Per server: `enabled`, `read_only`, `tools`, `instructions`, `images`,
  `startup_timeout`, `call_timeout`, `env`, `headers`, and `${NAME}` placeholders.
- `/servers` and `/reconnect`; a server that stops is started again, up to three times.

**Terminal**
- A prompt with history, Tab completion of commands and their arguments, multi-line input
  and pasted blocks, a toolbar (model, effort, git branch, tools allowed, servers, and a
  context meter that fits the terminal's width), and colours that are the terminal's own
  (`NO_COLOR` turns them off).
- Notices in three levels (plain and dim, yellow, red), wrapped; a reply's `**bold**`,
  `` `code` ``, headings and code fences lightly styled; one-line tool calls.
- Commands: `/help`, `/tools`, `/servers`, `/reconnect`, `/context`, `/compact`,
  `/summary`, `/todo`, `/model`, `/effort`, `/retry`, `/undo`, `/reset`, `/sessions`,
  `/clear`, `/exit`, `/quit`.

**Configuration**
- `$XDG_CONFIG_HOME/ergane/config.json` and a flag for each setting, with `--config`
  naming another file. `OPENAI_API_KEY` is the only variable ergane itself reads for a
  setting (the OpenAI SDK reads others: see Known issues). Every flag and key is in the
  README, with examples.

### Security
- No configuration, server list or saved session is read from the working directory, so a
  project's files cannot start a program.
- File tools are confined to the working directory and the system temp directory, never
  write through a symbolic link.
- `web_fetch` connects only to addresses it has checked, again on every redirect;
  `run_command` does not get `OPENAI_API_KEY`; tool results are treated as untrusted text.

### Known issues
- With no `base_url` set, the OpenAI SDK sends the API key and prompts to
  `OPENAI_BASE_URL` if the environment has it, which a project's `.envrc` can set. The SDK
  also reads `OPENAI_ORG_ID`, `OPENAI_PROJECT_ID` and `OPENAI_CUSTOM_HEADERS`. Set
  `base_url` in `config.json` to pin the destination; the README lists the variables.

### Requirements
- Python 3.14 or later; the `mcp` extra for MCP servers.

[Unreleased]: https://github.com/qsrahman/ergane/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/qsrahman/ergane/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/qsrahman/ergane/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/qsrahman/ergane/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/qsrahman/ergane/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/qsrahman/ergane/releases/tag/v0.1.0
