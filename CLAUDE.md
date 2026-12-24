# Paraserv

Speech input for CLI agents. Features, usage and spoken commands: `README.md`.
Module docstrings are accurate; read them before the code.

## Data Flow

Microphone -> `listener.py` (VAD in `vad.py`) -> `parakeet_server.py`
(transcription) -> inject socket of the newest wrapper -> `pty_agent.py` types
the text into the CLI prompt. `pclaude`, `popencode`, `ppi`, and `pollama` call
`pty_agent.run()`.

## Gotchas

- `config.py` is gitignored and reloaded on save. A new setting goes into
  `config.sample.py` and into the declarations in `settings.py`.
- To change an existing setting's value, edit only `config.py`. Leave
  `config.sample.py` alone unless the user asks.
- The qtts voice settings exist in `pi_tts.ts` and `ollama_tts.py`. Change both.
- State (sockets, lock files, logs) lives in `~/.cache/paraserv/` on macOS and
  `$XDG_RUNTIME_DIR/paraserv/` on Linux. Check there first when debugging.
- The server outlives the last wrapper. After editing `parakeet_server.py`, run
  `.venv/bin/python parakeet_client.py --stop-server`.
- Test without voice: `printf 'hello' | nc -U ~/.cache/paraserv/inject-<pid>.sock`.

## Config Locations

- Speech input (all four): `config.py`; template `config.sample.py`, keys in
  `settings.py`.
- `pclaude` voice: `~/.claude/settings.json` (plugin) ->
  `~/Dev/barn-claude-jarvis/config.sh` (`voice_name`), samples in
  `~/Dev/barn-claude-jarvis/voices/`.
- `popencode` voice: `~/.config/opencode/opencode.json` (plugin) ->
  `~/Dev/barn-opencode-jarvis/config.sh` (`voice_name`), samples in
  `~/Dev/barn-claude-jarvis/voices/`.
- `ppi` voice: `pi_tts.ts` (pi extension loaded via `pi -e`, not a config file).
- `pollama` voice: `ollama_tts.py` (`QTTS_COMMAND`).

## Replacement Words

`REPLACEMENTS` lives in `config.sample.py` (committed defaults) and `config.py`
(gitignored).

### Agent Suggestions on Misheard Words

- When you notice a misheard word with high confidence, append
  `"heard": "replacement",` (lowercase key) at the end of the "Suggested by AI
  agents" block in `config.sample.py`. Skip it if the key already exists in
  either file. This rule covers only suggestions; touch nothing else.
- Only suggest misheard words you have actually seen in the text. Never guess
  or invent one.
- Never commit that block. Stage `config.sample.py` for a commit only when the
  user asks for one, and leave the block's hunks unstaged.

### Adopting Marked Suggestions

The user adds a trailing ` # <comment>` to each block line to adopt it. The
comment is an instruction for you; do not copy it.

- Read the comment for its meaning, not its wording. Usually "my config" or
  "meine config" means `config.py` only, "sample" means `config.sample.py` only,
  and "both" or "in beide" means both files. Ask if unclear.
- Only marked lines move. For each one:
  1. Copy the key and value verbatim, including escape sequences. Drop the
     comment.
  2. Check the target file(s) for the key first. If it exists, replace its
     value and report it.
  3. Insert it into the section whose heading comment fits (fillers, words,
     command phrases, slash-command phrases, version numbers). Ask if none fits.
  4. Insert it at its sorted position by key, ignoring case. Do not re-sort
     other entries.
  5. Remove the line from the block in `config.sample.py`, whatever the target.
- Slash-command phrases only (entries under the slash-command heading): add the
  key with and without the trailing period, each with the same value, unless the
  key already ends with a period. Parakeet sometimes ends the turn with a period.
- Never stage `config.py`.
- Dictated entries (the user names a misheard word, with no block line): apply
  steps 2-4 and insert into both files unless told otherwise.
- When done, report back to the user all specific touched suggestions and into
  which file(s) they went.

## Commands

- `uv sync` sets up `.venv` (Python 3.14) and installs pytest. Run
  `uv run pytest` after editing `REPLACEMENTS`; the tests need no microphone,
  model, or `config.py` (`tests/conftest.py` stubs `settings` from
  `config.sample.py`).

## Maintenance

When a file is added, renamed, or removed, update the file tree in `README.md`.
