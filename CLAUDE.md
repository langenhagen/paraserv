# Paraserv

Speech input for CLI agents. File tree, usage, and spoken commands: `README.md`.
Module docstrings are accurate; read them before the code.

## Data Flow

Microphone -> `listener.py` (Silero VAD in `vad.py`) -> `parakeet_server.py`
(transcription) -> inject socket of the newest wrapper -> `pty_agent.py` types
the text into the CLI's prompt field. `pclaude`, `popencode`, `ppi`, and
`pollama` are thin entry points that call `pty_agent.run()`.

## Gotchas

- `config.py` is gitignored; the listener reloads it on save. A new setting
  goes into `config.sample.py` and into the declarations in `settings.py`.
- Changing the value of an existing setting: edit only `config.py`.
  `config.sample.py` keeps the committed default, unless the user says otherwise.
- The qtts voice settings exist twice: `pi_tts.ts` and `ollama_tts.py`.
  Change both.
- State (sockets, lock files, logs) lives in `~/.cache/paraserv/` on macOS and
  in `$XDG_RUNTIME_DIR/paraserv/` on Linux. Look there first when debugging.
- The server keeps running after the last wrapper exits. After editing
  `parakeet_server.py`, run `.venv/bin/python parakeet_client.py --stop-server`;
  otherwise the old code keeps running.
- Test without voice: `printf 'hello' | nc -U ~/.cache/paraserv/inject-<pid>.sock`.

## Workflow: Adopting Replacement Words

When the user says to adopt words or phrases (speech-to-text fixes), add
each entry to `REPLACEMENTS` in both `config.sample.py` and `config.py`.
When the user names a misheard word and says to add or update it, insert
it directly into the fitting section. Use the "Suggested by AI agents"
block only for entries you notice yourself.
Entries are new or already in the "Suggested by AI agents" block:

- Put each entry into the section whose comment fits (fillers, words,
  command-phrase fixes, slash-command phrases, version numbers). If none
  fits, ask.
- Insert it at its sorted position by key, ignoring case, within that
  section. Do not re-sort other entries.
- Only for phrases that become slash commands (the "Spoken phrases that become
  slash commands" section, which also holds the Escape phrases such as "please
  stop request"): Parakeet sometimes ends the turn with a period. Add the
  key with and without the trailing period, each as its own entry, with the
  same value. Do not do this for words, fillers, or version numbers; there
  the period is irrelevant.
- Remove an entry from the "Suggested by AI agents" block when it moves.
- Touch only the entries the user names or dictates. Copy each verbatim,
  including escape sequences and the trailing comment. Leave all other
  entries and suggestions as they are.
- Never commit the "Suggested by AI agents" block. When committing
  `config.sample.py`, stage only the hunks outside that block; removals
  from the block stay unstaged.
- Never stage `config.py` (gitignored).

## Commands

- `uv sync` sets up `.venv` (Python 3.14).
- `uv sync` also installs pytest. Run `uv run pytest`; the tests
  need no microphone, model, or `config.py` (`tests/conftest.py` stubs
  `settings` from `config.sample.py` and redirects the state directory).

## Maintenance

When a file is added, renamed, or removed, update the file tree in `README.md`.
