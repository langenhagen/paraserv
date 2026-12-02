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
- The qtts voice settings exist twice: `pi_tts.ts` and `ollama_tts.py`.
  Change both.
- State (sockets, lock files, logs) lives in `~/.cache/paraserv/` on macOS and
  in `$XDG_RUNTIME_DIR/paraserv/` on Linux. Look there first when debugging.
- The server keeps running after the last wrapper exits. After editing
  `parakeet_server.py`, run `.venv/bin/python parakeet_client.py --stop-server`;
  otherwise the old code keeps running.
- Test without voice: `printf 'hello' | nc -U ~/.cache/paraserv/inject-<pid>.sock`.

## Commands

- `uv sync` sets up `.venv` (Python 3.14).
- There are no tests. Check with `rf` and `l3` on touched files.

## Maintenance

When a file is added, renamed, or removed, update the file tree in `README.md`.
