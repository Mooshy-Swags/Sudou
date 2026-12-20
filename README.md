# Sudou

**“Siri, but good” — a voice-first, bilingual AI assistant daemon for Linux, powered by Ollama and able to run real commands (including Claude Code) on your computer.**

Sudou listens continuously for the wake word **“Sudou”** (English or Japanese), transcribes what you say locally with Whisper, thinks with any local, cloud, or self-hosted Ollama model (DeepSeek by default), speaks replies aloud with local Kokoro TTS, compresses long conversations automatically, and can open apps, run shell commands, and delegate coding tasks to Claude Code — always under an approval policy you control. A PySide6 desktop app appears when needed and can live in the system tray.

![Sudou desktop app](docs/screenshot-main.png)

```
 microphone ──► Silero VAD ──► Whisper (auto EN/JA) ──► wake-word matcher
                                                              │
                        ┌─────────────────────────────────────┘
                        ▼
   desktop app / tray ◄──► Unix-socket daemon ◄──► agent loop ──► Ollama (local/cloud/remote)
   (PySide6, approvals)          │                    │
                                 │                    ├──► rolling-summary token compression
                                 ▼                    └──► tools: run_command, claude_code, open_app,
                            Kokoro TTS (EN/JA)               open_url, get_time (approval-gated)
```

---

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Talking to Sudou](#talking-to-sudou)
- [Desktop app and system tray](#desktop-app-and-system-tray)
- [Ollama: local, cloud, and remote servers](#ollama-local-cloud-and-remote-servers)
- [Customising Sudou](#customising-sudou) · [Voices: where they come from](#voices-where-they-come-from) · [Listening diagnostics](#listening-diagnostics)
- [Automatic token compression](#automatic-token-compression)
- [Tools, commands, Claude Code, and safety](#tools-commands-claude-code-and-safety)
- [Voice pipeline details](#voice-pipeline-details)
- [CLI reference](#cli-reference)
- [Run as a service](#run-as-a-service)
- [Configuration reference](#configuration-reference)
- [Files, data, and privacy](#files-data-and-privacy)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)

---

## Features

- **Always-listening wake-word daemon** — activation phrase “Sudou” with generous tolerance for how Whisper spells it (explicit English/Japanese variants **plus phonetic fuzzy matching** for “sue toe”, “sew do”, “pseudo”, すどい, すどうい, …), while real `sudo …` commands never trigger it. `sudou mic-test` and “Show what Sudou hears” let you see exactly what Whisper picks up from your voice.
- **English + Japanese with automatic switching** — Whisper detects the language of every utterance independently (English wake word followed by a Japanese question works), and the reply is spoken in the matching Kokoro voice.
- **53 chooseable local voices, male and female** — 28 English voices (15 female / 13 male: US + UK) and 25 Japanese voices (16 female / 9 male: 5 Kokoro-82M v1.0 + 20 VOICEVOX characters/styles), listed with descriptions in Settings → Voice with one-click **Preview**. Japanese phonemisation uses Kokoro's official misaki + Cutlet path so speech is natural, and embedded English words (Firefox, GitHub, …) are pronounced instead of dropped.
- **Local speech, end to end** — Silero VAD and Whisper (multilingual `small` for wake/English + Japanese-specialised **kotoba-whisper v2.0** for Japanese commands, accelerated on an NVIDIA GPU when available) for recognition, Kokoro/VOICEVOX for text-to-speech. Wake-word checks never leave the machine; audio is discarded unless the wake word matched.
- **Any Ollama endpoint** — local daemon, Ollama Cloud, or a self-hosted server on another machine over LAN or HTTPS, with per-profile API keys, bearer tokens, custom paths, TLS verification control, and live profile switching.
- **Ollama-native customisation** — pick any model (including ones built with `ollama create ... -f Modelfile`), edit the persona/system prompt, temperature, token limits, and sampling options from the app or `config.toml`.
- **Automatic token compression** — layered context management: prune stale tool output, merge old turns into a rolling LLM-written summary, and trim only as a last resort. The full chat stays visible in the app.
- **Real computer actions** — `run_command` (bash), `claude_code` (runs `claude -p` headlessly in your workspace), `open_app`, `open_url`, `get_time`. Approve with a click or by voice (“yes” / “はい”).
- **Safety policy** — `ask` / `auto` / `trusted` modes, destructive-command denials that no mode can bypass, and mandatory confirmation for shutdown/reboot.
- **Desktop app that stays out of the way** — animated voice orb, bilingual chat, tool-call cards, live token meter, approval dialog, settings tabs, and a system-tray mode with notifications.
- **Interrupt speech mid-sentence** — while Sudou is speaking, press **Ctrl+C** (or click **Stop speaking**, click the status orb, or use the tray menu) to cut the audio off immediately. The reply stays in the chat and model context, and listening resumes as usual. Works in regular and particle mode, and during voice previews.
- **Click the blue orb to listen** — the status orb in the voice card is a button: click it while waiting for the wake word to enter **Listening…** mode without saying “Sudou”, click it again to return to wake-word mode, or click it while Sudou is speaking to stop the speech.
- **Remote control from the terminal** — `sudou ask`, `sudou status`, `sudou models`, `sudou doctor`, `sudou install-service`.

---

## Quick start

Requirements: Linux with PipeWire or PulseAudio (`paplay`), a microphone, Python 3.11/3.12, and a reachable Ollama server (local or remote). The project was built and tested on Arch Linux with Python 3.12, Ollama 0.40, PipeWire, and an NVIDIA/CPU mix.

```bash
cd ~/Documents/sudou

# 1. Install into a Python 3.12 virtualenv (kokoro-onnx currently requires < 3.14)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e .

# 2. Create your config (the default profile uses local Ollama + DeepSeek)
.venv/bin/sudou init

# 3. Check everything: Ollama, model, microphone, audio player, TTS, Claude Code
.venv/bin/sudou doctor

# 4. Try it. Either run the daemon in the foreground…
.venv/bin/sudou daemon

# …and in another terminal open the app or send a message:
.venv/bin/sudou app
.venv/bin/sudou ask "What time is it? Use the get_time tool."
```

To make the daemon always available (recommended):

```bash
.venv/bin/sudou install-service --enable   # systemd --user unit + desktop launcher, starts now and at login
.venv/bin/sudou status
```

First start downloads models once: Whisper `small` (~460 MB, cached in `~/.local/share/sudou/models/whisper`) and Kokoro v1.0 (~340 MB, `~/.local/share/sudou/models/kokoro`). Until they arrive the daemon is usable via text chat and the app shows “Starting voice…”.

> If your shell isn't inside the project, use the full path `.venv/bin/sudou` or activate the venv (`source .venv/bin/activate`).

---

## Talking to Sudou

Say **“Sudou”** followed by your request in one breath, or say just **“Sudou”**, wait for the chime/awake indicator, then speak.

| You say | What happens |
| --- | --- |
| “Sudou.” … “What time is it?” | **Default two-step flow:** the wake word immediately plays the chime and enters Listening mode; the next utterance is your command, answered aloud. |
| 「スドウ。」…「今何時ですか？」 | Japanese two-step flow; replied to in Japanese. |
| “Sudou, what time is it?” | With two-step wake on (default), “Sudou” activates green Listening mode first, then the extra words in the same breath are handled as the command — nothing is dropped. With `audio.two_step_wake = false`, it is answered in one breath (no separate confirmation moment). |
| 「スドウ、今何時ですか？」 | Same rule in Japanese: enter Listening mode immediately, then handle the rest of the sentence as the command. |
| “Sudou, run git status and summarise the changes.” | Shell tool with approval prompt (click **Approve** or say “yes” / “はい”). |
| “Sudou, ask Claude Code to add tests to the sudou repo.” | Runs `claude -p …` in your workspace, then Sudou reads the result back. |
| “Sudou, never mind.” / 「スドウ、キャンセル」 | Cancels while awake and returns to wake-word listening. |

**Follow-up window.** After Sudou replies, the microphone stays muted for a short **buffer after reply** (1.0 s by default) while the audio tail and room echo drain, then reopens for follow-ups (25 s by default) without repeating the wake word. When the window expires, the status returns to “Listening for ‘Sudou’”.

**Two-step wake (default).** Say **“Sudou”** and Sudou immediately plays the wake chime, switches the orb/status to green **“Listening…”** mode, and waits for your command. The **“Wait after ‘Sudou’”** window (`audio.wake_ack_seconds`) counts *silence*: the moment you start speaking, Listening mode stays green until you finish your sentence (up to the 25 s `max_utterance_seconds` cap) and never drops back to wake-word mode mid-sentence; it only returns to blue wake-word listening after a full quiet period. Words spoken in the same breath after “Sudou” are not thrown away either: if Whisper hears “Sudou, what time is it?” as one utterance, Sudou first switches into Listening mode and then handles the remaining words as the command. If you prefer one-breath mode with no separate Listening transition, uncheck **Settings → Voice → Two-step wake** or set `audio.two_step_wake = false`.

**Pause before reply (for slower speech).** Sudou waits **1.2 s of silence** by default after you stop talking before it decides you are finished and answers. You can change this in **Settings → Voice → Pause before reply** (0.4–6.0 s, in 0.1 s steps) — try **2.0–3.0 s** if you speak slowly or pause mid-sentence. Changing it briefly restarts the listening pipeline. Related timings in the same tab: **Wait after “Sudou”** (how long to wait in *silence* for you to start speaking after saying only the wake word; default 10 s — the timer pauses while you are speaking), **Follow-up window** (default 25 s; similarly paused while speech is in progress) and **Buffer after reply** (default 1.0 s; keeps the mic muted/draining after Sudou speaks so it never hears its own last words as the next command). The hard cap on a single utterance is 25 s (`audio.max_utterance_seconds`).

**Confirmation by voice or click.** For actions that need approval, the desktop app opens an approval card, Sudou reads a short prompt, and you can approve/deny by clicking or by saying “yes” / “go ahead” / “はい” / “お願いします” or “no” / “cancel” / “いいえ” / “やめてください”. Requests time out after 120 s and are denied.

**Pause.** Use the app's Pause button or `{"type":"control","action":"pause"}`; while paused the microphone is ignored. Closing the app window with the X button does **not** pause the daemon — it keeps listening (and hides the app to the tray when one is available).

**Stop speaking mid-sentence.** While Sudou is reading a reply aloud, press **Ctrl+C** in the app window (including in particle mode), click the **Stop speaking** button in the voice card, click the status orb, or choose **Stop speaking** from the tray menu. Playback stops immediately (whether the audio is still being synthesised or already playing), the reply remains in the chat and model context, and Sudou returns to listening. When Sudou is not speaking, Ctrl+C keeps its normal copy behaviour in the text box. The same controls work for voice previews in Settings (Ctrl+C stops the preview without treating it as an error). The underlying IPC control is `{"type":"control","action":"stop_speaking"}`.

**Orb button (manual listening).** The blue status orb in the voice card is clickable (with a hand cursor, hover ring and keyboard Space/Enter support). While Sudou is waiting for the wake word, click it to switch straight into **Listening…** mode — the same state as saying “Sudou”, waiting `audio.wake_ack_seconds` for your command. Click it again while Listening to go back to wake-word mode. While Sudou is reading a reply, clicking the orb stops the speech instead. It is inactive while thinking, waiting for approval, paused or offline. The underlying IPC control is `{"type":"control","action":"toggle_listening"}`.

**Particle mode keybind/button.** With the app focused, **F9** (or the **Particles** button in the voice card, or the tray menu) toggles the chromeless particle view inside the current window (no fullscreen takeover, no panels or text); **F9** or **Esc** exits back to the normal UI. The central particle orb is itself a button, exactly like the normal-mode orb: click it while blue to start listening, click while green to return to wake-word mode, or click while purple to stop Sudou speaking. The animation follows Sudou's actual speech loudness (`voice_level` events derived from the TTS audio envelope) and falls back to a synthesized rhythm if no levels arrive.

---

## Desktop app and system tray

Launch with `sudou app` (or from the desktop launcher installed by `install-service`). The daemon also launches it automatically when needed (`ui.autostart`): on the wake word (`ui.open_on_wake`) and whenever an approval request needs you.

- **Header** — Ollama health, active profile/model, Pause/Resume, Settings.
- **Voice card** — animated orb and plain-language status (“Listening for ‘Sudou’”, “Listening…”, “Thinking…”, “Speaking…”, “Waiting for your approval”, “Paused”, “Microphone unavailable”). The orb is also a button: click it to enter Listening mode without saying “Sudou”, click again to return to wake-word mode, or click while Sudou speaks to stop the speech (hover shows the action). A purple **Stop speaking** button also appears while Sudou is reading a reply (same as pressing **Ctrl+C**), and a **Particles** button enters the F9 particle view.
- **Chat** — English/Japanese bubbles, tool-call cards with previews/results, compression notices, and a last-heard caption. Markdown in assistant messages is rendered.
- **Token meter** — current context estimate vs budget, compression count, whether a rolling summary is active, and total tokens saved.
- **Approval dialog** — shows the exact command/task, reason, and risk level; **Deny** is the safe default, Esc denies. The window is raised and flashes in the taskbar even if it was hidden.
- **Settings** — tabs for Connection (profiles, base URL, API key, TLS, test connection, model), Assistant (system prompt, temperature, context budget, compression), Voice (microphone on/off, TTS, chime, **Microphone input** device picker, **Voice detection** sensitivity, **Pause before reply** (0.4–6.0 s), **Wait after “Sudou”**, **Follow-up window**, **Buffer after reply** (0–5.0 s), “Show what Sudou hears” diagnostics, language, **English voice** and **日本語 voice** pickers with **Preview** buttons, speed), Tools & Safety (enable tools, policy, workspace), and General (auto-open behaviour, config path). The Voice tab is laid out in two roomy groups (“Listening” and “Voice & speech”) in a scrollable pane and the dialog opens at 960×860.

![Voice settings tab](docs/screenshot-voice.png)
- **Delete chat history** — the footer’s red-tinted **Delete chat history** button opens a confirmation dialog, then permanently removes the on-screen transcript, the model’s working context, the compressed rolling summary, compression counters, and the saved `conversations/default.json` log file (the file is deleted, not left empty; it is recreated only when a new message is sent). It is disabled while Sudou is thinking/awaiting approval or when offline, and the daemon refuses a clear mid-turn. Persona, voices, settings and the microphone setup are untouched. The equivalent CLI command is `sudou clear`.
- **Particle mode (focus mode)** — press **F9**, click **Particles** in the voice card, or choose **Particle mode** from the tray menu to hide all controls and let a futuristic **3D particle field fill the current window** (no fullscreen takeover); press **F9** or **Esc** to return, or **Ctrl+C** to stop Sudou mid-sentence without leaving particle mode. A perspective-projected cloud of glowing particles floats in a deep starfield with gyroscopic HUD rings, depth haze and constellation links. Mode colours match the normal voice orb: blue waiting, green Listening, amber Thinking/approval, purple Speaking, red error. When Sudou starts speaking the cloud rushes inward into a bright central core with a mirrored waveform, core glow and shockwaves driven by the real loudness envelope (`voice_level`). The waveform's upper half carries the audio history and the lower half is an exact mirror; a sin² taper brings both ends to the base circle with zero slope so the two sides meet smoothly at 3 and 9 o'clock with no seam; while you speak in green Listening mode, the cloud tightens and emits attention ripples driven by your microphone level (`input_level` events streamed by the daemon at 20 Hz). There are no panels or text, and incoming approval requests automatically exit particle mode so the dialog is visible. The central orb is the one interactive element: it mirrors the normal orb button (start/stop listening, stop speech) and supports click, Space and Enter with a hover ring and hand cursor. Hover text/tooltips are disabled while the F9 view is active; normal-mode tooltips use readable light text on the dark surface. The animation timer runs at up to ~120 Hz on high-refresh displays and the orbital satellite dots use analytic positions, so they glide smoothly instead of stepping around the rings. The mode is implemented by `ParticleField` in `src/sudou/ui.py`.

  ![Particle mode while Sudou speaks](docs/screenshot-particles.png)
  ![Particle mode at rest](docs/screenshot-particles-idle.png)
- **System tray** — when the desktop provides a StatusNotifierItem/AppIndicator host (KDE, Xfce, Cinnamon, MATE, Sway/Waybar, GNOME with the AppIndicator extension, …), Sudou puts an icon in the tray and closing the window hides the app instead of quitting:
  - Tooltip and first menu entry show the live status.
  - **Open Sudou**, **Particle mode** (F9 in-window 3D animation), **Stop speaking** (enabled while Sudou is reading a reply), **Pause/Resume listening**, **Settings…**, **Quit Sudou app**.
  - Click (or double-click) the tray icon to toggle the window.
  - While hidden, completed replies and (with “Open on wake” off) the wake word appear as tray notifications; clicking one reopens the window. Approval requests always bring the window back so the dialog is visible.
  - Hidden window + “Open on wake” on → the window reopens when the wake word is heard. With it off, you get a notification instead.
  - If no tray host is available, closing the window simply exits the app (the daemon keeps running). Set `SUDOU_NO_TRAY=1` to disable tray mode explicitly.

The app is a pure IPC client: quitting it never stops the always-listening daemon.

---

## Ollama: local, cloud, and remote servers

Sudou talks HTTP(S) directly to any Ollama-compatible endpoint through **named profiles**. Configure them in **Settings → Connection** or in `config.toml`; the active profile is used for chat, tool decisions, health checks, and compression summaries.

The default profile points at a local daemon and uses **`deepseek-v4.1-flash:1214-cloud`**. Change the model to anything your endpoint serves (local pulls, cloud models, or a custom model you created with a Modelfile).

`config.example.toml` contains ready-made examples for four setups:

| Profile | Base URL | Notes |
| --- | --- | --- |
| `local` | `http://127.0.0.1:11434` | Your local Ollama daemon (also proxies cloud models when signed in). |
| `cloud` | `https://ollama.com` | Direct Ollama Cloud endpoint; supply an API key. |
| `home-server` | `http://192.168.1.50:11434` | Self-hosted Ollama on another machine on your LAN. |
| `remote-https` | `https://ollama.example.com` | Self-hosted behind HTTPS/reverse proxy (optionally self-signed). |

Each profile supports:

- `base_url` — host and port; trailing `/` or `/api` is normalised; paths like `https://host/ollama` work for reverse proxies.
- `model` — any model available there.
- `api_key` / `api_key_env` — an inline key or the name of an environment variable (default `OLLAMA_API_KEY`). The key is sent as `Authorization: Bearer <key>`. Inline keys are stored in `config.toml` (created with mode `600`) and never sent back to the UI.
- `verify_ssl` — set `false` only for self-signed HTTPS certificates.
- `timeout` — request timeout in seconds (health checks use at most 15 s).

Ways to switch/override:

1. **Settings → Connection** — pick a profile, edit fields, click **New profile…** to add another (e.g. a LAN server), **Test connection** to check reachability and load its model list, then **Save**.
2. **`config.toml`** — edit `[[ollama.profiles]]` and `active_profile`, then restart the daemon or send a `reload_config` control (`kill -HUP` is not wired; use the app or restart the service).
3. **Environment variables** (override the active profile at runtime, never written to the file):
   - `SUDOU_OLLAMA_URL`, `SUDOU_OLLAMA_MODEL`, `SUDOU_OLLAMA_API_KEY`
   - `OLLAMA_API_KEY` (used when a profile's `api_key_env` names it)

### Making your own Ollama reachable from another machine

Ollama listens on `127.0.0.1:11434` by default. On the server:

```bash
# Listen on all interfaces (or put a reverse proxy with TLS in front — recommended)
sudo systemctl edit ollama        # add:  [Service]  Environment="OLLAMA_HOST=0.0.0.0:11434"
sudo systemctl restart ollama
# Open the port in your firewall for your LAN/VPN only, e.g.:
sudo ufw allow from 192.168.1.0/24 to any port 11434 proto tcp
```

If the server sits behind a reverse proxy that requires bearer auth, put the token in the profile's `api_key`/`api_key_env`. For plain LAN addresses leave the key blank. For internet exposure use HTTPS with a real certificate; Sudou's TLS verification is on by default.

**Notes:** only the text of matched commands/conversations is sent to the Ollama endpoint — with a cloud endpoint that means your conversation text leaves your machine, while audio still stays local. `sudou models --profile <name>` lists models on a profile without changing the active one. Health/status automatically follow the active profile and refresh after settings changes.

---

## Customising Sudou

Everything is editable from **Settings** or `~/.config/sudou/config.toml` (see `config.example.toml` for a commented reference).

### Persona and model behaviour

- **System prompt** (`ollama.system_prompt`) — the persona/instructions sent with every request. Sudou appends a short runtime block (date/time, workspace, language, active policy) after it.
- **Temperature, `num_ctx`, `max_tokens` (`num_predict`), `keep_alive`** — standard Ollama options sent with each call when non-default (`num_ctx`/`max_tokens` 0 means “let Ollama/the model decide”).
- **Model per profile** — pick any installed/pulled model, a cloud model, or a custom Modelfile model.

### Using Ollama's Modelfile customisation

`Modelfile.example` shows a ready template:

```bash
# Choose a base model that supports tool calling, then:
ollama create sudou -f Modelfile.example
```

Then set the profile's `model` to `sudou` (Settings → Connection or `config.toml`). Sudou sends its own system prompt with each request, so for a single source of truth copy the Modelfile `SYSTEM` text into the Sudou **System prompt** setting as well; `PARAMETER` values (temperature, `num_ctx`, stops, etc.) in the Modelfile are honoured by Ollama for whatever Sudou does not override. Base models without tool-calling support will chat normally but cannot use `run_command`, `claude_code`, `open_app`, etc.

### Voice

- **Voices** — 28 English + 25 Japanese voices (5 Kokoro + 20 VOICEVOX, both male and female) are in Settings → Voice with descriptions and a **Preview** button (press **Ctrl+C** while it plays to stop the preview); click **Save** after previewing to keep your choice. Stored as `tts.voice_en` (default `af_heart`) and `tts.voice_ja` (default `jf_alpha`; try a VOICEVOX voice such as `vv_metan_normal` or `vv_ryusei_normal` for a different flavour). Speed 0.5–2.0. See [Voices](#voices-where-they-come-from) for the full list and provenance.
- **Microphone input & sensitivity** — choose a specific input device (or system default) and adjust **Voice detection** (`audio.vad_threshold`: lower = more sensitive; try 0.35–0.45 if Sudou misses you, raise it if noise triggers it). Changing either restarts the voice pipeline. `audio.input_device` in `config.toml` accepts a device index or name.
- **“Show what Sudou hears”** (`audio.debug_hear_all`) — displays the Whisper transcript of every unmatched utterance in the app caption (“Heard (EN): … · no wake word matched”). It stays local and never reaches the model; useful for tuning wake words.
- **Two-step wake** — `audio.two_step_wake` (default `true`; checkbox **Settings → Voice → Two-step wake**): saying “Sudou” switches immediately to green Listening mode (chime + awake status). Words in the same utterance after the wake word are still handled as the command after that transition, and if only “Sudou” was said the next utterance is the command. Set `false` to skip the Listening-mode transition and use plain one-breath wake+command. Applied live with no restart.
- **Pause before reply & timing** — **Pause before reply** (`audio.end_silence_ms`, default 1200 ms; adjustable 0.4–6.0 s in Settings → Voice) controls how long silence must last before Sudou answers; raise it to 2.0–3.0 s for slow or hesitant speech. `audio.wake_ack_seconds` (default 10 s; UI “Wait after ‘Sudou’”) is how long Listening mode waits in *silence* for you to start speaking after a wake-only utterance; while speech is in progress the countdown is paused and the mode stays green until the utterance finishes. `audio.followup_seconds` (default 25 s) is the follow-up window after a reply (also paused while speaking). **Buffer after reply** (`audio.post_speech_buffer_ms`, default 1000 ms, adjustable 0–5.0 s in Settings → Voice) keeps the microphone muted and draining after Sudou finishes speaking (including previews and confirmation prompts) before follow-up listening starts, so the TTS output tail and room echo are never captured as a self-triggered command. Changing pause length restarts the listening pipeline briefly; the buffer applies on the next spoken reply without restarting.
- **TTS on/off, wake chime, language hint** (`auto` recommended; `en`/`ja` force the STT language).
- **STT models** — `stt.wake_model` (default `small`; handles wake checks for English and Japanese with `wake_prompt` / `wake_prompt_ja`), `stt.command_model` (default `small`; English and auto-language commands) and **`stt.command_model_ja`** (default **`kotoba-whisper-v2.0-faster`**, a Japanese-specialised CTranslate2 Whisper model used for Japanese commands; empty disables it). `stt.device = "auto"` runs transcription on an NVIDIA GPU when the venv has `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` (otherwise CPU int8); `stt.compute_type = "int8"` becomes `int8_float16` on CUDA. Beam sizes both default to 3; CPU threads default to 8. With `language = "ja"`, startup loads `small` (wake) + kotoba-whisper (commands); in `auto` mode kotoba-whisper loads lazily on the first Japanese command. See [Japanese speech-to-text](#japanese-speech-to-text).
- **Wake-word prompt bias** — `stt.wake_prompt` (default: *“The user says the wake word Sudou, then a request. Sudou, what time is it?”*) is sent as Whisper context only for the wake-word pass. Whisper’s vocabulary *can* encode “Sudou” and “sudo”, but for a rare name it strongly prefers common sound-alikes (“sit up”, “zero”, “sudo …”); the prompt steers it to spell the name correctly. It is applied only to wake checks, never to command transcription, and can be cleared to disable.
- **Custom wake-word spellings** — add to `audio.wake_words` if Whisper has a favourite mishearing of your voice (e.g. `["sudow", "スドゥ"]`); built-in variants and phonetic fuzzy matching (`audio.wake_fuzzy`, default on) already cover a wide range.

### Voices: where they come from

Sudou's speech is **Kokoro-82M v1.0**, a local neural TTS model released by [hexgrad](https://huggingface.co/hexgrad/Kokoro-82M) under the **Apache-2.0** license. The inference runtime is [`kokoro-onnx`](https://github.com/thewh1teagle/kokoro-onnx) (MIT). Sudou downloads two files from the official `kokoro-onnx` GitHub release (`model-files-v1.1`) on first use:

- `kokoro-v1.0.onnx` — the synthesis model (~311 MB)
- `voices-v1.0.bin` — the voice style pack (~27 MB)

Both live in `~/.local/share/sudou/models/kokoro/`. Nothing is fetched from a voice-cloning service; these are pre-trained, synthetic voices.

The Kokoro pack contains **54 voices across 9 languages** (American English 20, British English 8, Japanese 5, Mandarin 8, Spanish 3, French 1, Hindi 4, Italian 2, Brazilian Portuguese 3). Sudou's bilingual pipeline speaks English and Japanese, so **33 Kokoro voices are offered** (28 English: 15 female / 13 male across 20 US + 8 UK; 5 Japanese: 4 female / 1 male). Quality grades below are from Kokoro-82M's official `VOICES.md` (A/A- best; low grades had little training audio — they can sound rougher). For each voice, higher grades generally sound cleaner.

**Japanese phonemiser fix (important).** Japanese speech must go through misaki's **Cutlet** backend (the official Kokoro path) with the **unidic** dictionary installed: `.venv/bin/python -m unidic download` (~526 MB download, ~775 MB installed inside `.venv`). The pyopenjtalk fallback emits ASCII `g`, `ᶉ` and pitch markers that Kokoro silently drops (36–70 characters per sentence), producing the odd “Thai-sounding” accent. With Cutlet, **zero phonemes are dropped**, all five Kokoro Japanese voices transcribe cleanly, and embedded English words are converted to katakana first (Firefox → ファイアフォックス). `sudou doctor` reports whether Cutlet + unidic are present.

### VOICEVOX — extra high-quality Japanese voices (male & female)

For more Japanese variety, Sudou integrates the local **VOICEVOX ENGINE 0.26.2** (CPU build, ~2.2 GB, installed at `~/.local/share/sudou/models/voicevox/engine/`). Sudou starts the engine on demand at `http://127.0.0.1:50021` (about 2 s), reuses an engine that is already running, and stops only an engine it started when the daemon exits. Engine: LGPL-3.0; each voice character has its own usage terms (see the engine's `licenses.json`; personal use here).

The 20 VOICEVOX entries exposed in Settings → Voice (both male and female; each key is `vv_*`):

| Gender | Character (styles) | Keys |
| --- | --- | --- |
| Female | 四国めたん — bright, standard | `vv_metan_normal`, `vv_metan_amaama` (あまあま), `vv_metan_tsuntsun` (ツンツン), `vv_metan_sasayaki` (ささやき) |
| Female | 春日部つむぎ / 雨晴はう / 冥鳴ひまり / 波音リツ | `vv_tsumugi_normal`, `vv_hau_normal`, `vv_himari_normal`, `vv_ritsu_normal` |
| Female | 九州そら | `vv_sora_normal`, `vv_sora_sasayaki` |
| Female | ずんだもん — cute mascot | `vv_zundamon_normal`, `vv_zundamon_amaama` |
| Male | 玄野武宏 — young, clear | `vv_takehiro_normal`, `vv_takehiro_yorokobi` (喜び), `vv_takehiro_tsungire` (ツンギレ) |
| Male | 白上虎太郎 — boyish, lively | `vv_kotaro_normal` (ふつう) |
| Male | 青山龍星 — deep, calm | `vv_ryusei_normal`, `vv_ryusei_shittori` (しっとり), `vv_ryusei_sasayaki` (囁き) |
| Male | ちび式じい — elderly male | `vv_chibishikiji_normal` |

Tested via Whisper: 四国めたん, 春日部つむぎ, ずんだもん, 冥鳴ひまり, 玄野武宏, 白上虎太郎 and 青山龍星 transcribe accurately; each synthesises a 6 s sentence in roughly 1.5–3 s on CPU. `tts.voicevox_url` and `tts.voicevox_dir` override the endpoint/install location; if the engine is not installed, the other voices keep working and `sudou doctor` notes it as optional. Only Japanese is served by VOICEVOX; English stays on Kokoro.

**How to install VOICEVOX manually on another machine:** download `voicevox_engine-linux-cpu-x64-0.26.2.7z.001` from the [VOICEVOX engine releases](https://github.com/VOICEVOX/voicevox_engine/releases), extract it with `7z x`, and move the `linux-cpu-x64` folder to `~/.local/share/sudou/models/voicevox/engine` (so `engine/run` exists). Sudou handles the rest.

| Language | Voice | Key | Grade | Character |
| --- | --- | --- | --- | --- |
| US female | Heart (default) | `af_heart` | A | Warm, clear — top-rated |
| US female | Bella | `af_bella` | A- | Expressive, energetic |
| US female | Nicole | `af_nicole` | B- | Soft, breathy, audiobook style |
| US female | Sarah / Aoede / Kore | `af_sarah` / `af_aoede` / `af_kore` | C+ | Clear, friendly / bright / calm |
| US female | Alloy / Nova / Sky | `af_alloy` / `af_nova` / `af_sky` | C / C / C- | Neutral / crisp / light |
| US female | Jessica / River | `af_jessica` / `af_river` | D | Little training data |
| US male | Fenrir / Michael / Puck | `am_fenrir` / `am_michael` / `am_puck` | C+ | Confident / warm / upbeat |
| US male | Echo / Eric / Liam / Onyx | `am_echo` / `am_eric` / `am_liam` / `am_onyx` | D | Smooth / casual / relaxed / deep |
| US male | Adam / Santa | `am_adam` / `am_santa` | F+ / D- | Limited / very little training data |
| UK female | Emma | `bf_emma` | B- | Soft British — best UK voice |
| UK female | Isabella / Alice / Lily | `bf_isabella` / `bf_alice` / `bf_lily` | C / D / D | Polished / gentle / light |
| UK male | Fable / George | `bm_fable` / `bm_george` | C | Storyteller / classic British |
| UK male | Lewis / Daniel | `bm_lewis` / `bm_daniel` | D+ / D | Mature / neutral |
| Japanese female | Alpha (default) | `jf_alpha` | C+ | Clear — best Japanese voice |
| Japanese female | Gongitsune / Tebukuro | `jf_gongitsune` / `jf_tebukuro` | C | Storyteller / gentle |
| Japanese female | Nezumi | `jf_nezumi` | C- | Light, youthful |
| Japanese male | Kumo | `jm_kumo` | C- | Calm male Japanese |

Good starting picks: **Heart** or **Bella** for English; **Emma** if you prefer British; **Michael** or **Fenrir** for a male English voice. For Japanese, **Alpha** (Kokoro, now with the fixed Cutlet phonemiser) or **四国めたん (ノーマル)** (`vv_metan_normal`) for a female voice; **玄野武宏 (ノーマル)** (`vv_takehiro_normal`) or **青山龍星 (ノーマル)** (`vv_ryusei_normal`) for a male voice; **Kumo** (`jm_kumo`) is the Kokoro male option. Click **Preview** in Settings → Voice to hear a sample with any of them (the preview uses the selected voice immediately; press **Save** to make it active).

The voice metadata lives in `src/sudou/tts.py` (`VOICE_CATALOG`). The other 21 voices in the pack (Mandarin, Spanish, French, Hindi, Italian, Portuguese) are not shown because Sudou's recognition and speech pipeline is English/Japanese.

### Listening diagnostics

If Sudou doesn't react when you speak:

```bash
.venv/bin/sudou mic-test --seconds 12
# then say "Sudou, what time is it?" (or 「スドウ、今何時？」) twice
```

`mic-test` captures locally, prints each utterance with its level (RMS/peak), the Whisper transcript and whether the wake word matched — nothing is sent to Ollama or saved. Alternatively turn on **Settings → Voice → “Show what Sudou hears”** (`audio.debug_hear_all = true`); unmatched utterances then appear in the app caption as `Heard (EN): “…” · no wake word matched`.

Also check:

- **Microphone volume** — `sudou doctor` now flags quiet mic sources. If your default source is low (for example 27% / −34 dB), raise it to ~80–100% in `pavucontrol`, `wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0.8`, or your desktop mixer.
- **Right device / audio effects** — pick a specific **Microphone input** in Settings → Voice if “system default” is not the mic you speak into. If **Easy Effects** (or another PipeWire filter chain) processes the microphone, its noise gate, noise suppression or gain can cut off the start of the wake word or amplify fan noise; bypass/disable the input effects while testing, especially to distinguish a mic-processing problem from a Sudou problem.
- **Fan/room noise** — rising mic gain also raises background noise, which can make VAD see continuous “speech” (no segments end) or drown out a quiet wake word. Keep the mic at a level where `sudou doctor` shows a reasonable source volume and `mic-test` reports individual utterances; speaking close to the mic (or using a headset) helps most.
- **Sensitivity** — lower **Voice detection** to `0.40` (or `0.35`) if your normal speaking voice is quiet.
- **Wake spelling** — if `mic-test` shows a consistent mishearing (e.g. “Sue toe” or “ストウ”), it is usually already matched by the fuzzy matcher; if not, add that exact spelling to `audio.wake_words` in `config.toml`.

---

## Automatic token compression

Long conversations would eventually overflow the model context or waste tokens. Sudou keeps the prompt within `context.max_tokens` using three layers, triggered when the estimated context reaches `trigger_ratio` (default 75%) of the budget:

1. **Prune old tool output** — tool results older than the last `prune_tool_outputs_after` messages (default 6) are replaced by a short placeholder. Cheap and lossless for recent work.
2. **Rolling summary** — the oldest complete turns are merged with the existing summary by the active Ollama model. The prompt asks for compact English, preserving user facts/preferences, decisions, paths, commands, outcomes, open tasks and errors. If the summariser call fails, a deterministic extractive summary is used instead. Recent turns always stay verbatim, and the summary is re-injected as a trusted system message on every call.
3. **Hard trim (last resort)** — if one enormous turn still exceeds the budget, the oldest turns are dropped at user-turn boundaries (keeping tool-call/tool-result pairs intact) and oversized content is truncated with an ellipsis. The summary is shrunk/dropped if needed.

What you see:

- A notice in the chat: “Context compressed · 9.3k → 4.2k tokens (pruned tool output, rolling summary)”.
- The token meter shows the current estimate, budget, compression count, summary state, and total saved tokens.
- Compression happens before each model call and is persisted with the conversation; the **full chat transcript** remains visible in the app (only the model-facing context is compressed).

Tuning: `context.max_tokens` (default 8192), `trigger_ratio` (0.75), `summarize` (true), `max_summary_tokens` (700), `prune_tool_outputs_after` (6). The token count is a tokenizer-free estimate (≈4 Latin chars/token, ≈1 token per kana/kanji — deliberately conservative); keep `max_tokens` comfortably below the model's real context window. Tool outputs are also truncated at `tools.max_output_chars` (default 8000 characters, head+tail kept).

---

## Tools, commands, Claude Code, and safety

Tools are offered to the model via Ollama native tool calling and executed by the daemon:

| Tool | What it does | Notes |
| --- | --- | --- |
| `run_command` | Non-interactive bash command (`bash -lc`), returns exit code + combined output. | `cwd` relative to workspace; default timeout 60 s (max 600 s); output truncated head+tail; runs in its own process group and is killed on timeout. |
| `claude_code` | Runs `claude -p "<task>" --output-format json --permission-mode acceptEdits` in the workspace (configurable via `tools.claude_command`, `tools.claude_extra_args`). | Default timeout 900 s (max 3600 s). Parses Claude Code's JSON result (turn count/cost) with raw-text fallback. Requires the Claude Code CLI on `PATH` and logged in. Nested `CLAUDECODE` env vars are stripped so it works even when Sudou was launched from a Claude Code session. |
| `open_app` | Launches a GUI app by executable name (`firefox`, `code`, `spotify`, `kitty`) or desktop ID (`org.gnome.Nautilus.desktop`). | Validates names, tries `gtk-launch` for `.desktop` IDs / unknown executables, then a detached executable launch. |
| `open_url` | Opens an `http(s)` URL with `xdg-open`. | Other schemes (`file:`, `javascript:`) are rejected. |
| `get_time` | Current local date/time, optional IANA timezone. | No confirmation needed. |

Tools run with your user permissions in `tools.workspace` (default `~/Documents`) unless a `cwd` is given; relative `cwd` is resolved inside the workspace. **They are not sandboxed** — that is what lets Sudou do real work, and why approvals exist.

### Approval policies (`tools.policy`)

| Policy | `run_command` | `claude_code` | `open_app` | `open_url`, `get_time` |
| --- | --- | --- | --- | --- |
| `ask` (default) | Always confirm | Confirm | Confirm | Allowed |
| `auto` | Auto-run clearly read-only commands (no shell metacharacters; `ls`, `cat`, `pwd`, `git status/log/diff/…`, `df`, `ollama list`, `--version`/`--help`, …); confirm everything else | Confirm | Allowed | Allowed |
| `trusted` | Auto-run (except always-confirm power commands) | Auto-run | Allowed | Allowed |

Always enforced, in every mode:

- **Blocked outright:** recursive deletion of `/`, `~`, `/home`, `/etc`, `/usr`, `/var`, `/boot` (including `/home/<user>`), `rm --no-preserve-root`, `mkfs*`, `dd … of=/dev/…`, redirects to raw disks, `wipefs`, `fdisk/sfdisk/sgdisk/parted/gdisk` on `/dev/…`, fork bombs, recursive `chmod 777 /` / `chown … /`, disk `shred`/`wipe`.
- **Always confirm (even in `trusted`):** `shutdown`, `reboot`, `poweroff`, `halt`, `init 0/6`, `systemctl poweroff/reboot/halt/kexec`.

Approval UX: the desktop app pops an approval card (and raises itself); the CLI `sudou ask` prompts on a TTY (non-interactive runs deny unless `--yes`); voice users can answer yes/no in English or Japanese. A denial is reported back to the model so it can respond gracefully instead of retrying. The model is instructed never to claim success without a tool result.

---

## Voice pipeline details

- **Capture** — 16 kHz mono via `sounddevice` (PortAudio → PipeWire/PulseAudio), falling back to `parecord` if PortAudio cannot open a stream (`audio.backend = auto | sounddevice | parecord`; `audio.input_device` selects a specific device). A capture failure leaves text chat and the app fully usable and is reported in the UI/log.
- **Endpointing** — stateful Silero VAD v6 (ONNX, ~0.3 ms/frame) over 512-sample frames, with a 300 ms pre-roll, 250 ms minimum speech, a **1.2 s default trailing-silence cut-off** (adjustable 0.4–6.0 s via Settings → Voice → Pause before reply / `audio.end_silence_ms`; 2–3 s recommended for slower speakers), and a 25 s maximum utterance (`audio.max_utterance_seconds`). An energy VAD fallback exists if ONNX Runtime can't load.

### Japanese speech-to-text

Japanese command accuracy is improved with **kotoba-whisper-v2.0-faster** (a Japanese-specialised distillation of Whisper large-v3, converted to CTranslate2 by kotoba-tech, MIT): ~1.5 GB, stored in `~/.local/share/sudou/models/whisper/kotoba-whisper-v2.0-faster/`. Sudou uses it automatically when the STT language is Japanese (`stt.language = "ja"`) or when auto-detection recognises Japanese, and keeps the multilingual `small` model for the wake-word pass (with the Japanese wake prompt) because `small` proved more reliable for short wake words.

**GPU acceleration.** With an NVIDIA GPU, install the CUDA runtime libraries into the venv once:

```bash
uv pip install --python .venv/bin/python nvidia-cublas-cu12 nvidia-cudnn-cu12
```

`stt.device = "auto"` then picks CUDA (`int8_float16`) and falls back to CPU int8 if CUDA or the libraries are missing. On the RTX 3060 test machine, kotoba-whisper transcribes ~2.2 s of Japanese audio in **~0.35 s** (vs ~9.4 s on CPU), and `small` runs in ~0.2 s. If you later run a large *local* Ollama model, remember the STT models also hold ~1 GB of VRAM; set `stt.device = "cpu"` if VRAM is tight.

**Benchmark** (12 synthetically spoken Japanese assistant commands, three voices; CER = character error rate after punctuation normalisation; beam 3):

| Model / device | CER clean | CER with fan-like noise (8 dB SNR) | Avg latency |
| --- | ---: | ---: | ---: |
| `small` CPU int8 (old default) | 8.8% | 7.8% | 2.5–2.8 s |
| `small` CUDA float16 | 8.7% | 9.0% | 0.15–0.24 s |
| **`kotoba-whisper-v2.0` CUDA int8_float16** | **6.8%** | **7.6%** | **0.3–0.4 s** |

The Japanese model fixed errors like 要約→用約 and produced cleaner kanji; for wake words, `small` with `wake_prompt_ja` was the most reliable (kotoba-whisper sometimes misheard isolated short wake phrases as unrelated words). The model downloads automatically on first Japanese use if it is missing (~1.5 GB, once).
- **Wake check** — the `wake` transcription pass runs on every detected utterance locally. Utterances without the wake word are discarded immediately (nothing is stored or sent anywhere). Both wake and command passes default to beam size 3 with the same `small` model, so a combined “Sudou, <command>” utterance is transcribed accurately in a single pass and the remainder is used directly as the command. If you give wake and command different models or beam sizes, matched wake+command utterances are re-transcribed with the command settings.
- **Wake-word matching** — tolerant of Whisper's spelling of the rare name. Explicit Latin variants include **`sudo`**, **`sudou`**, `sudoh`, `sue dough`, `sue doe`, `sue doh`, `sue toe`, `sew do`, `soo do`, `SUDU`, `pseudo` (alone), and real-voice mishearings such as `sit up` and `zero` when used as the wake word (guarded so “sit up straight”, “zero degrees”, “zero is a number”, “see do it” and similar ordinary phrases are ignored); Japanese variants include すどう / スドウ / スドー / 須藤 / 首藤 / 都道 (not 都道府県) / 部道 / すどい, optional prefixes (“hey”, “ok”, “ねえ”, “もしもし”) and honorifics (さん, ちゃん, くん, 様). The wake-word pass also uses `stt.wake_prompt` to make Whisper actually output `Sudou` in the first place (see Voice), and `sudou`, `sudo`, and any extra `audio.wake_words` are valid inputs for the matcher. **Phonetic fuzzy matching** (`audio.wake_fuzzy`, default on) adds tolerance for other spellings: the first one–two words are compared against canonical spellings by edit distance 1 or Soundex `S300` (so “sue toe”, “sew do”, “soo toe” match) with ordinary words like “soda”, “see do”, “say do”, “suede”, “sudoku”, “so do I/they/it” excluded; in Japanese the leading kana run may differ by one character from すどう/すどー/すどお (e.g. すどい, すどうい), excluding words like すごい and 水道. Bare `sudo` counts only when followed by natural language or nothing, never when followed by a real sudo command (`sudo apt install`, `sudo systemctl …`, `sudo -i`, `sudo rm …`, …). The command remainder preserves the original casing/script/punctuation. Add your own variants in `audio.wake_words`, or set `audio.wake_fuzzy = false` to restrict to explicit variants.
- **Language** — Whisper auto-detects language per utterance (`stt.language = "auto"`); kana is decisive for Japanese, and a mislabelled ASCII utterance is treated as English. The reply is voiced by `voice_en` or `voice_ja` based on the reply text and user language. A Japanese command after an English wake word works seamlessly.
- **Diagnostics** — unmatched transcripts are logged at DEBUG level; with `audio.debug_hear_all = true` they are also sent to the app caption. `sudou mic-test` runs the same pipeline locally without the daemon or LLM and prints input levels, transcripts and match results.
- **TTS** — Kokoro v1.0 ONNX via `kokoro-onnx`, with Japanese phonemisation through `misaki[ja]`'s **Cutlet** backend + unidic dictionary (the official Kokoro path; falls back to pyopenjtalk then espeak only if Cutlet is unavailable). Embedded English words in Japanese replies are converted to katakana. Optional VOICEVOX voices (`vv_*`) are synthesised by the local VOICEVOX engine instead. Synthesis runs in a worker thread (~1–3 s for a 4–6 s sentence on CPU). Replies are cleaned of Markdown/code blocks/URLs before speaking and clipped to `tts.max_chars`. Playback uses `paplay` (then `pw-play`/`aplay`), while the loudness envelope drives the app's particle mode (`voice_level`). **Ctrl+C** (or the Stop speaking button / tray menu) interrupts synthesis or playback immediately without reporting an error. A short two-note chime signals wake-word detection.
- **Mic-level stream for attention** — while the microphone is open, `VoiceSession` computes a perceptual loudness (RMS mapped from −55…−15 dBFS to 0…1) at 20 Hz and emits `input_level` events. The daemon broadcasts them over the same IPC socket, and the particle field uses them to tighten/brighten and emit ripples while you speak in Listening mode. Nothing is recorded or sent anywhere else.
- **No echo loop** — while Sudou is thinking, speaking, or reading a confirmation prompt, the capture queue is drained and the segmenter reset, so it does not hear itself. After speech ends the microphone stays muted and draining for **Buffer after reply** (`audio.post_speech_buffer_ms`, 1.0 s default) to absorb the audio tail/room echo, then reopens into follow-up mode (unless paused).
- **State machine** — `wake` → `await` (green “Listening…” mode; default two-step path with chime, idle timeout 10 s that pauses while you speak) → command. Same-utterance “Sudou, …” enters Listening mode first and then handles the remainder as the command; with `audio.two_step_wake = false` it goes straight to the command without the Listening status transition. After a reply, `followup` (25 s default, also paused while speaking) accepts commands without the wake word; cancel phrases (“never mind”, キャンセル, やめて, …) return to wake mode; during confirmations, every utterance is routed to the yes/no classifier.
- **Latency** — on a 16-core laptop CPU with `small` int8 and beam 3, expect roughly 1.5–2.5 s to transcribe a short utterance before the LLM call starts (the daemon loads the model in ~2 s at startup). Local GPU transcription can be enabled with `stt.device = "cuda"` if CUDA/cuDNN are installed. For faster (less accurate) wake checks set `stt.wake_beam_size = 1`, or `stt.wake_model = "base"` for lower memory/CPU at the cost of accuracy on the rare wake word.

---

## CLI reference

| Command | Purpose |
| --- | --- |
| `sudou init [--config PATH] [--no-detect]` | Create config (clean defaults, chmod 600) and, if the default model isn't on the endpoint, select an installed tool-capable model. |
| `sudou doctor [--config PATH]` | Check config, Ollama, model availability, Whisper/onnxruntime/sounddevice, microphone, audio player, TTS models, Japanese G2P, Claude Code CLI, xdg-open and display. Exit code 1 on failures. |
| `sudou daemon [--config PATH] [--socket PATH] [--no-audio] [--no-tts] [--text-only] [--log-level LEVEL] [--health-interval SEC]` | Run the daemon in the foreground. `--text-only` disables microphone and TTS. |
| `sudou app [--socket PATH] [--config PATH]` | Open the desktop app (connects to the running daemon, reconnects automatically). |
| `sudou ask TEXT… [--socket PATH] [--config PATH] [--new-conversation] [--yes] [--timeout SEC]` | Send one message, print the reply. Approval prompts appear on a TTY; non-interactive runs deny unless `--yes` is given. Replies from the CLI are not spoken aloud. |
| `sudou status [--socket PATH] [--config PATH]` | Print daemon, profile, Ollama health, audio/agent status, context stats, TTS status and pending approvals. |
| `sudou clear [--socket PATH] [--config PATH]` | Delete all chat history: clears the daemon’s in-memory transcript/context/rolling summary and removes the saved chat log file. Refused while a turn is in progress. |
| `sudou mic-test [--seconds N] [--config PATH]` | Local microphone + wake-word test: prints each detected utterance's level, Whisper transcript, detected language and whether the wake word matched, then exits. Nothing is sent or saved. |
| `sudou models [--config PATH] [--profile NAME]` | List models on an Ollama profile. |
| `sudou install-service [--config PATH] [--enable]` | Write and reload the user systemd unit, desktop launcher and icon; `--enable` also enables and starts it now. |
| `sudou uninstall-service [--disable]` | Remove the unit/desktop/icon; `--disable` stops and disables the service first. |
| `sudou --version` | Print version. |

IPC protocol (newline-delimited JSON over the Unix socket, owner-only permissions): client requests `hello`, `get_state`, `chat`, `confirm`, `control` (`pause`, `resume`, `clear_history`, `reload_config`, `stop_speaking`, `show_ui`), `update_settings`, `test_connection`; daemon events `state`, `status`, `message`, `transcript`, `wake`, `tool_call`, `compression`, `token_stats`, `confirm_request`, `confirm_resolved`, `health`, `config`, `settings_saved`, `connection_test`, `tts_status`, `presence`, `history_cleared`, `turn_complete`, `error`.

---

## Run as a service

```bash
.venv/bin/sudou install-service            # write unit + desktop entry, reload systemd, do not start yet
.venv/bin/sudou install-service --enable   # also: systemctl --user enable --now sudou.service
```

This creates:

- `~/.config/systemd/user/sudou.service` — runs `python -m sudou daemon` (with `--config` when given), `Restart=on-failure`, ordered after the graphical session/PipeWire.
- `~/.local/share/applications/sudou.desktop` and `~/.local/share/icons/hicolor/scalable/apps/sudou.svg` — launcher for `sudou app`.

Useful commands: `systemctl --user status sudou`, `journalctl --user -u sudou -f`, `systemctl --user restart sudou`, `systemctl --user disable --now sudou`, `sudou uninstall-service --disable`. The app started by the daemon needs `DISPLAY` or `WAYLAND_DISPLAY` in the user systemd environment (normal on desktop sessions); on a headless box text/IPC use still works because UI autostart is skipped.

---

## Configuration reference

Default path: `~/.config/sudou/config.toml` (override with `--config` or `SUDOU_CONFIG`). `config.example.toml` is the fully commented reference. Key sections:

- `[ollama]` — `active_profile`, `system_prompt`, `temperature`, `num_ctx`, `max_tokens`, `keep_alive`, and `[[ollama.profiles]]` (`name`, `base_url`, `model`, `api_key`, `api_key_env`, `verify_ssl`, `timeout`).
- `[context]` — `max_tokens`, `trigger_ratio`, `summarize`, `max_summary_tokens`, `prune_tool_outputs_after`.
- `[audio]` — `enabled`, `backend`, `input_device` (device index or name, empty = system default), `followup_seconds`, `wake_ack_seconds`, `end_silence_ms`, `post_speech_buffer_ms` (0–5000 ms, default 1000; mic stays muted/draining this long after speech before follow-up listening), `max_utterance_seconds`, `min_utterance_ms`, `vad_threshold` (0.2–0.8; lower = more sensitive), `wake_words`, `wake_fuzzy` (phonetic wake matching, default true), `two_step_wake` (default true: enter green Listening mode on the wake word; same-utterance remainder is then handled as the command), `debug_hear_all` (show unmatched transcripts in the app caption, default false).
- `[stt]` — `wake_model`, `command_model`, `command_model_ja` (Japanese-specialised commands; empty disables), `device` (`auto` = CUDA when available, else CPU; `cpu`; `cuda`), `compute_type`, `cpu_threads`, `language`, `wake_prompt` (English/multilingual wake context; empty disables), `wake_prompt_ja` (Japanese wake context), `wake_beam_size`, `command_beam_size`.
- `[tts]` — `enabled`, `engine` (`kokoro`/`none`), `voice_en`, `voice_ja`, `speed`, `chime`, `model_dir`, `auto_download`, `max_chars`, `voicevox_url` (default `http://127.0.0.1:50021`), `voicevox_dir` (default `~/.local/share/sudou/models/voicevox/engine`).
- `[tools]` — `enabled`, `policy`, `workspace`, `command_timeout`, `claude_timeout`, `claude_command`, `claude_extra_args`, `max_tool_iterations`, `max_output_chars`.
- `[ui]` — `autostart`, `open_on_wake`.
- `[daemon]` — `socket`, `log_level`.

Environment variables (override at runtime; never persisted by `init`/`ensure_config`):

| Variable | Effect |
| --- | --- |
| `SUDOU_CONFIG` | Config file path. |
| `SUDOU_SOCKET` | Daemon socket path. |
| `SUDOU_OLLAMA_URL`, `SUDOU_OLLAMA_MODEL`, `SUDOU_OLLAMA_API_KEY` | Override the active profile's endpoint/model/key (locked in the UI while set). |
| `OLLAMA_API_KEY` | Default env var consulted by profiles' `api_key_env`. |
| `SUDOU_POLICY` (`ask`/`auto`/`trusted`), `SUDOU_WORKSPACE`, `SUDOU_LANGUAGE` (`auto`/`en`/`ja`) | Override those settings. |
| `SUDOU_NO_AUDIO=1`, `SUDOU_NO_TTS=1`, `SUDOU_NO_TOOLS=1`, `SUDOU_NO_UI=1`, `SUDOU_NO_TRAY=1` | Disable the microphone, spoken replies, tools, UI autostart, or tray mode. |
| `SUDOU_LOG_LEVEL` | Logging level. |

Defaults: socket `$XDG_RUNTIME_DIR/sudou.sock` (mode 600); config saved with mode 600 when it may contain an API key.

---

## Files, data, and privacy

| What | Where |
| --- | --- |
| Config (mode 600) | `~/.config/sudou/config.toml` |
| Whisper models (Hugging Face cache) | `~/.local/share/sudou/models/whisper/` |
| Kokoro model + voices | `~/.local/share/sudou/models/kokoro/` (`kokoro-v1.0.onnx`, `voices-v1.0.bin`) |
| Whisper / kotoba-whisper STT models | `~/.local/share/sudou/models/whisper/` (`small`, `kotoba-whisper-v2.0-faster`) |
| CUDA runtime for GPU STT | `.venv/lib/python3.12/site-packages/nvidia/{cublas,cudnn}/` (from `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`; preloaded automatically) |
| unidic dictionary (Japanese Cutlet G2P) | `.venv/lib/python3.12/site-packages/unidic/dicdir/` — install with `.venv/bin/python -m unidic download` |
| VOICEVOX engine (optional Japanese voices) | `~/.local/share/sudou/models/voicevox/engine/` (log: `~/.local/share/sudou/models/voicevox/engine.log`) |
| Conversation (model context, rolling summary, UI history) | `~/.local/share/sudou/conversations/default.json` |
| Socket | `$XDG_RUNTIME_DIR/sudou.sock` |
| Systemd unit / desktop entry / icon | `~/.config/systemd/user/sudou.service`, `~/.local/share/applications/sudou.desktop`, `~/.local/share/icons/hicolor/scalable/apps/sudou.svg` |

**Deleting chat history:** use the app’s **Delete chat history** button (with confirmation) or `sudou clear`. Both clear the in-memory conversation, rolling summary, compression counters and UI transcript, and delete the saved `conversations/default.json` log file; an empty history is never re-saved, so the file stays gone until you start a new conversation. Diagnostic transcript lines already written to systemd’s journal (only when `audio.debug_hear_all` is on) are managed by journald and are not deleted by this button — turn that setting off to stop new ones. Settings, personas and voices live in `config.toml` and are not affected.

**Privacy:** ambient audio is processed entirely on-device (Silero VAD + local Whisper) and kept only in memory; utterances that don't match the wake word are dropped without transcription storage or network transfer. When a wake word matches, the command text, conversation, and compressed summaries are sent to the configured Ollama endpoint — if that endpoint is a cloud/remote server, that text leaves your machine. The desktop app exchanges events with the daemon over a user-only Unix socket. Nothing is sent anywhere else.

---

## Testing

```bash
.venv/bin/python -m pytest -q                  # unit + integration tests (no network, ~10 s)
SUDOU_RUN_LIVE=1 .venv/bin/python -m pytest -q tests/test_live_deepseek.py   # real Ollama/DeepSeek calls
```

The default suite covers wake-word/confirmation/language classification, config round-trips and env overrides, the layered compression engine (pruning, rolling summary, fallback, hard trim, persistence), policy decisions for dangerous/safe commands, the Ollama HTTP client (auth, paths, errors, tool-call parsing against a local fake server), tools (including a fake Claude Code CLI), the agent loop (tool calls, approvals, denials, iteration cap, compression events), audio endpointing and the voice state machine, the Whisper wake-prompt bias, the voice catalog, speech-envelope generation, VOICEVOX HTTP integration (against a fake engine), daemon IPC/confirmations/settings/control/voice-level/shutdown, and the desktop UI/tray/particle-mode logic offscreen (PySide6). There are 359 tests at the time of writing (2 gated live DeepSeek tests skipped by default), including TTS stop/cancellation tests for Ctrl+C mid-speech, the UI shortcut/button/tray/orb paths, a voice-loop regression test proving a long command utterance is completed in green Listening mode instead of timing out mid-sentence, a daemon timing test proving the microphone stays muted for the post-speech buffer before follow-up listening reopens, tests for the input-level stream used by the reactive 3D particle field, a geometry test proving the speaking waveform is mirrored and meets itself smoothly at both ends, and regression tests that speech/mic effects still trigger at the high 8 ms frame rate while focus, hover and tooltip behavior stay correct.

During development the following live checks were also run:

- DeepSeek (`deepseek-v4.1-flash:1214-cloud`) through the real agent: English chat, Japanese reply with `get_time`, `run_command` with approval, and a real rolling-summary compression that retained user facts across the summary.
- DeepSeek through the real daemon and `sudou ask`/`status`/`models`, including approved and auto-denied tool requests.
- Synthesized English and Japanese speech (Kokoro → 16 kHz → Silero VAD → Whisper → wake matcher → `VoiceSession` → spoken yes/no classification), including wake-only, wake+command, cross-language switching, and approval phrases.
- Real microphone capture (`sounddevice`, 1.2 s), `paplay` playback, and an audio-enabled daemon reaching `audio=listening`.
- The desktop app rendered offscreen for visual checks, and tray behaviour exercised with a simulated tray host (the session has a StatusNotifierWatcher, so the real tray icon should appear when the app runs).

---

## Troubleshooting

- **“Ollama offline” / connection errors** — `sudou doctor`, confirm `base_url` and that the server listens on an address reachable from this machine (`OLLAMA_HOST=0.0.0.0:11434` for remote). 401/403 means the API key is missing or wrong; TLS errors on self-signed servers need `verify_ssl = false` for that profile.
- **401 / 404 hints** — the daemon surfaces them in the app/CLI; check model name spelling for 404.
- **Model doesn't use tools** — choose a tool-capable model (Ollama `/api/tags` capabilities include `tools`); the default DeepSeek cloud model supports tools. `sudou models` shows capabilities.
- **No microphone / “Microphone unavailable”** — check `pactl info` and default source, install `portaudio`/`pipewire-pulse`, or set `audio.backend = "parecord"` / `audio.input_device`. `parecord` is used automatically if PortAudio fails.
- **Sudou doesn't react / “it doesn't listen”** — start with `.venv/bin/sudou mic-test --seconds 12` and speak normally twice; it prints the input level, what Whisper heard and whether the wake word matched. Common causes: (1) **quiet mic input or loud noise** — `sudou doctor` warns when the default source volume is below 50% (27% / −34 dB was observed on the development machine); raise it modestly in `pavucontrol`/`wpctl`, but note that with loud fan noise too much gain floods VAD (a DeepFilterNet/RNNoise input effect helps); (2) **wrong input device or audio effects** — choose the right **Microphone input** in Settings → Voice; bypass Easy Effects input gates/EQ and prefer putting noise removal first; (3) **VAD threshold too high for a soft voice** — lower **Voice detection** to 0.40–0.45; (4) **Whisper spells your “Sudou” in an unexpected way** — `stt.wake_prompt` already biases it toward “Sudou”, and common mishearings are matched explicitly and phonetically; if a new spelling still appears in “Show what Sudou hears”/`mic-test`, add it to `audio.wake_words`. Combined “Sudou, what time is it?” utterances are the most reliable; wake-only utterances are the hardest for Whisper on a rare name.
- **No sound** — `paplay` must exist and the default sink must work (`paplay /usr/share/sounds/...` or another WAV). TTS model download problems appear in logs (`journalctl --user -u sudou -f`); `tts.auto_download` controls automatic fetching.
- **Tray icon missing** — your desktop needs a StatusNotifierItem host. KDE/Xfce/Cinnamon/MATE provide one; on GNOME install the AppIndicator/KStatusNotifierItem extension; on Hyprland add a tray module (e.g. waybar's `tray`, or swaync). This Hyprland session already exports a StatusNotifierWatcher. Without a tray host, closing the window exits the app normally.
- **App didn't auto-open** — the daemon needs `DISPLAY`/`WAYLAND_DISPLAY` and `ui.autostart = true`; see `journalctl --user -u sudou`. With the window already open but hidden to tray, behaviour is controlled by `ui.open_on_wake`.
- **Slow transcription** — CPU `small` is ~1–2 s per short utterance; try `stt.device = "cuda"` if you have CUDA/cuDNN, or accept the trade-off with `wake_model = "base"`.
- **Compression seems aggressive** — `context.max_tokens` is the full budget and compression triggers at 75%. Raise it (up to the model's real context window) or lower `max_summary_tokens`; the displayed token counts are conservative estimates.

---

## Known limitations

- Single shared conversation and one pending approval at a time.
- No barge-in: the microphone is muted while Sudou thinks/speaks, so you can't interrupt by voice mid-reply (Pause/Resume via app/tray works any time).
- Wake-word detection relies on Whisper transcripts, not a dedicated acoustic keyword spotter: a very short isolated “Sudou” is sometimes misheard (mitigated with explicit variants, phonetic fuzzy matching, and diagnostics; tested with synthesized speech, acoustic speaker→microphone loopback and unit tests, but not 100% guaranteed for every voice, accent or noisy room). Use `sudou mic-test` and `audio.wake_words` / `audio.vad_threshold` / `audio.input_device` to tune for your setup.
- Very low microphone input levels degrade recognition before Whisper even runs; `sudou doctor` reports the default source volume, and the app lets you select a device and lower the voice-detection threshold.
- TTS quality depends on Kokoro's espeak-based English phonemiser (misaki + Cutlet is now used for Japanese, which requires the unidic dictionary); occasional mispronunciations are possible. VOICEVOX Japanese voices are optional and need the separate engine; VOICEVOX voices are not available offline if the engine directory is missing (Kokoro voices still work).
- Kokoro English voice quality varies by training data (see grades); VOICEVOX covers Japanese male/female variety more richly, while English has 28 Kokoro voices (15 female, 13 male).
- Commands are not sandboxed and run with your permissions; approvals and the destructive-command blocklist are guardrails, not a security boundary. Review approval previews.
- Tool calling requires a model with tool support and an Ollama version that implements `/api/chat` tools.
- The system-tray integration depends on the desktop's tray host (StatusNotifierItem). It was verified with automated tests and a simulated tray; if your desktop lacks a tray host, the app falls back to normal window behaviour.
- One OS user; the Unix socket is protected by filesystem permissions (`0600`), not a separate auth layer.
- Japanese TTS and STT were validated with synthesized speech; microphone quality, accents and rare names may need wake-word/voice tuning.
