# WayASR

WayASR captions system audio or a microphone on Linux and transcribes audio files to plain text. Watch live captions in the terminal or display them over your Wayland desktop.

Speech recognition runs in a separate [audio.cpp](https://github.com/0xShug0/audio.cpp) or [llama.cpp](https://github.com/ggml-org/llama.cpp) server using Qwen3-ASR. Run it locally on a CPU or GPU, or connect to an existing server. Audio goes to the server you select.

## Install

Use [uv](https://docs.astral.sh/uv/) to install from the repository. WayASR requires Python 3.10 or newer. Python 3.14 also supports the optional Wayland overlay.

```sh
git clone https://github.com/sitiyou/wayasr.git
cd wayasr
uv tool install --python 3.14 '.[live]'
uv tool update-shell
```

For **Wayland subtitles**, use `uv tool install --python 3.14 '.[live,wayland]'` in place of the install command above. For **file transcription only**, use `uv tool install .`. Open a new terminal if your shell cannot find `wayasr`.

Live capture needs PulseAudio or PipeWire-Pulse and the `parec` command. Install `pulseaudio-utils` on Debian or Ubuntu, or `libpulse` on Arch Linux. File transcription does not need a sound server.

## Connect to a server

```sh
wayasr config init
```

Use **↑/↓** to move, **Enter** to edit and **Esc** to go back. **Ctrl+U** clears a text field. The menu opens inline and preserves terminal history. Choose **Save configuration** to write your changes, or **Ctrl+C** to cancel. Setup downloads no models and starts no services.

### Run a local server

1. Install one of the server binaries below. Choose a build with support for your CPU or GPU and Qwen3-ASR.
2. Select **Managed local service** and choose the matching **Backend**. A check mark beside **Server executable** means WayASR found an executable file. Select the row to type a command or browse for the binary.
3. Choose **ASR model** and **Device**, then **Save configuration**. If you leave the device unset, WayASR asks you to choose one when saving.

| Backend | Executable | Model setup |
| --- | --- | --- |
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | `audiocpp_server` | Choose a 0.6B or 1.7B Q8_0 preset, or select a local file. WayASR downloads missing presets when preparing the server. Optional forced alignment uses a second model. |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `llama-server` | Download a matching ASR model and audio projector. Set **Advanced settings → Model directory** or select both files explicitly. |

<details>
<summary>Which llama.cpp files do I need?</summary>

Choose both files from the same row and place them in the model directory.

| Size | ASR model | Audio projector |
| --- | --- | --- |
| [0.6B](https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF) | `Qwen3-ASR-0.6B-Q8_0.gguf` | `mmproj-Qwen3-ASR-0.6B-Q8_0.gguf` |
| [1.7B](https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF) | `Qwen3-ASR-1.7B-Q8_0.gguf` | `mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` |

**Auto** looks for a complete pair at startup and prefers 1.7B if both pairs are present. Choose a specific size to pin the pair. The audio.cpp presets use a different model layout.

</details>

Start the server in the foreground and keep this terminal open.

```sh
wayasr serve
```

Run [live captions](#live-captions) or [transcribe a file](#transcribe-a-file) in another terminal. To run in the background instead, [install the systemd user service](#run-in-the-background).

### Use an existing server

Choose **Existing server** even if the server runs on the same machine. Select the backend and enter its root URL, such as `http://127.0.0.1:8087`. Omit the API endpoint path. For audio.cpp, enter the server's ASR model ID and, if enabled, its alignment model ID.

Save and go straight to `wayasr live` or `wayasr transcribe`. WayASR skips local device discovery in this mode. The client has no API-key option.

## Live captions

`wayasr live` captures the default audio output. Play a video or podcast, then run one of these commands.

```sh
wayasr live                              # System audio
wayasr live --source @DEFAULT_SOURCE@    # Default microphone
wayasr live --language Chinese           # Specify the spoken language
pactl list short sources                 # List names to use with --source
```

WayASR detects the language automatically unless you specify one. Normal text in the live preview shows words shared by successive recognition results. Dim text can still change. Press **Ctrl+C** to stop recording and finish pending requests.

| Option | Effect |
| --- | --- |
| `--partial-interval 2` | Request previews every two seconds to reduce inference load. The default is one second. |
| `--partial-interval 0` | Transcribe only completed segments. Turn off **Forced alignment** first. |
| `--max-segment 8` | Limit the live audio buffer to about eight seconds. The default is 10, with a range of 1–25. |
| `--plain` | Disable the Rich display and inference timing. The terminal still uses line updates. |
| `--url URL` | Override the server address for this run. Use `--backend` separately to change the protocol. |

### Wayland subtitles

The overlay needs the `wayland` extra, an active Wayland session, Vulkan and a compositor that supports `wlr-layer-shell`.

```sh
wayasr live --overlay
wayasr live --overlay --overlay-font-size 48 --overlay-duration 10
```

The overlay uses two left-aligned rows near the bottom of the desktop. Text grows to the right, then fills the second row before scrolling up. When alignment confirms the start of a sentence, the remaining words keep their position. The terminal prints every completed line.

The first preview appears immediately. The overlay then samples the latest preview every 250 ms, skipping unchanged text. Final results appear immediately and stay visible for at least 750 ms before another preview can replace them. Long final results with unseen text use successive two-row pages within the caption duration, which defaults to eight seconds. New results can replace those pages. `--partial-interval` controls how often WayASR requests recognition.

<details>
<summary>How does WayASR handle fast or continuous speech?</summary>

WayASR compares previews at word boundaries, keeping English technical names and version numbers together while allowing individual Chinese characters to stabilize. It keeps agreed text visible as the tail changes. A final result with no matching words can replace the preview.

Silero VAD closes a segment after a 480 ms pause, or 320 ms after about five seconds of speech. With audio.cpp, **Forced alignment** can time a sentence ending shared by two previews. At 80% of the buffer limit, WayASR can also use a shared clause boundary or the end of an agreed word.

An aligned cut releases the corresponding audio. If the buffer fills first, WayASR looks for a recent pause. Without one, it retains up to 512 ms of overlap to protect words at the cut. This can occasionally repeat a word. Alignment runs separately from recognition, so a slow or failed alignment request does not stop transcription.

</details>

## Transcribe a file

```sh
wayasr transcribe recording.wav
wayasr transcribe meeting.flac > transcript.txt
wayasr transcribe interview.mp3 --language English --max-segment 15 --timeout 180
```

WayASR decodes the file to mono 16 kHz PCM and scans it for speech before sending the first request. It skips silence, splits at pauses and looks for a quiet point when speech continues up to the segment limit. The default limit is 25 seconds. Set `--max-segment` to a value from 1 to 25.

Each segment is transcribed once. WayASR prints the result as soon as that request finishes. Output is plain text without timestamps. Supported formats depend on libsndfile. Convert unsupported formats such as some AAC or M4A files to WAV first.

## Local server settings

Run `wayasr config init` again to edit individual settings. Each local backend remembers its last saved executable, model, device and startup options, including when you switch to an existing server. Only the active draft is saved. With redirected input or output, the editor uses numbered line prompts.

| Advanced setting | Backend | What to choose |
| --- | --- | --- |
| **Port** | Both | Defaults to `8087`. Choose a free port if another server uses it. |
| **CPU threads** | Both | Enter a positive count or `default` to let the backend choose. `--threads N` overrides this for `serve` and `service install`. |
| **Idle unload (s)** | Both | Defaults to 180 seconds. Set `0` to keep models in memory between requests. |
| **Load models** | audio.cpp | **On first use** defers loading until a request arrives. **At startup** moves that wait to server startup. |
| **Alignment model** | audio.cpp | Select a preset or local model when forced alignment is enabled. |
| **GPU layers** | llama.cpp | Enter `auto`, `all` or a nonnegative count. CPU mode forces zero and hides this option. |
| **Flash Attention** | llama.cpp | Choose `auto`, `on` or `off`. |

For lower first-request latency with audio.cpp, choose **At startup** and set **Idle unload (s)** to `0`. This keeps the models in RAM or VRAM while the server runs.

**Apply changes** by restarting `wayasr serve` or rerunning `wayasr service install` for a managed background service. Saving the configuration alone leaves the running server unchanged.

### Run in the background

Stop any foreground server using the same port first. On Linux with systemd, install the service under your own account.

```sh
wayasr service install
systemctl --user status wayasr.service
journalctl --user -u wayasr.service -f
```

The install command enables and starts the service. Running it again regenerates the launch command and restarts the service. Use `wayasr service uninstall` to stop and remove it while keeping models and settings.

## Settings and diagnostics

```sh
wayasr config show
wayasr live --help
wayasr serve --help
```

Command-line options take precedence over supported environment variables, then saved settings and built-in defaults. `WAYASR_URL` sets the client address. `WAYASR_MODEL_DIR` sets the llama.cpp model directory. Language, capture source and overlay preferences are chosen at runtime.

| Default Linux path | Contents |
| --- | --- |
| `~/.config/wayasr/config.json` | Active configuration and saved inactive local settings under `local_backends` |
| `~/.local/share/wayasr/models/` | Default model directory |

The paths follow the corresponding XDG environment variables.

### Live diagnostics

`WAYASR_LOG` sets the minimum log level for `wayasr live`. Choose `DEBUG`, `INFO`, `WARNING` (default), `ERROR` or `CRITICAL`. Logs go to stdout alongside terminal captions. WayASR saves no log files. Debug output can include private speech and alignment details.

```sh
WAYASR_LOG=INFO wayasr live --overlay   # Show request timing and subtitle updates
WAYASR_LOG=DEBUG wayasr live --overlay  # Include recognized and displayed text
```

Follow a `segment` number from `submit` to `result` to compare queue time (`wait_ms`) with recognition time (`elapsed_ms`). A `drop preview` entry marks a discarded result. An `overlay submit` entry marks an update sent to the desktop renderer.

If live recognition falls behind, try the 0.6B model or a longer preview interval. If captions split unexpectedly, check the alignment events and the live segment limit.
