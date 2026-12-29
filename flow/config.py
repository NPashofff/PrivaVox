"""Central configuration for the Flow dictation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FlowConfig:
    # --- Hotkey -----------------------------------------------------------
    # Push-to-talk key. Resolved to a pynput key object in flow.hotkey.
    # "auto" picks the platform default there: "alt_r" (right Option) on
    # macOS — behavior identical to the old fixed default — and "ctrl_r"
    # (right Ctrl) on Windows, where right Alt is AltGr on BG keyboards and
    # types characters. Explicit names ("alt_r", "ctrl_r", …) are honored
    # everywhere.
    hotkey: str = "auto"

    # --- Audio ------------------------------------------------------------
    sample_rate: int = 16_000          # Hz, what Whisper expects
    channels: int = 1                  # mono
    min_recording_s: float = 0.4       # shorter recordings are discarded (tap debounce)
    # Recording stops by itself at this length and is processed like any other;
    # the pill counts down before it. Longer transcripts would not fit the
    # cleanup model's context together with its answer.
    max_recording_s: float = 180.0
    # RMS energy gate: recordings whose overall RMS (float32, full scale 1.0)
    # is below this are treated as silence and never sent to STT.
    # Reference points on this machine: speech clips ~0.15, digital silence 0.0.
    energy_threshold: float = 0.005

    # --- STT ----------------------------------------------------------------
    stt_model_repo: str = "mlx-community/whisper-large-v3-turbo"
    # STT engine behind flow/stt.py: "auto" picks per platform (darwin →
    # "mlx", win32 → "faster-whisper"). Explicit values are honored on ANY
    # platform (e.g. the faster-whisper CPU path on a Mac — that is the W2
    # test): "mlx", "faster-whisper" (device auto: CUDA if usable, else CPU),
    # "faster-whisper-cuda" (float16), "faster-whisper-cpu" (int8). The
    # -cuda/-cpu values are what Install-PrivaVox.ps1 writes to settings.json.
    # "govorbg" (macOS, picked from the menu when it is installed): a small,
    # fast Bulgarian model, see flow/platform_darwin/stt_govorbg.py.
    # "whisper-turbo" (macOS, from the menu): mlx with the fast model for the
    # final text too, without stt_accurate_model_repo.
    stt_engine: str = "auto"
    # STT model: "auto" resolves per engine in flow/stt.py (mlx →
    # stt_model_repo above; faster-whisper →
    # "deepdml/faster-whisper-large-v3-turbo-ct2"). Set explicitly to force a
    # HF repo or a faster-whisper size name ("small" is the weak-CPU choice
    # Install-PrivaVox.ps1 offers).
    stt_model: str = "auto"
    # Slower but more accurate model for the final transcript (macOS/mlx only;
    # the live text always uses the fast one). Used only when it is already in
    # the Hugging Face cache — never downloaded behind the user's back (3 GB).
    # "" turns it off.
    stt_accurate_model_repo: str = "mlx-community/whisper-large-v3-mlx"
    # "auto": use Whisper's detected language; if the top detection is neither
    # "en" nor "bg", force whichever of the two is more probable.
    # "en" / "bg": always force that language.
    language_mode: str = "auto"
    # UI language for menus/HUD, set by the installer, default Bulgarian.
    ui_language: str = "bg"

    # --- Live text (macOS shell) ---------------------------------------------
    # What happens WHILE the key is held: "off", "hud" (preview in the pill),
    # "field" (typed into the field, replaced by the cleaned text on release)
    # or "field-raw" (typed, never cleaned). See flow/live.py.
    live_mode: str = "hud"
    # Consecutive partial transcripts that must agree before a word is typed
    # into the field. More = fewer wrong words, more lag.
    live_agreement_passes: int = 2

    # --- Cleanup LLM (Ollama) ----------------------------------------------
    ollama_url: str = "http://localhost:11434/v1/chat/completions"
    ollama_model: str = "todorov/bggpt"   # BgGPT-Gemma-3-4B-IT Q4_K_M
    ollama_timeout_s: float = 30.0        # per-request timeout; on expiry we fall back to raw
    ollama_keep_alive: str = "30m"        # keep the model resident between dictations
    # Own Ollama's lifecycle: start `ollama serve` at boot if nothing answers,
    # stop it again on quit. An Ollama that was already up is somebody else's
    # (brew service, Ollama.app) and is never stopped — see flow/llm_service.py.
    manage_ollama: bool = True

    # --- Insertion ----------------------------------------------------------
    clipboard_restore_delay_s: float = 0.3  # wait after Cmd-V before restoring clipboard
    key_event_delay_s: float = 0.03         # small gap between key down and key up
    # direct-typing insertion (remote sessions): pause between per-character
    # Unicode keystrokes — RDP forwards ONE char per event over the network,
    # so a small gap keeps ordering reliable without being humanly slow
    type_chunk_delay_s: float = 0.008
    # Remote Desktop paste: wait after the staged copy before telling the user
    # "ready for Ctrl+V", so the clipboard announcement can cross the network
    # to the remote session, and so a late remote→Mac write is caught by the
    # verify step. Bump if the remote still pastes the PREVIOUS content.
    remote_clipboard_settle_s: float = 0.7
    # Windows App announces the Mac clipboard to the remote ONLY when its
    # window becomes key (no timer). When True, PrivaVox scripts the human
    # sequence — deactivate the client (invisibly: it briefly activates
    # itself), copy the text WHILE it is deactivated, hand focus back. Set
    # False only to diagnose focus weirdness (then only a manual window
    # switch syncs the clipboard).
    remote_reactivate_nudge: bool = True

    # Save each dictation's raw capture to last-recording.wav (cwd = the app
    # runtime dir) for diagnosing recognition problems: is the audio itself
    # clipped/choppy (capture bug) or clean (ASR bug)? Off by default —
    # it keeps a voice recording on disk. Toggle via settings.json.
    debug_save_recording: bool = False
    # Keep this many dictations (sound + recognized text) in the runtime dir's
    # "recordings" folder, then stop: material for comparing speech models with
    # scripts/stt_compare.py. 0 = off. Mac shell only; set in settings.json.
    collect_recordings: int = 0

    # Write the dictated text itself to the log. Off: only its length.
    log_dictations: bool = False

    # Languages this pipeline supports (used by the auto-detect fallback).
    supported_languages: tuple[str, ...] = field(default=("en", "bg"))

    # --- ASR sidecar (flow/server.py) ---------------------------------------
    # localhost-only HTTP server exposing an OpenAI-compatible
    # /v1/audio/transcriptions endpoint. Never bind to 0.0.0.0.
    server_host: str = "127.0.0.1"
    server_port: int = 8880

    # --- Personal dictionary (Phase 3) --------------------------------------
    # Plain-text file, one term per line ("#" comments and blank lines
    # ignored), EN+BG mixed. A missing file means an empty dictionary (no
    # error). See flow/dictionary.py and docs/phase3-dictionary.md.
    dictionary_path: str = "dictionary.txt"

    # --- Accessibility: rhotacism compensation (Phase 3) --------------------
    # Optional compensation for speakers with rhotacism, an impediment where
    # an intended "р"/"r" can reach Whisper as "л"/"в" (Bulgarian) or
    # "w"/"l" (English), or be dropped. When True, a compact speaker-profile
    # block is added to the cleanup prompt (flow/cleanup.py, RHOTACISM_BLOCK)
    # so the LLM can restore phonetically-plausible substitutions from
    # context. Off by default; opt in via settings.json
    # ({"speaker_rhotacism": true} — both app shells load it) or by
    # constructing FlowConfig(speaker_rhotacism=True). When False, the
    # cleanup prompt is byte-identical to the tuned prompt (mirrors the
    # empty-dictionary guarantee).
    speaker_rhotacism: bool = False


DEFAULT = FlowConfig()
