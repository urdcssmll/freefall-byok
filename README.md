# Freefall BYOK (Bring Your Own Key - Windows Edition)

[![Support me on Ko-fi](https://img.shields.io/badge/Support_me_on-Ko--fi-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/urdcssmll)

A Windows-focused fork of [`colonelpanic8/freefall`](https://github.com/colonelpanic8/freefall) that replaces the ChatGPT Skydive subscription requirement with **Bring Your Own Key (BYOK) multi-provider support** (Google Gemini, Groq, OpenRouter, or local Ollama), an **in-overlay provider & model switcher**, and **push-to-talk voice input** powered by Groq Whisper.

Control your Windows desktop hands-free: the AI sees your screen, draws click-through annotations (boxes, circles, lines, text) directly over your windows, and executes mouse clicks and keyboard actions.

> **100% Free & Open Source (MIT License).** No subscriptions, no paywalls. If this project saved you a monthly AI subscription, feel free to support development on [Ko-fi](https://ko-fi.com/urdcssmll)!

---

## What's New in Freefall BYOK

* **Bring Your Own Key (No ChatGPT Skydive Account Required):** Use your own free or paid API keys directly on Windows.
* **Built-in Provider & Model Switcher (`--bar`):** Switch seamlessly between **Google Gemini**, **Groq**, **OpenRouter**, **Custom / Local Ollama**, or the original **Skydive** backend straight from the floating overlay bar - with settings saved automatically to `config.toml`.
* **Push-to-Talk Voice Input (`whisper-large-v3-turbo`):** Click the microphone button in the floating bar to speak your command, transcribe it in ~0.2s via Groq Whisper, and automatically send it to your active vision model.
* **Automatic Rate-Limit Backoff:** Built-in retry handling for `429 Too Many Requests` responses on free-tier APIs.
* **Full Windows Click-Through Overlay:** Preserves the native layered transparent overlay (`--mode windows`) for live visual highlights and desktop automation.

---

## Quick Start (Pre-built Windows Release)

1. Download **`freefall-byok-windows-x64.zip`** from the [**Releases**](../../releases) page and extract it.
2. Open PowerShell or Command Prompt in the extracted folder and run:
   ```powershell
   .\freefall.exe --mode windows --bar
   ```
3. Expand the floating bar, open the **Model** dropdown, and click **Key & model...** to enter your free API key:
   * **Google Gemini (Recommended for high free-tier limits):** Get a free key at [Google AI Studio](https://aistudio.google.com) and use `gemini-3.5-flash-lite` (or `gemini-helium`).
   * **Groq (Required for Voice Input & fast inference):** Get a free key at [GroqCloud Console](https://console.groq.com). Once saved under **Groq**, the microphone button in the bar works across all providers!
   * **OpenRouter:** Get a free key at [OpenRouter](https://openrouter.ai/keys) and use `openrouter/free` or `google/gemma-4-26b-a4b-it:free`.
   * **Local / Offline (Ollama):** Select **Custom**, set the Base URL to `http://localhost:11434/v1`, any dummy key (e.g. `ollama`), and a local vision model like `qwen2.5vl:7b`.

### Emergency Stop
* Press **`Escape` twice quickly** at any time to immediately stop AI mouse/keyboard control and clear all drawings from your screen.

---

## Building from Source (Windows)

Make sure you have [Rust](https://rustup.rs/) and CMake installed, then run:

```powershell
$env:CMAKE_POLICY_VERSION_MINIMUM = "3.5"
cargo build --release
.\target\release\freefall.exe --mode windows --bar
```

---

## Credits & License

* Based on the original [**Freefall**](https://github.com/colonelpanic8/freefall) project by [`colonelpanic8`](https://github.com/colonelpanic8).
* Licensed under the **MIT License** ? see [`LICENSE`](LICENSE) for details.

