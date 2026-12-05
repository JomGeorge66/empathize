# tts/

Emotion-controllable speech for Empathize, built on [Zonos v0.1](https://github.com/Zyphra/Zonos) by Zyphra.

| File | What |
|---|---|
| [`empathetic_ai.py`](empathetic_ai.py) | the chat loop: you type, the LLM answers with text **and** an emotion vector, Zonos speaks it |
| [`emotion_tts.py`](emotion_tts.py) | `EmotionTTS`: turns text + 8 emotion weights + audio parameters into a waveform |
| [`zonos/`](zonos/) | the Zonos model code, vendored from an early-2025 snapshot of Zyphra's repo |
| [`CONDITIONING.md`](CONDITIONING.md) | Zyphra's notes on every conditioning input (emotion, pitch, speaking rate, …) |

`zonos/`, `pyproject.toml`, `uv.lock` and `CONDITIONING.md` are © Zyphra under the [Apache 2.0 licence](LICENSE).
Setup and usage are in the [main README](../README.md#-run-it).
