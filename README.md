<a id="readme-top"></a>

<div align="center">

# Empathize

**A voice assistant that hears *how* you said it, then answers in a voice that means it.**

Conversational AI with emotions · speech emotion recognition + emotion-controllable text-to-speech

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](#-run-it)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](tts/pyproject.toml)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97_Transformers-4.48%2B-FFD21E?style=flat-square)](emotion_recognition/)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?style=flat-square&logo=uv&logoColor=white)](tts/uv.lock)
[![MIT licence](https://img.shields.io/badge/licence-MIT-blue?style=flat-square)](LICENSE)

[![Wav2Vec2](https://img.shields.io/badge/emotion-Wav2Vec2_base-0467DF?style=flat-square&logo=meta&logoColor=white)](emotion_recognition/)
[![faster-whisper](https://img.shields.io/badge/speech--to--text-faster--whisper_large-412991?style=flat-square)](speech_to_text/)
[![Zonos v0.1](https://img.shields.io/badge/voice-Zonos_v0.1-24292f?style=flat-square)](tts/)
[![Groq](https://img.shields.io/badge/LLM-Groq_%C2%B7_gpt--oss--20b-F55036?style=flat-square)](tts/empathetic_ai.py)

[![Components work individually](https://img.shields.io/badge/status-components_work_individually-2ea44f?style=flat-square)](#-where-it-stands)
[![Full loop needs more VRAM](https://img.shields.io/badge/full_loop-needs_%3E6_GB_VRAM-orange?style=flat-square)](#-where-it-stands)
[![TESS held-out accuracy](https://img.shields.io/badge/emotion_accuracy-100%25_on_held--out_TESS-informational?style=flat-square)](emotion_recognition/train.ipynb)

[Hear it](#-hear-it) ·
[Where it stands](#-where-it-stands) ·
[How a conversation runs](#-how-a-conversation-runs) ·
[Steering the voice](#-steering-the-voice) ·
[Repository map](#-repository-map) ·
[Run it](#-run-it)

</div>

## 🎧 Hear it

<div align="center">

<table>
<tr>
<td width="50%" align="center">
<a href="docs/samples/heartfelt.mp4"><img src="docs/images/sample-heartfelt.png" alt="Heartfelt sample: a 55-second clip, warm and tender, shown as a pink-to-amber waveform. Click to play." width="100%"></a>
</td>
<td width="50%" align="center">
<a href="docs/samples/mean.mp4"><img src="docs/images/sample-mean.png" alt="Mean sample: a 41-second clip, sarcastic and mocking, shown as a violet-to-red waveform. Click to play." width="100%"></a>
</td>
</tr>
<tr>
<td valign="top">

> *"You're one of the few people I can talk to about literally anything, even when my day is the most uneventful thing ever."*

</td>
<td valign="top">

> *"Must be exhausting spending all your time doing absolutely nothing… True talent."*

</td>
</tr>
</table>

<sub>Two messages to the same friend, one a thank-you, one a roast, both spoken by the Zonos voice in <a href="tts/"><code>tts/</code></a>.
What changes between them is the words and the emotion conditioning. Click a card to play it (<a href="docs/samples/">MP4 with sound</a>).</sub>

</div>

Most voice assistants flatten everything into one cheerful tone. Empathize keeps the emotion in the loop on
both ends: it **listens** for the emotion in your voice with a fine-tuned Wav2Vec2 classifier while
faster-whisper transcribes the words, an LLM writes a reply **together with an 8-number emotion vector**, and
Zonos **speaks** the reply with that emotion, pitch variation and pace.

> [!IMPORTANT]
> **Each part runs on its own; the whole loop has not run on one machine yet.** Whisper large and Zonos
> together need more than the 6 GB of VRAM the project was built on (CUDA ran out of memory), and long
> Zonos replies hit the same limit. On a bigger GPU the parts can be joined as drawn
> [below](#-how-a-conversation-runs).

## 📍 Where it stands

| 🎭 **7** | 🎯 **100 %** | 🎚️ **8-D** | ⏱️ **≈ 3 min** | 🧠 **6 GB** |
|:---:|:---:|:---:|:---:|:---:|
| emotions recognised from speech | held-out accuracy, 560 TESS clips | emotion vector steering the voice | to fine-tune the classifier (3 epochs) | VRAM: the limit that split the loop |

**Works**
- [x] **Emotion recognition from speech.** Wav2Vec2-base fine-tuned on the Toronto Emotional Speech Set:
  disgust, anger, sadness, happiness, surprise, fear, neutral. Every clip of the 20 % held-out split was
  classified correctly ([`train.ipynb`](emotion_recognition/train.ipynb)). TESS is clean, acted speech from two
  speakers, so expect lower accuracy on a laptop microphone.
- [x] **Live speech-to-text.** faster-whisper (large, CUDA, fp16) with energy-based silence detection: speak,
  pause, get the sentence ([`speech_to_text/`](speech_to_text/)).
- [x] **Emotional replies, spoken.** Type a message; the LLM answers in strict JSON with text, 8 emotion weights
  and 4 audio settings; Zonos speaks it ([`tts/empathetic_ai.py`](tts/empathetic_ai.py)). The samples above
  come from this voice.

**Not done yet**
- [ ] One script that runs microphone → transcription + emotion → LLM → voice end to end (needs a GPU with more than 6 GB).
- [ ] Feeding the detected emotion of the user into the LLM prompt.
- [ ] Testing the emotion classifier on speakers and microphones outside TESS.

### 🎬 Videos

| Demo | Project overview |
|:---:|:---:|
| <a href="https://youtu.be/rGL9ZemUdhU"><img src="https://img.youtube.com/vi/rGL9ZemUdhU/maxresdefault.jpg" alt="YouTube: Demo, EmpathizeAI: Conversational AI with Emotions" width="100%"></a> | <a href="https://youtu.be/cyZ9JFP-gVE"><img src="https://img.youtube.com/vi/cyZ9JFP-gVE/maxresdefault.jpg" alt="YouTube: Empathize, Conversational AI overview" width="100%"></a> |
| Empathize answering with emotion | What it is and how the parts fit |

## 🔄 How a conversation runs

```mermaid
flowchart LR
    MIC["🎙️ Microphone<br/>16 kHz mono"]
    subgraph listen["Listen: in parallel"]
        direction TB
        STT["📝 faster-whisper large<br/>speech → words"]
        SER["🎭 Wav2Vec2 classifier<br/>speech → emotion"]
    end
    LLM["🧠 LLM on Groq<br/>reply text<br/>+ 8 emotion weights<br/>+ pitch · rate · quality"]
    TTS["🗣️ Zonos v0.1<br/>emotion-conditioned TTS"]
    SPK["🔊 Speaker"]
    MIC --> STT & SER
    STT -. "words" .-> LLM
    SER -. "how they were said" .-> LLM
    KB["⌨️ Typed message<br/>(today)"] --> LLM
    LLM --> TTS --> SPK
```

Solid arrows run today in [`tts/empathetic_ai.py`](tts/empathetic_ai.py). The dotted ones are the join that
needs the bigger GPU: [`speech_to_text/`](speech_to_text/) and [`emotion_recognition/`](emotion_recognition/)
each work on their own.

## 🔉 Steering the voice

The LLM is told to answer **only** in JSON. Its reply carries the words, how much of each of Zonos's
8 emotions to put in them, and four audio settings. For *"I got the job!"*:

```json
{
  "text": "That's wonderful news! Congratulations on this big achievement!",
  "emotions": {
    "happiness": 0.95, "sadness": 0.02, "disgust": 0.01, "fear": 0.02,
    "surprise": 0.30,  "anger": 0.01,   "other": 0.05,   "neutral": 0.10
  },
  "audio": { "vqscore": 0.78, "pitch_std": 55.0, "speaking_rate": 16.0, "dnsmos": 4.2 }
}
```

[`EmotionTTS`](tts/emotion_tts.py) turns that into Zonos conditioning:

| | Setting | Range | What it does |
|:---:|---|---|---|
| 🎭 | `emotions` | 0–1 each | the 8-D emotion vector, in Zonos's order: happiness, sadness, disgust, fear, surprise, anger, other, neutral |
| 📈 | `pitch_std` | 20–45 calm · 60–150 expressive | pitch variation; more variation reads as more emotional |
| ⏩ | `speaking_rate` | 12–18 here | phonemes per second |
| ✨ | `vqscore` | 0.5–0.8 | target voice quality; high values pull towards neutral speech |
| 🔈 | `dnsmos` | 1–5, ≈ 4 | target clean-speech score; also favours neutral delivery |
| 🎯 | `cfg_scale` · `min_p` · `seed` | 2.0 · 0.15 · 420 | how strictly to follow the conditioning, sampling, reproducibility |

<details>
<summary><b>Why the emotion weights don't always land</b></summary>

The emotion vector is entangled with the rest of the conditioning ([`tts/CONDITIONING.md`](tts/CONDITIONING.md)):
text that *reads* angry is easier to make sound angry than to make sound sad; a low `pitch_std` caps how
emotional any line can sound; and high `vqscore` / `dnsmos` nudge everything towards neutral. That is why
the LLM writes the audio settings alongside the emotions instead of leaving them fixed, and why the prompt
tells it not to slow sad replies down too far.

</details>

## 📁 Repository map

| Path | What |
|---|---|
| [`emotion_recognition/`](emotion_recognition/) | `recognizer.py`: the `EmotionRecognizer` class and a CLI · `train.ipynb`: fine-tuning on TESS · `trained_model/`: config and tokenizer files |
| [`speech_to_text/`](speech_to_text/) | `transcriber.py`: live microphone transcription with silence detection · `main.py`: prints what you say |
| [`tts/`](tts/) | `empathetic_ai.py`: the chat loop · `emotion_tts.py`: `EmotionTTS` · `zonos/`: Zyphra's model code ([details](tts/README.md)) |
| [`docs/`](docs/) | the audio samples and the images in this README |
| [`requirements.txt`](requirements.txt) | everything outside Zonos: Groq, faster-whisper, librosa, the notebook's extras |
| [`.env.example`](.env.example) | `GROQ_API_KEY` and an optional `GROQ_MODEL` |

## 🚀 Run it

**You need** Linux or macOS, Python 3.10+, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU with 6 GB+ of
VRAM (Zonos also runs on CPU, slowly), a free [Groq API key](https://console.groq.com/keys), and two system
libraries:

```bash
sudo apt install -y espeak-ng portaudio19-dev    # macOS: brew install espeak-ng portaudio
```

**Set up once**, everything in one environment inside `tts/`:

```bash
git clone https://github.com/JomGeorge66/empathize.git
cd empathize/tts
uv sync                                  # Zonos + PyTorch into tts/.venv
uv pip install -e .
uv pip install -r ../requirements.txt    # Groq, faster-whisper, librosa, …
cp ../.env.example ../.env               # then paste your GROQ_API_KEY into it
```

**Talk to it** (from `tts/`):

```bash
uv run python empathetic_ai.py           # type a message, hear the reply; 'quit' to stop
uv run python emotion_tts.py             # or just hear one sad line, no LLM
```

**The listening side** (from the repository root):

```bash
uv run --project tts python speech_to_text/main.py                     # speak, pause, see the words
uv run --project tts python emotion_recognition/recognizer.py clip.wav # predict the emotion of a clip
```

> [!NOTE]
> The classifier's weights (≈ 380 MB) are too big for git, so `trained_model/` holds only its config.
> Run [`emotion_recognition/train.ipynb`](emotion_recognition/train.ipynb) from inside `emotion_recognition/`
> once: it downloads TESS through `kagglehub`, fine-tunes for 3 epochs (about 3 minutes on a GPU) and saves
> the weights into `trained_model/`.

> [!TIP]
> Each Zonos reply is capped at 30 seconds of audio, and long replies are where 6 GB runs out. Any Groq chat
> model can stand in for the default by setting `GROQ_MODEL` in `.env`.

## 🙏 Built on

| | |
|---|---|
| [Zonos v0.1](https://github.com/Zyphra/Zonos) by Zyphra | the emotion-conditioned voice; its code in [`tts/`](tts/) is Apache 2.0 ([licence](tts/LICENSE)) |
| [Toronto Emotional Speech Set](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) | 2,800 acted clips, 7 emotions, used to fine-tune the classifier |
| [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base) by Meta AI | the speech encoder under the emotion classifier |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) by SYSTRAN | live transcription |
| [Groq](https://groq.com/) | fast LLM inference for the replies |

## 📄 Licence

MIT ([`LICENSE`](LICENSE)), except the Zonos code in [`tts/`](tts/), which is Zyphra's and stays under
Apache 2.0 ([`tts/LICENSE`](tts/LICENSE)).

<p align="right"><a href="#readme-top">↑ back to top</a></p>
