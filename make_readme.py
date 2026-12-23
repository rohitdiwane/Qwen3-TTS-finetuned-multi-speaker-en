import json, shutil, sys
from collections import defaultdict
from pathlib import Path
import soundfile as sf

REPO = "rohitdiwane/Qwen3-TTS-12Hz-0.6B-Base-multi-en"
EPOCH2 = sys.argv[1:3] if len(sys.argv) == 3 else None   # train and val loss of epoch 2

clips = defaultdict(list)
for line in open("multi.jsonl", encoding="utf-8"):
    r = json.loads(line)
    seconds = sf.info(r["audio"]).duration
    if 1 <= seconds <= 20:                     # same filter as training
        clips[r["speaker"]].append(seconds)
names = sorted(clips)

out = Path("hub_multi")
(out / "samples").mkdir(parents=True, exist_ok=True)
for n in names:
    shutil.copy(f"originals/{n}.wav", out / "samples" / f"{n}_original.wav")
    shutil.copy(f"out_{n}.wav", out / "samples" / f"{n}_generated.wav")

def player(file):
    return f'<audio controls src="https://huggingface.co/{REPO}/resolve/main/samples/{file}"></audio>'

total = sum(len(v) for v in clips.values())
val = sum(max(2, len(v) // 20) for v in clips.values())
data_rows = "\n".join(f"| {n} | {len(clips[n])} | {sum(clips[n]) / 60:.1f} |" for n in names)
loss_rows = "| 0 | 2.466 | 2.346 |\n| 1 | 2.004 | 2.389 |"
if EPOCH2:
    loss_rows += f"\n| 2 | {EPOCH2[0]} | {EPOCH2[1]} |"
samples = "\n\n".join(
    f"### {n}\n\n**Original recording**\n\n{player(n + '_original.wav')}\n\n"
    f"**Fine-tuned model**\n\n{player(n + '_generated.wav')}" for n in names)
F = "`" * 3

readme = f"""---
license: apache-2.0
language: en
base_model: Qwen/Qwen3-TTS-12Hz-0.6B-Base
pipeline_tag: text-to-speech
---
# Qwen3-TTS 0.6B: {len(names)}-speaker English fine-tune

One model that speaks in {len(names)} different voices. Pick a voice by its speaker name.

## 1. Data

[LibriTTS-R](https://www.openslr.org/141/) `dev-clean` (English read speech, CC BY 4.0, Koizumi et al.).
The {len(names)} speakers with the most clips were selected.

| Speaker | Clips | Minutes |
|---|---|---|
{data_rows}

Total: {total} clips, split into {total - val} for training and {val} for validation.

## 2. Preparation

1. Each clip is paired with its normalized transcript and speaker name.
2. Clips shorter than 1 s or longer than 20 s are dropped.
3. Audio is converted to codes with the Qwen3-TTS 12 Hz speech tokenizer.
4. Each speaker's voice embedding starts as the average of up to 10 of their clips.

## 3. Training

| Setting | Value |
|---|---|
| Base model | Qwen/Qwen3-TTS-12Hz-0.6B-Base |
| Method | Fine-tuning the talker (text embeddings frozen) |
| Epochs | 3 |
| Batch size | 2, with gradient accumulation 8 |
| Learning rate | 1e-5, warmup and cosine decay |
| Optimizer | AdamW, weight decay 0.01 |
| GPU | NVIDIA A10G |

## 4. Results

Epochs are numbered from 0. This repository holds the epoch 2 checkpoint.

| Epoch | Train loss | Validation loss |
|---|---|---|
{loss_rows}

The voices were judged by listening and sounded good. No formal evaluation was done.

## 5. Listen to each speaker

The original and generated clips say different sentences, so compare the voice, not the words.
The generated sentence is: "Hello, this is my fine tuned voice."

{samples}

## 6. Usage

{F}bash
pip install -U qwen-tts soundfile
{F}

{F}python
import torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

tts = Qwen3TTSModel.from_pretrained("{REPO}",
                                    device_map="cuda:0", dtype=torch.bfloat16)
wavs, sr = tts.generate_custom_voice(text="How are you today?",
                                     speaker="{names[0]}", language="english")
sf.write("out.wav", wavs[0], sr)
{F}

Speaker names: {", ".join(f"`{n}`" for n in names)}

## Limitations

Small dataset: at most 200 clips per speaker. English only was trained.
Long or unusual text has not been tested.
"""
(out / "README.md").write_text(readme, encoding="utf-8")
print("wrote hub_multi/README.md")
