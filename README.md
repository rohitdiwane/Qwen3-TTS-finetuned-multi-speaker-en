# Qwen3-TTS multi-speaker English fine-tuning

Fine-tunes `Qwen/Qwen3-TTS-12Hz-0.6B-Base` on 5 speakers from LibriTTS-R (CC BY 4.0).

Model and audio samples:
https://huggingface.co/rohitdiwane/Qwen3-TTS-12Hz-0.6B-Base-multi-en

## Setup

Needs an NVIDIA GPU (tested on an AWS A10G).

    sudo apt-get install -y sox libsox-dev
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu126
    pip install -r requirements.txt

## Data

    wget https://www.openslr.org/resources/141/dev_clean.tar.gz
    tar -xzf dev_clean.tar.gz
    python make_multi.py 5

## Train

    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    python qwen3tts_finetune_multi.py --data multi.jsonl --epochs 3 --batch_size 2 --accum 8

Checkpoints are saved in `output_multi/`.
