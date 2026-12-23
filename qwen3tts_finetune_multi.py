"""Multi-speaker English fine-tune for Qwen3-TTS-12Hz-0.6B-Base.

  python qwen3tts_finetune_multi.py --data multi.jsonl

multi.jsonl, one clip per line:
  {"audio": "a/1.wav", "text": "Exact transcript.", "speaker": "alice"}
No reference files needed: each speaker's voice is initialised from their own clips.
"""
import argparse, gc, json, math, random, shutil
from pathlib import Path

import librosa
import torch
import torch.nn.functional as F

FIRST_ID = 3000  # speakers get rows 3000, 3001, ... of the codec embedding (max 72)


def frame_embeds(talker, codes):
    """codes (T,16) -> (T,H): sum of the 16 codebook embeddings of each frame."""
    out = talker.get_input_embeddings()(codes[:, 0])
    for i, emb in enumerate(talker.code_predictor.get_input_embeddings()):
        out = out + emb(codes[:, i + 1])
    return out


def build_inputs(model, ids, codes, spk_id, language):
    """Same layout that generate_custom_voice() uses at inference.

    ids: (L,) tokens of '<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n'
    codes: (T,16). spk_id: the speaker's row. Returns inputs (S,H) and the position that predicts frame 0.
    """
    talker, cfg, tc = model.talker, model.config, model.config.talker_config
    dev = codes.device

    def codec(*i):
        return talker.get_input_embeddings()(torch.tensor(i, device=dev))

    def text(i):
        return talker.text_projection(talker.get_text_embeddings()(i.unsqueeze(0)))[0]

    bos, eos, pad = text(torch.tensor(
        [cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id], device=dev)).split(1)

    if language.lower() == "auto":
        tags = [tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id]
    else:
        tags = [tc.codec_think_id, tc.codec_think_bos_id,
                tc.codec_language_id[language.lower()], tc.codec_think_eos_id]
    prompt = codec(*tags, spk_id, tc.codec_pad_id)          # language tag, speaker, pad

    role = text(ids[:3])
    head = torch.cat([pad.expand(len(prompt) - 1, -1), bos]) + prompt
    words = torch.cat([text(ids[3:-5]), eos])
    words = words + codec(*([tc.codec_pad_id] * len(words)))
    start = pad + codec(tc.codec_bos_id)
    speech = frame_embeds(talker, codes) + pad
    inputs = torch.cat([role, head, words, start, speech])
    return inputs, len(role) + len(head) + len(words)


def compute_loss(model, batch, language):
    """batch: list of (ids, codes, spk_id). Returns talker loss + 0.3 * sub-talker loss.

    Cross-entropy is computed here directly: the Hugging Face loss helper shifts
    labels internally, which is wrong for labels that are already aligned.
    """
    talker, tc = model.talker, model.config.talker_config
    built = [build_inputs(model, ids, codes, spk, language) for ids, codes, spk in batch]
    inputs = torch.nn.utils.rnn.pad_sequence([b[0] for b in built], batch_first=True)
    mask = torch.zeros(inputs.shape[:2], dtype=torch.long, device=inputs.device)
    for n, (x, _) in enumerate(built):
        mask[n, : len(x)] = 1

    hidden = talker.model(inputs_embeds=inputs, attention_mask=mask,
                          use_cache=False).last_hidden_state

    states, targets, c0_labels = [], [], []
    for n, ((_, start), (_, codes, _)) in enumerate(zip(built, batch)):
        # positions start .. start+T predict frames 0 .. T-1 and then end-of-speech
        h = hidden[n, start : start + len(codes) + 1]
        states.append(h)
        eos = codes.new_tensor([tc.codec_eos_token_id])
        c0_labels.append(torch.cat([codes[:, 0], eos]))
        targets.append(codes)
    main = F.cross_entropy(talker.codec_head(torch.cat(states)).float(), torch.cat(c0_labels))

    # Sub-talker: hidden state from BEFORE the frame, then c0..c14, predicts c1..c15.
    h = torch.cat([s[:-1] for s in states])
    codes = torch.cat(targets)
    logits, _ = talker.forward_sub_talker_finetune(codes, h)
    sub = F.cross_entropy(logits.float().flatten(0, 1), codes[:, 1:].flatten())
    return main + 0.3 * sub


def save_checkpoint(model, base_dir, out_dir, spk_ids):
    """Write a CustomVoice-style folder that Qwen3TTSModel can load."""
    from safetensors.torch import save_file

    out_dir = Path(out_dir)
    shutil.copytree(base_dir, out_dir, dirs_exist_ok=True,
                    ignore=lambda d, names: [n for n in names if n == ".cache" or (
                        Path(d) == Path(base_dir) and n.startswith("model") and ".safetensors" in n)])
    state = {k: v.detach().cpu().to(torch.bfloat16).contiguous().clone() for k, v in model.state_dict().items()
             if not k.startswith("speaker_encoder.")}
    save_file(state, out_dir / "model.safetensors", metadata={"format": "pt"})
    cfg = json.loads((Path(base_dir) / "config.json").read_text())
    cfg["tts_model_type"] = "custom_voice"
    cfg["talker_config"]["spk_id"] = spk_ids
    cfg["talker_config"]["spk_is_dialect"] = {k: False for k in spk_ids}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="output_multi")
    p.add_argument("--text", default="Hello, this is my fine tuned voice.")
    p.add_argument("--base", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    p.add_argument("--language", default="english")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    a = p.parse_args()

    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel

    random.seed(0)
    torch.manual_seed(0)
    base_dir = a.base if Path(a.base).is_dir() else snapshot_download(a.base)
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    tts = Qwen3TTSModel.from_pretrained(base_dir, device_map=dev, dtype=torch.float32,
                                        attn_implementation="sdpa")
    model = tts.model

    # 1. Audio -> codec codes
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8") if l.strip()]
    names = sorted({r["speaker"].lower() for r in rows})
    assert len(names) <= 72, "at most 72 speakers"
    spk_ids = {name: FIRST_ID + i for i, name in enumerate(names)}
    by_spk, voices, skipped = {n: [] for n in names}, {n: [] for n in names}, 0
    for r in rows:
        name = r["speaker"].lower()
        wav, _ = librosa.load(r["audio"], sr=24000, mono=True)
        if not 1.0 <= len(wav) / 24000 <= 20.0:
            skipped += 1
            continue
        codes = model.speech_tokenizer.encode(wav, sr=24000).audio_codes[0].long().cpu()
        text = f"<|im_start|>assistant\n{r['text'].strip()}<|im_end|>\n<|im_start|>assistant\n"
        ids = tts.processor(text=text, return_tensors="pt", padding=True)["input_ids"][0]
        by_spk[name].append((ids, codes, spk_ids[name]))
        if len(voices[name]) < 10 and len(wav) >= 3 * 24000:
            voices[name].append(model.extract_speaker_embedding(audio=wav, sr=24000).reshape(-1).float())

    # hold out validation clips from every speaker
    train, val = [], []
    for name in names:
        clips = by_spk[name]
        print(f"{name}: {len(clips)} clips")
        assert len(clips) >= 10 and voices[name], f"{name}: need 10+ clips, some 3 s or longer"
        random.shuffle(clips)
        n_val = max(2, len(clips) // 20)
        val += clips[:n_val]
        train += clips[n_val:]
    print(f"{skipped} clips skipped (outside 1-20 s)")

    # 2. Start each speaker's row from the average voice of their clips
    with torch.no_grad():
        for name in names:
            model.talker.get_input_embeddings().weight[spk_ids[name]] = torch.stack(voices[name]).mean(0)

    # 3. Train the talker
    model.requires_grad_(False)
    model.talker.requires_grad_(True)
    model.talker.get_text_embeddings().weight.requires_grad_(False)  # large, saves GPU memory
    params = [q for q in model.talker.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, fused=torch.cuda.is_available())
    steps_per_epoch = math.ceil(math.ceil(len(train) / a.batch_size) / a.accum)
    total = steps_per_epoch * a.epochs
    warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    def loss_of(items):
        items = [(i.to(dev), c.to(dev), k) for i, c, k in items]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            return compute_loss(model, items, a.language)

    for epoch in range(a.epochs):
        model.talker.train()
        random.shuffle(train)
        batches = [train[i : i + a.batch_size] for i in range(0, len(train), a.batch_size)]
        running = 0.0
        for g in range(0, len(batches), a.accum):
            group = batches[g : g + a.accum]
            for b in group:
                loss = loss_of(b)
                (loss / len(group)).backward()
                running += loss.item()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        model.talker.eval()
        with torch.no_grad():
            v = sum(loss_of([x]).item() for x in val) / len(val)
        out = Path(a.out) / f"checkpoint-epoch-{epoch}"
        save_checkpoint(model, base_dir, out, spk_ids)
        print(f"epoch {epoch}: train {running / len(batches):.3f}  val {v:.3f}  saved {out}")

    # 4. Free the training model, then speak with every voice from the last checkpoint
    del tts, model, opt, sched, params, loss_of
    gc.collect()
    torch.cuda.empty_cache()
    import soundfile as sf
    tts = Qwen3TTSModel.from_pretrained(str(out), device_map=dev, dtype=torch.bfloat16 if bf16 else torch.float32,
                                        attn_implementation="sdpa")
    for name in names:
        wavs, sr = tts.generate_custom_voice(text=a.text, speaker=name, language=a.language)
        sf.write(f"out_{name}.wav", wavs[0], sr)
        print(f"wrote out_{name}.wav")

if __name__ == "__main__":
    main()
