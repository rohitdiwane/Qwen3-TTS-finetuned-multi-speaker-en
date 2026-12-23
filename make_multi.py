"""LibriTTS-R dev-clean -> multi.jsonl with the speakers that have the most clips."""
import json, sys
from pathlib import Path

root = Path("LibriTTS_R/dev-clean")
n_speakers = int(sys.argv[1]) if len(sys.argv) > 1 else 5
speakers = {d.name: sorted(d.rglob("*.wav")) for d in root.iterdir() if d.is_dir()}
top = sorted(speakers, key=lambda k: -len(speakers[k]))[:n_speakers]
with open("multi.jsonl", "w", encoding="utf-8") as out:
    for spk in top:
        for wav in speakers[spk][:200]:
            text = wav.with_suffix(".normalized.txt")
            if text.exists():
                item = {"audio": str(wav), "text": text.read_text(encoding="utf-8").strip(), "speaker": f"spk{spk}"}
                out.write(json.dumps(item) + "\n")
    print("speakers:", ", ".join(f"spk{s} ({min(len(speakers[s]), 200)})" for s in top))
