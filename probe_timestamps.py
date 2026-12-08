"""Word-timestamp probe for Transcribe 2 Nano (rerun: torchaudio was missing).

Transcribes clip 0 with return_alignment_logits=True and aligns word
timestamps. Writes /work/results/timestamps.json.
"""
import json
import time

import torch

torch.set_num_threads(4)

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, dtype=torch.float32)
model.eval()
print(f"model loaded in {round(time.time() - t0, 1)}s", flush=True)

manifest = json.load(open("/work/data/manifest.json"))
c = manifest["clips"][0]
inputs = processor.apply_transcription_request(c["file"], language="en").to(
    model.device, dtype=model.dtype
)
with torch.inference_mode():
    outputs = model.generate(**inputs, return_alignment_logits=True)
transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)
ts = processor.align_word_timestamps(
    transcripts,
    outputs.alignment_logits,
    inputs["attention_mask"],
    language="en",
    audio_chunk_index=inputs["audio_chunk_index"],
)
chunks = ts[0]["chunks"]
monotonic = all(
    chunks[i]["timestamp"][0] >= chunks[i - 1]["timestamp"][1] - 0.05
    for i in range(1, len(chunks))
)
within_audio = all(0 <= t <= c["seconds"] + 0.1 for ch in chunks for t in ch["timestamp"])
out = {
    "clip": 0,
    "clip_seconds": c["seconds"],
    "transcript": transcripts[0],
    "words": len(chunks),
    "ref_word_count": len(c["ref"].split()),
    "first_words": chunks[:6],
    "last_word": chunks[-1] if chunks else None,
    "monotonic_within_50ms": monotonic,
    "all_timestamps_within_audio": within_audio,
    "unaligned_words": ts[0].get("unaligned_words", []),
}
print(json.dumps(out, indent=2), flush=True)
json.dump(out, open("/work/results/timestamps.json", "w"), indent=2)
print("wrote /work/results/timestamps.json", flush=True)
