"""Transcribe 2 Nano check: 20 LibriSpeech test-clean clips + feature probes.

Runs CohereLabs/cohere-transcribe-2.0-nano (450M, Apache 2.0) with
transformers on CPU in a floo sandbox. Measures WER against the LibriSpeech
reference transcripts (normalization: lowercase, strip punctuation), records
per-clip timings, and probes word timestamps, clean vs verbatim mode, and
automatic language detection on a Spanish clip.

Writes /work/results/results.json and /work/results/results.md.
"""
import json
import os
import time

import torch

torch.set_num_threads(4)

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
MANIFEST = "/work/data/manifest.json"
OUTDIR = "/work/results"
os.makedirs(OUTDIR, exist_ok=True)

from jiwer import wer
from jiwer import transforms as jiwer_t
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

NORMALIZE = jiwer_t.Compose(
    [
        jiwer_t.ToLowerCase(),
        jiwer_t.RemovePunctuation(),
        jiwer_t.RemoveMultipleSpaces(),
        jiwer_t.Strip(),
        jiwer_t.ReduceToListOfListOfWords(),
    ]
)


def wer_of(ref, hyp):
    return wer(ref, hyp, reference_transform=NORMALIZE, hypothesis_transform=NORMALIZE)


t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, dtype=torch.float32)
model.eval()
load_s = round(time.time() - t0, 1)
print(f"model loaded in {load_s}s", flush=True)

manifest = json.load(open(MANIFEST))
clips = manifest["clips"]

results = {"model": MODEL_ID, "load_seconds": load_s, "source": manifest["source"], "clips": []}
total_audio = 0.0
total_infer = 0.0
refs_all, hyps_all = [], []

for c in clips:
    t1 = time.time()
    inputs = processor.apply_transcription_request(c["file"], language="en").to(
        model.device, dtype=model.dtype
    )
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    hyp = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
    infer_s = round(time.time() - t1, 2)
    w = wer_of(c["ref"], hyp)
    total_audio += c["seconds"]
    total_infer += infer_s
    refs_all.append(c["ref"])
    hyps_all.append(hyp)
    results["clips"].append(
        {
            "id": c["id"],
            "seconds": c["seconds"],
            "infer_seconds": infer_s,
            "rtfx": round(c["seconds"] / infer_s, 2) if infer_s else None,
            "wer": round(w, 4),
            "ref": c["ref"],
            "hyp": hyp,
        }
    )
    print(f"clip {c['id']:02d} {c['seconds']:>5}s infer {infer_s:>6}s WER {w:.3f} :: {hyp[:100]}", flush=True)

overall_wer = wer_of(" ".join(refs_all), " ".join(hyps_all))
mean_wer = sum(r["wer"] for r in results["clips"]) / len(results["clips"])
results["overall_wer_concat"] = round(overall_wer, 4)
results["mean_per_clip_wer"] = round(mean_wer, 4)
results["total_audio_seconds"] = round(total_audio, 1)
results["total_infer_seconds"] = round(total_infer, 1)
results["overall_rtfx_cpu"] = round(total_audio / total_infer, 2)
print(f"OVERALL concatenated WER {overall_wer:.4f} mean per-clip {mean_wer:.4f}", flush=True)
print(f"total audio {total_audio:.1f}s infer {total_infer:.1f}s RTFx {total_audio / total_infer:.2f} (CPU, 4 vCPU)", flush=True)

# --- Probe 1: word timestamps on clip 0 ---
p1 = {}
try:
    c = clips[0]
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
    p1 = {
        "clip": 0,
        "words": len(chunks),
        "first_words": chunks[:5],
        "last_word": chunks[-1] if chunks else None,
        "monotonic_within_50ms": monotonic,
        "unaligned_words": ts[0].get("unaligned_words", []),
    }
    print("TIMESTAMPS", json.dumps(p1, indent=2), flush=True)
except Exception as e:
    p1 = {"error": repr(e)}
    print("TIMESTAMPS failed:", repr(e), flush=True)
results["probe_word_timestamps"] = p1

# --- Probe 2: clean vs verbatim on the model card's filler-heavy example ---
p2 = {}
try:
    url = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/bcn_weather.mp3"
    outs = {}
    for mode in ("verbatim", "clean"):
        inputs = processor.apply_transcription_request(url, language="en", transcript_mode=mode)
        with torch.inference_mode():
            outputs = model.generate(**inputs.to(model.device, dtype=model.dtype))
        outs[mode] = processor.decode(outputs, skip_special_tokens=True)[0]
    p2 = outs
    print("CLEAN VS VERBATIM", json.dumps(p2, indent=2), flush=True)
except Exception as e:
    p2 = {"error": repr(e)}
    print("CLEAN VS VERBATIM failed:", repr(e), flush=True)
results["probe_clean_verbatim"] = p2

# --- Probe 3: language auto-detection on a Spanish clip ---
p3 = {}
try:
    url = "https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/resolve/main/fleur_es_sample.wav"
    inputs = processor.apply_transcription_request(url, language=None).to(
        model.device, dtype=model.dtype
    )
    with torch.inference_mode():
        outputs = model.generate(**inputs)
    p3 = {"hyp": processor.decode(outputs, skip_special_tokens=True)[0]}
    print("LANG DETECT", json.dumps(p3), flush=True)
except Exception as e:
    p3 = {"error": repr(e)}
    print("LANG DETECT failed:", repr(e), flush=True)
results["probe_lang_detect"] = p3

json.dump(results, open(f"{OUTDIR}/results.json", "w"), indent=2)

with open(f"{OUTDIR}/results.md", "w") as f:
    f.write("# Cohere Transcribe 2 Nano: independent WER check\n\n")
    f.write(f"Model: {MODEL_ID} (450M params, Apache 2.0)\n\n")
    f.write(f"Test set: {manifest['source']}, 20 clips, {results['total_audio_seconds']}s audio\n\n")
    f.write(f"WER normalization: lowercase, strip punctuation (jiwer)\n\n")
    f.write(f"- Concatenated WER: {results['overall_wer_concat']:.2%}\n")
    f.write(f"- Mean per-clip WER: {results['mean_per_clip_wer']:.2%}\n")
    f.write(f"- Cohere's claim (vendor): Nano 5.22% on the 7 public English sets of the Open ASR Leaderboard\n")
    f.write(f"- CPU speed: {results['overall_rtfx_cpu']}x real time on 4 vCPU (NOT comparable to Cohere's H100 vLLM figures)\n\n")
    f.write("## Per-clip\n\n")
    for r in results["clips"]:
        f.write(f"### clip {r['id']} ({r['seconds']}s, WER {r['wer']:.2%})\n\n")
        f.write(f"REF: {r['ref']}\n\nHYP: {r['hyp']}\n\n")
    f.write("## Probes\n\n")
    f.write(json.dumps({k: v for k, v in results.items() if k.startswith("probe")}, indent=2))
    f.write("\n")

print("wrote", f"{OUTDIR}/results.json", f"{OUTDIR}/results.md", flush=True)
