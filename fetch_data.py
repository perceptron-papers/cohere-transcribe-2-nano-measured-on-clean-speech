"""Fetch 20 LibriSpeech test-clean utterances (streamed) for the Transcribe 2 Nano check.

Writes /work/data/clip_XX.wav + /work/data/manifest.json with reference texts.
Fallback: if the datasets stream fails, download test-clean.tar.gz from OpenSLR
and take the first 20 utterances from its .trans.txt files.
"""
import json
import os
import sys
import tarfile
import urllib.request

OUT = "/work/data"
N = 20
os.makedirs(OUT, exist_ok=True)


def save_wav(path, array, sr):
    import soundfile as sf
    sf.write(path, array, sr)


def via_datasets():
    from datasets import load_dataset

    ds = load_dataset("librispeech_asr", "clean", split="test", streaming=True)
    rows = []
    for i, r in enumerate(ds):
        if i >= N:
            break
        audio = r["audio"]["array"]
        sr = r["audio"]["sampling_rate"]
        path = f"{OUT}/clip_{i:02d}.wav"
        save_wav(path, audio, sr)
        rows.append(
            {
                "id": i,
                "file": path,
                "ref": r["text"],
                "sr": sr,
                "seconds": round(len(audio) / sr, 2),
            }
        )
    return rows


def via_openslr():
    import subprocess

    tar = f"{OUT}/test-clean.tar.gz"
    urllib.request.urlretrieve(
        "https://www.openslr.org/resources/12/test-clean.tar.gz", tar
    )
    with tarfile.open(tar) as tf:
        tf.extractall(OUT)
    base = f"{OUT}/LibriSpeech/test-clean"
    rows = []
    for root, _dirs, files in os.walk(base):
        for f in sorted(files):
            if not f.endswith(".trans.txt"):
                continue
            with open(os.path.join(root, f)) as fh:
                for line in fh:
                    utt, text = line.strip().split(" ", 1)
                    wav = os.path.join(root, utt + ".flac")
                    if not os.path.exists(wav):
                        continue
                    rows.append({"utt": utt, "flac": wav, "ref": text})
                    if len(rows) >= N:
                        break
            if len(rows) >= N:
                break
        if len(rows) >= N:
            break
    out = []
    for i, r in enumerate(rows):
        import soundfile as sf

        audio, sr = sf.read(r["flac"])
        path = f"{OUT}/clip_{i:02d}.wav"
        sf.write(path, audio, sr)
        out.append(
            {
                "id": i,
                "file": path,
                "ref": r["ref"],
                "sr": sr,
                "seconds": round(len(audio) / sr, 2),
            }
        )
    return out


try:
    rows = via_datasets()
    source = "librispeech_asr clean/test via datasets streaming"
except Exception as e:
    print("datasets streaming failed:", repr(e), flush=True)
    rows = via_openslr()
    source = "LibriSpeech test-clean tar from openslr.org/resources/12"

json.dump(
    {"source": source, "clips": rows},
    open(f"{OUT}/manifest.json", "w"),
    indent=2,
)
total_s = round(sum(r["seconds"] for r in rows), 1)
print(f"source: {source}")
print(f"clips: {len(rows)}, total audio: {total_s}s")
for r in rows:
    print(r["id"], r["seconds"], r["ref"][:80])
