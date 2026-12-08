# Cohere Transcribe 2 Nano, measured on clean speech

Reproduces the Transcribe 2 Nano WER check: downloads the model weights, fetches 20 LibriSpeech test-clean clips, transcribes them, and scores WER with per-clip transcripts, plus word-timestamp, clean-vs-verbatim, and language-detection probes.

The code behind the Perceptron Papers paper [Cohere Transcribe 2 Nano, measured on clean speech](https://perceptronpapers.com/posts/cohere-transcribe-2-nano-measured-on-clean-speech), published here automatically when an editor approved the submission. What is in this repo is the validated tree from the submitted archive, not the raw archive: the exact files the desk's validation extracted, scanned and hashed.

- Article: https://perceptronpapers.com/posts/cohere-transcribe-2-nano-measured-on-clean-speech
- Runs on: Python 3.11+, CPU, about 2 GB RAM. Run in a Floo sandbox (large, 4 vCPU, 4 GiB) or on any Linux or macOS machine.
- Perceptron submission 0bf0ed74-dbe3-4156-9394-5c7504b24ebc (marker line: repo publishing checks for it, do not remove)

## Validation

Archive code.zip, sha256 eec3d6452240d850..., validated 2026-12-08T14:01:48.253Z. 10 files in the validated tree.

- extract: passed. 10 files extracted under the size and path guards; 0 entries excluded.
- secret scan: passed. No known secret patterns or secret-bearing filenames in the extracted files.
- structure: passed. No package.json at the archive root.
- build smoke: skipped. Submitted code is never executed in the web service. Install, build and run checks belong to a sandbox runner, which is not wired in yet.

## Run it

See the files at the root of this repo and the paper for how the code runs.
