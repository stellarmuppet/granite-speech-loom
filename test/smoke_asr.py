#!/usr/bin/env python3
"""Stdlib-only smoke test for the Granite Speech 5.0 470M TurboCTC server.

Checks the model catalog/status, tokenizer detokenization oracle, English
transcription (short quip + longer fixture), text response formatting,
language-hint validation, prompt rejection, and silence/nospeech behavior.

The speech fixtures are documented local files (not committed):
  scratch/audio/bench_en_1s.wav - 1.0 s English quip ("Mm-hmm.")
  scratch/audio/asr_en.wav      - 15.05 s English utterance
Override them with --short-wav / --en-wav.
"""

import argparse
import io
import json
import pathlib
import sys
import tempfile
import urllib.error
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent


def default_fixture(name):
    for base in (ROOT, ROOT.parent.parent):
        candidate = base / "scratch" / "audio" / name
        if candidate.exists():
            return str(candidate)
    return str(ROOT / "scratch" / "audio" / name)


MODEL = "ibm-granite/granite-speech-5.0-470m-turboctc"
SHORT_EXPECTED = "Mm-hmm."
EN_REFERENCE = (
    "Hmm. Oh yeah, yeah. He wasn't even that big when I started listening "
    "to him, but and his solo music didn't do overly well. But he did very "
    "well when he started writing for other people."
)
EN_PHRASES = ("started listening to him", "writing for other people")


def multipart(fields, files):
    boundary = "----granitespeech-smoke-boundary"
    out = io.BytesIO()
    for name, value in fields.items():
        out.write(f"--{boundary}\r\n".encode())
        out.write(
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        out.write(str(value).encode("utf-8"))
        out.write(b"\r\n")
    for name, (filename, data, content_type) in files.items():
        out.write(f"--{boundary}\r\n".encode())
        out.write(
            f'Content-Disposition: form-data; name="{name}"; '
            f'filename="{filename}"\r\n'.encode())
        out.write(f"Content-Type: {content_type}\r\n\r\n".encode())
        out.write(data)
        out.write(b"\r\n")
    out.write(f"--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def post(url, body, content_type):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def post_json(url, value):
    body = json.dumps(value).encode("utf-8")
    status, raw = post(url, body, "application/json")
    return status, json.loads(raw.decode("utf-8"))


def transcribe(url, wav_path, fields_extra=None, response_format="json"):
    fields = {"model": MODEL, "response_format": response_format}
    if fields_extra:
        fields.update(fields_extra)
    data = pathlib.Path(wav_path).read_bytes()
    body, content_type = multipart(
        fields, {"file": (pathlib.Path(wav_path).name, data, "audio/wav")})
    status, raw = post(url + "/v1/audio/transcriptions", body, content_type)
    return status, raw


def get_json(url):
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def normalize_words(text):
    tokens = []
    for word in text.lower().split():
        cleaned = "".join(ch for ch in word if ch.isalnum() or ord(ch) > 127)
        if cleaned:
            tokens.append(cleaned)
    return tokens


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, left in enumerate(a, 1):
        current = [i]
        for j, right in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (left != right),
            ))
        previous = current
    return previous[-1]


def wer(reference, hypothesis):
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def make_silence_wav(path, frames):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * frames)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--short-wav", default=default_fixture("bench_en_1s.wav"))
    parser.add_argument("--en-wav", default=default_fixture("asr_en.wav"))
    args = parser.parse_args()
    url = args.url.rstrip("/")

    status = get_json(url + "/v1/status")
    entry = next(item for item in status["data"] if item["id"] == MODEL)
    loom = entry["loom"]
    assert loom["registration"] == "ready", loom
    assert loom["parameters"]["primary"]["phase"] == "ready", loom
    assert loom["kind"] == "recognition", loom
    assert loom["endpoint"] == "/v1/audio/transcriptions", loom
    print("PASS status/model metadata")

    # Tokenizer asset decode oracle: reference frame-collapsed token sequence
    # for "Mm-hmm." must decode byte-exactly.
    status, answer = post_json(
        url + "/detokenize",
        {"tokens": [13414, 945, 986, 7376, 945, 952]})
    assert status == 200, (status, answer)
    assert answer["content"] == "Mm-hmm.", answer
    print("PASS tokenizer detokenize oracle")

    status, raw = transcribe(url, args.short_wav, {"language": "English"}, "json")
    assert status == 200, (status, raw[:300])
    result = json.loads(raw)
    assert result["text"] == SHORT_EXPECTED, result["text"]
    assert result["timings"]["sample_rate"] == 16000
    print("PASS short English JSON transcription (language hint accepted)")

    status, raw = transcribe(url, args.short_wav, None, "text")
    assert status == 200, (status, raw[:300])
    assert raw.decode("utf-8").strip() == SHORT_EXPECTED, raw
    print("PASS text response formatting")

    status, raw = transcribe(url, args.en_wav, None, "json")
    assert status == 200, (status, raw[:300])
    text = json.loads(raw)["text"]
    score = wer(EN_REFERENCE, text)
    assert score <= 0.2, (score, text)
    for phrase in EN_PHRASES:
        assert phrase in text, (phrase, text)
    print(f"PASS English transcription (WER {score:.4f} vs ground truth)")

    with tempfile.TemporaryDirectory() as directory:
        silence = pathlib.Path(directory) / "silence.wav"
        make_silence_wav(silence, 16000)
        status, raw = transcribe(url, silence, None, "json")
        assert status == 200, (status, raw[:300])
        assert json.loads(raw)["text"] == "", raw
    print("PASS silence produces empty transcript (nospeech/blank collapsed)")

    status, raw = transcribe(url, args.short_wav, {"language": "Chinese"}, "json")
    assert status == 400, (status, raw[:300])
    error = json.loads(raw)
    assert "error" in error, error
    status = get_json(url + "/v1/status")
    entry = next(item for item in status["data"] if item["id"] == MODEL)
    assert entry["loom"]["registration"] == "ready"
    print("PASS unsupported language rejected without harming the model")

    status, raw = transcribe(url, args.short_wav, {"prompt": "test"}, "json")
    assert status == 400, (status, raw[:300])
    assert "error" in json.loads(raw), raw[:300]
    status = get_json(url + "/v1/status")
    entry = next(item for item in status["data"] if item["id"] == MODEL)
    assert entry["loom"]["registration"] == "ready"
    print("PASS prompt rejected without harming the model")

    print("all Granite Speech smoke checks passed")


if __name__ == "__main__":
    main()
