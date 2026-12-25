#!/usr/bin/env python3
"""Stdlib-only WER/TTFS/RTF benchmark for the Granite Speech recognition server.

Runs each manifest case once cold and then --warm-repeats times at concurrency
1. Reports client wall latency, server timings, WER against the manifest
reference text, and per-bucket p50/p95 latency.
"""

import argparse
import io
import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.request
import wave

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "ibm-granite/granite-speech-5.0-470m-turboctc"


def multipart(fields, files):
    boundary = "----granite-speech-bench"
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


def transcribe(url, case, wav_path):
    fields = {"model": MODEL, "response_format": "json"}
    if case.get("language"):
        fields["language"] = case["language"]
    data = wav_path.read_bytes()
    body, content_type = multipart(
        fields, {"file": (wav_path.name, data, "audio/wav")})
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        raw = error.read()
        status = error.code
    elapsed = time.perf_counter() - started
    if status != 200:
        raise RuntimeError(f"{case['name']} HTTP {status}: {raw[:300]!r}")
    return elapsed, json.loads(raw.decode("utf-8"))


def is_cjk(text):
    return any("\u3400" <= ch <= "\u9fff" for ch in text)


def normalize_tokens(text):
    if is_cjk(text):
        return [ch for ch in text.lower() if ch.isalnum() and not ch.isspace()]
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
    ref = normalize_tokens(reference)
    hyp = normalize_tokens(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return 0.0
    rank = max(1, math.ceil(fraction * len(ordered)))
    return ordered[rank - 1]


def summarize(values):
    if not values:
        return {"count": 0}
    return {
        "count": len(values),
        "min": min(values),
        "median": percentile(values, 0.5),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "mean": sum(values) / len(values),
        "max": max(values),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--manifest", default=str(ROOT / "test/bench_cases.json"))
    parser.add_argument("--warm-repeats", type=int, default=5)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    manifest = json.loads(pathlib.Path(args.manifest).read_text())
    url = args.url.rstrip("/")

    results = []
    for case in manifest["cases"]:
        wav_path = pathlib.Path(case["wav"])
        if not wav_path.is_absolute():
            candidates = [
                ROOT / wav_path,
                ROOT.parent.parent / wav_path,
            ]
            wav_path = next((path for path in candidates if path.exists()),
                            candidates[0])
        if not wav_path.exists():
            raise SystemExit(
                f"missing local bench fixture {wav_path}; create the documented "
                "fixtures under scratch/audio or edit --manifest")
        with wave.open(str(wav_path), "rb") as wav:
            duration = wav.getnframes() / float(wav.getframerate())

        cold_elapsed, cold_result = transcribe(url, case, wav_path)
        cold_text = cold_result["text"]
        warm_elapsed = []
        warm_server = []
        warm_text = cold_text
        for _ in range(args.warm_repeats):
            elapsed, result = transcribe(url, case, wav_path)
            warm_elapsed.append(elapsed * 1000.0)
            warm_server.append(float(result["timings"]["service_ms"]))
            warm_text = result["text"]
        score = wer(case["reference"], warm_text)
        record = {
            "name": case["name"],
            "audio_seconds": duration,
            "language": case.get("language", ""),
            "cold_wall_ms": cold_elapsed * 1000.0,
            "cold_server_ms": cold_result["timings"]["service_ms"],
            "cold_rtf": cold_elapsed / duration,
            "warm_ttfs_ms": summarize(warm_elapsed),
            "warm_ttfs_rtf": summarize([v / 1000.0 / duration for v in warm_elapsed]),
            "warm_server_ms": summarize(warm_server),
            "wer": score,
            "text": warm_text,
            "reference": case["reference"],
        }
        results.append(record)
        print(
            f"{case['name']}: audio={duration:.3f}s cold={cold_elapsed:.3f}s "
            f"warm_p50={record['warm_ttfs_ms']['p50']:.1f}ms "
            f"warm_p95={record['warm_ttfs_ms']['p95']:.1f}ms "
            f"rtf={record['warm_ttfs_rtf']['p50']:.3f} WER={score:.4f}",
            file=sys.stderr,
        )

    average_wer = (
        sum(item["wer"] * len(normalize_tokens(item["reference"])) for item in results)
        / max(1, sum(len(normalize_tokens(item["reference"])) for item in results))
    )
    output = {
        "url": args.url,
        "warm_repeats": args.warm_repeats,
        "weighted_wer": average_wer,
        "cases": results,
    }
    encoded = json.dumps(output, ensure_ascii=False, indent=2)
    if args.json_out:
        pathlib.Path(args.json_out).write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
