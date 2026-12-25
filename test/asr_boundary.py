#!/usr/bin/env python3
"""Boundary, empty-input, over-limit, cancellation, and health checks."""

import argparse
import io
import json
import pathlib
import socket
import tempfile
import time
import urllib.error
import urllib.parse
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


def multipart(fields, files):
    boundary = "----granitespeech-boundary"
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


def post(url, body, content_type, timeout=900):
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def transcribe(url, wav_path):
    fields = {"model": MODEL, "response_format": "json"}
    data = pathlib.Path(wav_path).read_bytes()
    body, content_type = multipart(
        fields, {"file": (pathlib.Path(wav_path).name, data, "audio/wav")})
    return post(url.rstrip("/") + "/v1/audio/transcriptions", body,
                content_type)


def model_status(url):
    with urllib.request.urlopen(url.rstrip("/") + "/v1/status",
                                timeout=30) as response:
        status = json.loads(response.read().decode("utf-8"))
    entry = next(item for item in status["data"] if item["id"] == MODEL)
    loom = entry["loom"]
    return loom["registration"], loom["parameters"]["primary"]["phase"], loom


def make_wav(path, frames, fill=b"\x00\x00"):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(fill * frames)


def send_and_disconnect(url, wav_path):
    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    data = pathlib.Path(wav_path).read_bytes()
    body, content_type = multipart(
        {"model": MODEL, "response_format": "json"},
        {"file": (pathlib.Path(wav_path).name, data, "audio/wav")})
    head = (
        "POST /v1/audio/transcriptions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: {content_type}\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    ).encode()
    sock = socket.create_connection((host, port), timeout=10)
    sock.sendall(head + body)
    sock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:18080")
    parser.add_argument("--short-wav",
                        default=default_fixture("bench_en_1s.wav"))
    parser.add_argument("--max-frames", type=int, default=480000)
    args = parser.parse_args()
    url = args.url

    reg, phase, _ = model_status(url)
    assert reg == "ready" and phase == "ready", (reg, phase)

    with tempfile.TemporaryDirectory() as directory:
        empty = pathlib.Path(directory) / "empty.wav"
        silence = pathlib.Path(directory) / "silence.wav"
        maximum = pathlib.Path(directory) / "max.wav"
        over = pathlib.Path(directory) / "over.wav"
        make_wav(empty, 0)
        make_wav(silence, 16000)
        make_wav(maximum, args.max_frames)
        make_wav(over, args.max_frames + 1)

        status, raw = transcribe(url, empty)
        assert status == 200, (status, raw[:300])
        assert json.loads(raw)["text"] == "", raw
        print("PASS empty recording")

        status, raw = transcribe(url, silence)
        assert status == 200, (status, raw[:300])
        assert json.loads(raw)["text"] == "", raw
        print("PASS 1 s silence/nospeech")

        status, raw = transcribe(url, maximum)
        assert status == 200, (status, raw[:300])
        result = json.loads(raw)
        assert result["timings"]["input_frames"] == args.max_frames, result
        print(f"PASS maximum length ({args.max_frames} frames)")

        status, raw = transcribe(url, over)
        assert status == 400, (status, raw[:300])
        error = json.loads(raw)
        assert "error" in error, error
        reg, phase, _ = model_status(url)
        assert reg == "ready" and phase == "ready", (reg, phase)
        print("PASS over-limit rejected and model remains ready")

        send_and_disconnect(url, args.short_wav)
        time.sleep(0.5)
        reg, phase, _ = model_status(url)
        assert reg == "ready" and phase == "ready", (reg, phase)
        status, raw = transcribe(url, args.short_wav)
        assert status == 200, (status, raw[:300])
        assert json.loads(raw)["text"] == SHORT_EXPECTED, raw[:300]
        print("PASS disconnected client and post-cancel health/transcript")

    print("all Granite Speech boundary checks passed")


if __name__ == "__main__":
    main()
