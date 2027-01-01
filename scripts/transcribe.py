#!/usr/bin/env python3
"""Local CPU transcription for long Chinese podcasts. Requires FFmpeg, NumPy and one ASR engine."""

import argparse
import contextlib
import fcntl
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

RATE = 16000
MODEL = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
GITHUB = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
HF = (
    "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/"
    "resolve/2365baeacb507f821a0c8120fcee3d484dba7a07/"
)
VAD_MIRROR = (
    "https://huggingface.co/daxpatel235/silero-vad/"
    "resolve/9fb702e5ee31d8950ad223300c05a9137f0d461c/silero_vad.onnx"
)
ARCHIVE_SHA = "7d1efa2138a65b0b488df37f8b89e3d91a60676e416f515b952358d83dfd347e"
FILES = {
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
    "silero_vad.onnx": "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def download(url, target, expected):
    print(
        "Downloading",
        target.name,
        "from",
        url.split("/")[2],
        file=sys.stderr,
        flush=True,
    )
    with urllib.request.urlopen(url, timeout=30) as source, target.open("wb") as output:
        shutil.copyfileobj(source, output, 1024 * 1024)
    if digest(target) != expected:
        raise OSError(f"Checksum mismatch for {target.name}")


def sense_files(directory, offline):
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    root = directory or cache / "podcast-transcript" / MODEL
    missing = []
    for name, expected in FILES.items():
        if not (root / name).is_file():
            missing.append(name)
        elif digest(root / name) != expected:
            raise ValueError(f"Invalid model file: {root / name}. Use a clean model directory.")
    if not missing:
        return root
    if offline:
        raise ValueError(f"Offline model incomplete in {root}: {', '.join(missing)}")
    root.mkdir(parents=True, exist_ok=True)
    # Validate in a private staging directory. Never extract paths from a remote tarball.
    with tempfile.TemporaryDirectory(dir=root) as temp:
        tmp = Path(temp)
        if "silero_vad.onnx" in missing:
            name = "silero_vad.onnx"
            try:
                download(GITHUB + name, tmp / name, FILES[name])
            except (OSError, http.client.HTTPException):
                download(VAD_MIRROR, tmp / name, FILES[name])
            (tmp / name).replace(root / name)
            missing.remove(name)
        if not missing:
            return root
        try:
            for name in missing:
                download(HF + name, tmp / name, FILES[name])
        except (OSError, http.client.HTTPException):
            archive = tmp / (MODEL + ".tar.bz2")
            download(GITHUB + archive.name, archive, ARCHIVE_SHA)
            with tarfile.open(archive, "r|bz2") as tar:
                for member in tar:
                    name = Path(member.name).name
                    if member.isfile() and member.name == MODEL + "/" + name and name in missing:
                        with (
                            tar.extractfile(member) as source,
                            (tmp / name).open("wb") as out,
                        ):
                            shutil.copyfileobj(source, out)
        for name in missing:
            if digest(tmp / name) != FILES[name]:
                raise OSError(f"Invalid model file: {name}")
            (tmp / name).replace(root / name)
    return root


def cpu_threads():
    # Cloud sandboxes can expose all host CPUs but limit actual CPU time.
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    limit = min(4, count or 1)
    root = Path("/sys/fs/cgroup")
    try:
        quota, period = (root / "cpu.max").read_text().split()
        if quota != "max":
            limit = min(limit, int(quota) // int(period))
    except (OSError, ValueError, ZeroDivisionError):
        try:
            quota = int((root / "cpu/cpu.cfs_quota_us").read_text())
            if quota > 0:
                limit = min(limit, quota // int((root / "cpu/cpu.cfs_period_us").read_text()))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, limit)


def quiet_cut(samples, begin, end):
    """Centre of the quietest 180 ms window, measured in 20 ms steps."""
    frames = samples[begin:end]
    frames = frames[: len(frames) // 320 * 320].reshape(-1, 320)
    power = np.mean(frames * frames, axis=1)
    index = int(np.argmin(np.convolve(power, np.ones(9), mode="valid")))
    return begin + 320 * index + 1440


def blocks(stream, seconds):
    # One sample of lookahead distinguishes an exact length from an interrupted run.
    size = seconds * RATE * 2
    pending = b""
    while True:
        raw = pending + stream.read(size + 2 - len(pending))
        if not raw:
            return
        if len(raw) % 2:
            raise ValueError("Truncated PCM sample")
        audio = np.frombuffer(raw, dtype="<i2").astype(np.float32)
        audio *= 1 / 32768
        if len(raw) <= size:
            yield audio, True
            return
        cut = quiet_cut(audio, (seconds - 2) * RATE, seconds * RATE)
        pending = raw[cut * 2 :]
        yield audio[:cut], False


@contextlib.contextmanager
def decoder(path, seek=0):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-threads",
        "1",
        "-protocol_whitelist",
        "file,pipe",
        *(["-ss", f"{seek / RATE:.7f}"] if seek else []),
        "-i",
        str(path.resolve()),
        "-map",
        "0:a:0",
        "-ar",
        str(RATE),
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            yield process
        finally:
            # Stop our read-only decoder before closing the pipe on a planned pause.
            if process.poll() is None:
                process.kill()
                process.wait()


def anchor(audio):
    """One second of decoded audio identifies the boundary across lossy containers."""
    tail = (audio[-RATE:] * 32768).astype("<i2")
    if np.any(tail != tail[0]):  # A constant tail cannot validate a seek.
        return hashlib.sha256(tail).hexdigest()
    return None


@contextlib.contextmanager
def resume_decoder(path, offset, expected):
    if expected and offset >= 2 * RATE:
        # Give the decoder a second of preroll, then verify the final second byte for byte.
        with decoder(path, offset - 2 * RATE) as proc:
            prefix = proc.stdout.read(4 * RATE)
            if (
                len(prefix) == 4 * RATE
                and hashlib.sha256(prefix[2 * RATE :]).hexdigest() == expected
            ):
                yield proc
                return
        print("Imprecise seek, decoding from start without repeating ASR.", file=sys.stderr)
    with decoder(path) as proc:
        remaining = offset * 2
        while remaining:
            data = proc.stdout.read(min(remaining, 1024 * 1024))
            if not data:
                raise ValueError("Audio ended before the saved offset.")
            remaining -= len(data)
        yield proc


def has_speech(vad, piece):
    """Check a complete window, stopping as soon as speech is confirmed."""
    peak = float(np.max(np.abs(piece)))
    if not peak:
        return False
    if peak < 0.2:
        piece = piece * min(30, 0.2 / peak)  # Only boost the detector input.
    vad.reset()
    for pos in range(0, len(piece), 512):
        vad.accept_waveform(piece[pos : pos + 512])
        if vad.is_speech_detected():
            return True
    vad.flush()
    return not vad.empty()


def speech_ranges(vad, audio):
    # Do not excise quiet syllables or short turns inside a conversation.
    start = 0
    while start < len(audio):
        end = len(audio)
        if end - start > 26 * RATE:
            end = quiet_cut(audio, start + 14 * RATE, min(start + 26 * RATE, end - 2 * RATE))
        if has_speech(vad, audio[start:end]):
            yield start, end
        start = end


def timed_text(result, start, end):
    """Use CTC times to expose long intra-window gaps. Keep the recognizer's text."""
    if not any(c.isalnum() for c in result.text):
        return
    times = result.timestamps
    tokens = result.tokens
    indices = [i for i, token in enumerate(tokens) if any(c.isalnum() for c in token)]
    if not indices or len(tokens) != len(times):
        yield start, end, result.text
        return
    # Split only if joining tokens preserves the exact normalized text (including English).
    joined = "".join(tokens).replace("▁", " ").strip()
    first = last = indices[0]
    left = 0
    for i in indices[1:]:
        if times[i] - times[last] >= 5 and joined == result.text.strip():
            text = "".join(tokens[left:i]).replace("▁", " ")
            yield (
                start + round(times[first] * RATE),
                min(end, start + round((times[last] + 0.3) * RATE)),
                text,
            )
            left = first = i
        last = i
    text = "".join(tokens[left:]).replace("▁", " ") if left else result.text
    yield (
        start + round(times[first] * RATE),
        min(end, start + round((times[last] + 0.3) * RATE)),
        text,
    )


def engine(args):
    if args.engine == "whisper":
        from faster_whisper import WhisperModel

        model_path = args.model_dir
        if args.offline and not model_path:
            from faster_whisper.utils import download_model

            model_path = Path(download_model("small", local_files_only=True))
        if args.offline and not (model_path / "tokenizer.json").is_file():
            raise ValueError("Offline Whisper model needs tokenizer.json")
        model = WhisperModel(
            str(model_path or "small"),
            device="cpu",
            compute_type="int8",
            cpu_threads=args.threads,
            local_files_only=args.offline,
        )

        def whisper(audio):
            segments, _ = model.transcribe(
                audio,
                language="zh",
                beam_size=args.beam_size,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            for seg in segments:
                yield round(seg.start * RATE), round(seg.end * RATE), seg.text

        return whisper

    import sherpa_onnx as so

    root = sense_files(args.model_dir, args.offline)
    recognizer = so.OfflineRecognizer.from_sense_voice(
        model=str(root / "model.int8.onnx"),
        tokens=str(root / "tokens.txt"),
        num_threads=args.threads,
        language="zh",
        use_itn=True,
        provider="cpu",
    )
    cfg = so.VadModelConfig()
    cfg.silero_vad.model = str(root / "silero_vad.onnx")
    cfg.silero_vad.threshold = 0.25
    cfg.silero_vad.min_speech_duration = 0.15
    vad = so.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)

    def sense(audio):
        for start, end in speech_ranges(vad, audio):
            stream = recognizer.create_stream()
            stream.accept_waveform(RATE, audio[start:end])
            recognizer.decode_stream(stream)
            yield from timed_text(stream.result, start, end)

    return sense


def stamp(sec):
    seconds, ms = divmod(round(1000 * sec), 1000)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}.{ms:03}"


def save(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def publish(folder, state):
    """Derive all exports from a single atomically committed checkpoint."""
    rows, lines, gaps = [], [], []
    last = 0
    for chunk in state["chunks"]:
        text = ""
        for start, end, part in chunk["segments"]:
            if start - last >= 5:
                gaps.append([last, start])
            lines.append(f"[{stamp(start)} – {stamp(end)}] {part}\n")
            text += part
            last = max(last, end)
        rows.append(encode({"start": chunk["start"], "end": chunk["end"], "text": text}) + "\n")
    through = state["chunks"][-1]["end"] if rows else 0
    if through - last >= 5:
        gaps.append([last, through])
    summary = {
        "status": "complete" if state["complete"] else "partial",
        "engine": state["job"]["engine"],
        "processed_seconds": through,
        "chunks": len(rows),
        "segments": len(lines),
        "last_segment_end": last,
        "review_gaps_5s": gaps,
    }
    save(folder / "transcript.jsonl", "".join(rows))
    save(folder / "timeline.txt", "".join(lines))
    save(folder / "report.json", encode(summary) + "\n")
    return summary


def run(args):
    checkpoint = args.out / "checkpoint.json"
    job = {
        "version": 2,
        "audio_sha256": digest(args.audio),
        "engine": args.engine,
        "chunk_seconds": args.chunk_seconds,
        "model": MODEL,
    }
    if args.engine == "whisper":
        job.update(
            model=digest(args.model_dir / "model.bin") if args.model_dir else "small",
            beam_size=args.beam_size,
        )
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["job"] != job:
            raise ValueError("Input or settings changed. Use another --out directory.")
        if state["complete"]:
            return publish(args.out, state)
    else:
        if any(
            (args.out / name).exists()
            for name in ("transcript.jsonl", "timeline.txt", "report.json")
        ):
            raise ValueError("Output exists without a checkpoint. Use another --out directory.")
        state = {"job": job, "chunks": [], "complete": False}

    offset = round(state["chunks"][-1]["end"] * RATE) if state["chunks"] else 0
    recognize = None
    with resume_decoder(args.audio, offset, state.get("tail_sha256")) as process:
        for count, (audio, final) in enumerate(blocks(process.stdout, args.chunk_seconds), 1):
            if final and process.wait() != 0:
                raise RuntimeError("FFmpeg failed. Check the input and retry.")
            end = offset + len(audio)
            if recognize is None:
                recognize = engine(args)
            pieces = []
            for start, stop, part in recognize(audio):
                start, stop = max(0, start), min(len(audio), stop)
                if stop > start and part.strip():
                    pieces.append(
                        [
                            (offset + start) / RATE,
                            (offset + stop) / RATE,
                            part.strip(),
                        ]
                    )
            state["chunks"].append({"start": offset / RATE, "end": end / RATE, "segments": pieces})
            state["complete"] = final
            state["tail_sha256"] = None if final else anchor(audio)
            save(checkpoint, encode(state))
            summary = publish(args.out, state)
            print(
                f"{summary['status']} {stamp(end / RATE)} • {len(pieces)} segments",
                file=sys.stderr,
                flush=True,
            )
            if final or (args.max_chunks and count >= args.max_chunks):
                return summary
            offset = end
    raise RuntimeError("FFmpeg returned no usable audio. Check the input.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path, help="local audio file")
    p.add_argument(
        "--out",
        type=Path,
        required=True,
        help="one working folder per episode and engine",
    )
    p.add_argument("--engine", choices=["sensevoice", "whisper"], default="sensevoice")
    p.add_argument(
        "--model-dir",
        type=Path,
        help="SenseVoice cache or local faster-whisper model directory",
    )
    p.add_argument("--offline", action="store_true", help="use cached models only")
    p.add_argument("--threads", type=int, default=cpu_threads())
    p.add_argument("--beam-size", type=int, help="Whisper only (default 5)")
    p.add_argument(
        "--chunk-seconds",
        type=int,
        default=300,
        help="maximum checkpoint duration (30–300)",
    )
    p.add_argument(
        "--max-chunks",
        type=int,
        help="stop after this many NEW chunks, then rerun to continue",
    )
    args = p.parse_args()
    if not args.audio.is_file():
        p.error("Please provide a local audio file.")
    if (
        not 30 <= args.chunk_seconds <= 300
        or args.threads < 1
        or (args.max_chunks is not None and args.max_chunks < 1)
    ):
        p.error("Invalid chunk duration, thread count or chunk limit")
    if args.beam_size is not None and (args.engine != "whisper" or args.beam_size < 1):
        p.error("--beam-size is a positive integer for --engine whisper")
    args.beam_size = args.beam_size or 5
    started = time.monotonic()
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            report = run(args)
    except BlockingIOError:
        p.error("Another process is using this output directory.")
    except (
        OSError,
        http.client.HTTPException,
        ValueError,
        ImportError,
        RuntimeError,
        KeyError,
        tarfile.TarError,
    ) as error:
        p.error(str(error))
    print(
        encode(
            dict(
                report,
                elapsed_seconds=round(time.monotonic() - started, 2),
                threads=args.threads,
            )
        )
    )


if __name__ == "__main__":
    main()
