#!/usr/bin/env python3
"""Parallel chunked DeepFilterNet3 runner for long recordings (bounded memory).

Uses the native Rust `deep-filter` CLI across multiple CPU cores when available
(~10x faster than Python PyTorch on CPU), with automatic fallback to Python
`df.enhance`. Overlapping chunks are crossfaded with a 2-second raised-cosine
window so chunk boundaries are completely seamless and sample-accurate.

Usage:
  df_chunked.py in.wav out.wav [--chunk 300] [--overlap 2] [--workers 4] [--atten-lim DB]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

LOOKAHEAD_PAD = 1920  # >= 3 * 480 samples so `deep-filter -D` flushes full tail


def find_rust_cli() -> str | None:
    env_bin = os.environ.get("DEEP_FILTER_BIN")
    if env_bin and os.path.isfile(env_bin) and os.access(env_bin, os.X_OK):
        return env_bin
    which_bin = shutil.which("deep-filter")
    if which_bin:
        return which_bin
    home_bin = os.path.expanduser("~/bin/deep-filter")
    if os.path.isfile(home_bin) and os.access(home_bin, os.X_OK):
        return home_bin
    return None


def _run_rust_chunk(args):
    idx, inp_path, start, stop, sr, rust_bin, atten_lim, tmp_root = args
    n_want = stop - start
    x, _ = sf.read(inp_path, start=start, stop=stop, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    padded = np.pad(x, (0, LOOKAHEAD_PAD), mode="constant")

    cdir = os.path.join(tmp_root, f"c_{idx:04d}")
    os.makedirs(cdir, exist_ok=True)
    in_wav = os.path.join(cdir, "chunk.wav")
    out_dir = os.path.join(cdir, "out")
    os.makedirs(out_dir, exist_ok=True)
    sf.write(in_wav, padded, sr, subtype="FLOAT")

    cmd = [rust_bin, "-D", "-o", out_dir]
    if atten_lim is not None:
        cmd += ["-a", str(atten_lim)]
    cmd.append(in_wav)
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    out_wav = os.path.join(out_dir, "chunk.wav")
    y, _ = sf.read(out_wav, dtype="float32", always_2d=False)
    shutil.rmtree(cdir, ignore_errors=True)
    if len(y) < n_want:
        y = np.pad(y, (0, n_want - len(y)), mode="constant")
    return idx, stop, y[:n_want]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--chunk", type=float, default=300.0, help="Chunk step in seconds")
    p.add_argument("--overlap", type=float, default=2.0, help="Crossfade overlap in seconds")
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    p.add_argument("--atten-lim", type=float, default=None)
    a = p.parse_args()

    info = sf.info(a.inp)
    sr = info.samplerate
    assert sr == 48000, f"DeepFilterNet3 requires 48000 Hz input (got {sr} Hz)"
    n = info.frames
    C = int(a.chunk * sr)
    O = int(a.overlap * sr)

    # Build chunk ranges [start, stop) with step C and overlap O
    ranges = []
    start = 0
    while start < n:
        stop = min(n, start + C + O)
        # If the remainder after this chunk would be <= O, absorb it now
        if n - start <= C + 2 * O:
            stop = n
        ranges.append((start, stop))
        if stop >= n:
            break
        start += C

    fade_in = np.sin(np.linspace(0, np.pi / 2, O, dtype=np.float32)) ** 2
    fade_out = 1.0 - fade_in

    rust_bin = find_rust_cli()
    if rust_bin:
        workers = max(1, min(a.workers, len(ranges)))
        print(
            f"DeepFilterNet3 (native Rust CLI): {len(ranges)} chunks across {workers} workers",
            flush=True,
        )
        tmp_root = tempfile.mkdtemp(prefix="df_chunks_", dir=os.path.dirname(os.path.abspath(a.out)))
        try:
            tasks = [
                (idx, a.inp, st, sp, sr, rust_bin, a.atten_lim, tmp_root)
                for idx, (st, sp) in enumerate(ranges)
            ]
            with sf.SoundFile(a.out, "w", sr, 1, subtype="FLOAT") as fo:
                tail = None
                with ProcessPoolExecutor(max_workers=workers) as ex:
                    for idx, stop, y in ex.map(_run_rust_chunk, tasks):
                        if tail is not None:
                            k = min(O, len(y), len(tail))
                            y[:k] = y[:k] * fade_in[:k] + tail[:k] * fade_out[:k]
                        last = idx == len(ranges) - 1
                        if last:
                            fo.write(y)
                        else:
                            fo.write(y[:-O])
                            tail = y[-O:].copy()
                        print(
                            f"  [{idx + 1}/{len(ranges)}] {stop / sr / 60:6.1f} / {n / sr / 60:.1f} min",
                            flush=True,
                        )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
    else:
        import torch
        from df.enhance import enhance, init_df

        print(f"DeepFilterNet3 (PyTorch fallback): {len(ranges)} chunks", flush=True)
        model, df_state, _ = init_df()
        with sf.SoundFile(a.out, "w", sr, 1, subtype="FLOAT") as fo:
            tail = None
            for idx, (st, stop) in enumerate(ranges):
                x, _ = sf.read(a.inp, start=st, stop=stop, dtype="float32", always_2d=True)
                y = enhance(
                    model, df_state, torch.from_numpy(x.T.copy()), atten_lim_db=a.atten_lim
                ).numpy()[0]
                if tail is not None:
                    k = min(O, len(y), len(tail))
                    y[:k] = y[:k] * fade_in[:k] + tail[:k] * fade_out[:k]
                last = idx == len(ranges) - 1
                if last:
                    fo.write(y)
                else:
                    fo.write(y[:-O])
                    tail = y[-O:].copy()
                print(
                    f"  [{idx + 1}/{len(ranges)}] {stop / sr / 60:6.1f} / {n / sr / 60:.1f} min",
                    flush=True,
                )

    print("done", file=sys.stderr)


if __name__ == "__main__":
    main()
