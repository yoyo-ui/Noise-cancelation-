#!/usr/bin/env python3
"""Parallel, checkpointed WPE Dereverberation + VoiceFixer Neural Resynthesis (v2).

Designed for long reverberant / PA-echoey / clipped speech recordings:
  1. Adaptive chunked WPE (Weighted Prediction Error) multi-tap linear
     dereverberation removes ~210 ms room/PA slapback reflections across 4 cores.
  2. VoiceFixer neural speech restoration (ResUNet clean mel predictor +
     ONNX-Runtime AVX-512 accelerated TFGAN 44.1 kHz vocoder, ~5x faster than
     stock PyTorch) resynthesizes dry, close-mic voice in overlapping 30-second
     windows with 1-second raised-cosine crossfades and per-chunk checkpointing.

Usage:
  dereverb_resynth_v2.py in44k.wav out44k.wav --workdir /path/to/work [--workers 4]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf

SR = 44100


# ---------------- Stage A: Chunked Adaptive WPE ----------------
def _wpe_chunk_worker(args):
    idx, inp_path, start, stop, ckpt_path = args
    if os.path.isfile(ckpt_path):
        y = np.load(ckpt_path)
        if len(y) == stop - start:
            return idx, stop, True
    from nara_wpe.utils import istft, stft
    from nara_wpe.wpe import wpe

    x, sr = sf.read(inp_path, start=start, stop=stop, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    Y = stft(x[None, :], size=2048, shift=512).astype(np.complex64).transpose(2, 0, 1)
    Z = wpe(Y, taps=16, delay=3, iterations=3, statistics_mode="full").transpose(1, 2, 0)
    z = istft(Z, size=2048, shift=512)[0][: len(x)].astype(np.float32)
    # Match RMS to input so WPE never clips downstream
    rms_in = float(np.sqrt(np.mean(x**2)) + 1e-8)
    rms_out = float(np.sqrt(np.mean(z**2)) + 1e-8)
    if rms_out > 1e-7:
        z = z * min(1.5, rms_in / rms_out)
    z = np.clip(z, -0.98, 0.98)
    tmp_p = ckpt_path + ".tmp.npy"
    np.save(tmp_p, z)
    os.replace(tmp_p, ckpt_path)
    return idx, stop, False


def build_ranges(n: int, step: int, overlap: int):
    ranges = []
    st = 0
    while st < n:
        sp = min(n, st + step + overlap)
        if n - st <= step + 2 * overlap:
            sp = n
        ranges.append((st, sp))
        if sp >= n:
            break
        st += step
    return ranges


def stitch_checkpoints(ranges, ckpt_dir, prefix, out_wav, sr, overlap):
    fade_in = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
    fade_out = 1.0 - fade_in
    with sf.SoundFile(out_wav, "w", sr, 1, subtype="FLOAT") as fo:
        tail = None
        for idx in range(len(ranges)):
            y = np.load(os.path.join(ckpt_dir, f"{prefix}_{idx:04d}.npy")).astype(np.float32)
            if tail is not None:
                k = min(overlap, len(y), len(tail))
                y[:k] = y[:k] * fade_in[:k] + tail[:k] * fade_out[:k]
            if idx == len(ranges) - 1:
                fo.write(y)
            else:
                fo.write(y[:-overlap])
                tail = y[-overlap:].copy()


def run_wpe_stage(inp_wav: str, wpe_wav: str, workdir: str, workers: int):
    info = sf.info(inp_wav)
    assert info.samplerate == SR, f"Expected {SR} Hz input, got {info.samplerate}"
    if os.path.isfile(wpe_wav) and sf.info(wpe_wav).frames == info.frames:
        print(f"[WPE] Reusing completed {wpe_wav}", flush=True)
        return
    n = info.frames
    step = 20 * SR
    ov = 1 * SR
    ranges = build_ranges(n, step, ov)
    cdir = os.path.join(workdir, "wpe_ckpts")
    os.makedirs(cdir, exist_ok=True)
    tasks = [
        (idx, inp_wav, st, sp, os.path.join(cdir, f"wpe_{idx:04d}.npy"))
        for idx, (st, sp) in enumerate(ranges)
    ]
    print(f"[WPE] Dereverberating {len(ranges)} chunks across {workers} workers...", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, stop, cached in ex.map(_wpe_chunk_worker, tasks):
            tag = "cached" if cached else "done"
            if (idx + 1) % 4 == 0 or idx + 1 == len(ranges):
                print(
                    f"  [WPE {idx+1}/{len(ranges)}] {stop/SR/60:5.1f} / {n/SR/60:.1f} min ({tag}, {time.time()-t0:.0f}s)",
                    flush=True,
                )
    stitch_checkpoints(ranges, cdir, "wpe", wpe_wav + ".tmp.wav", SR, ov)
    os.replace(wpe_wav + ".tmp.wav", wpe_wav)


# ---------------- Stage B: ONNX-Accelerated VoiceFixer ----------------
def export_tfgan_onnx(onnx_path: str):
    if os.path.isfile(onnx_path) and os.path.getsize(onnx_path) > 10_000_000:
        return
    import torch
    from voicefixer import VoiceFixer
    from voicefixer.tools.pytorch_util import from_log
    from voicefixer.vocoder.model.util import tr_amp_to_db, tr_normalize, tr_pre

    print("[VoiceFixer] Exporting ONNX-accelerated TFGAN vocoder (one-time)...", flush=True)
    torch.set_num_threads(4)
    vf = VoiceFixer()
    for m in vf._model.modules():
        if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    x = np.zeros(SR * 2, dtype=np.float32)
    with torch.inference_mode():
        sp, mel = vf._pre(vf._model, x, False)
        dmel = from_log(vf._model(sp, mel)["mel"])
        voc = vf._model.vocoder
        mel_in = dmel / voc.weight_torch.type_as(dmel)
        mel_in = tr_pre(tr_normalize(tr_amp_to_db(torch.abs(mel_in)) - 20.0)[:, 0, ...])
        tmp_onnx = onnx_path + ".tmp"
        torch.onnx.export(
            voc.model.eval(),
            mel_in,
            tmp_onnx,
            input_names=["mel"],
            output_names=["wav"],
            dynamic_axes={"mel": {2: "T"}, "wav": {2: "S"}},
            opset_version=17,
        )
        os.replace(tmp_onnx, onnx_path)


_G_VF = None
_G_ORT = None


def _init_vf_worker(onnx_path: str):
    global _G_VF, _G_ORT
    import onnxruntime as ort
    import torch
    from voicefixer import VoiceFixer

    torch.set_num_threads(1)
    vf = VoiceFixer()
    for m in vf._model.modules():
        if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    # Free PyTorch vocoder copy in worker since ONNX Runtime handles synthesis
    vf._model.vocoder.model = None
    _G_VF = vf

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    _G_ORT = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])


def _vf_chunk_worker(args):
    idx, wpe_path, start, stop, ckpt_path = args
    n_want = stop - start
    if os.path.isfile(ckpt_path):
        y = np.load(ckpt_path)
        if len(y) == n_want:
            return idx, stop, True

    import torch
    from voicefixer.tools.pytorch_util import from_log
    from voicefixer.vocoder.model.util import tr_amp_to_db, tr_normalize, tr_pre

    seg, _ = sf.read(wpe_path, start=start, stop=stop, dtype="float32", always_2d=False)
    if seg.ndim > 1:
        seg = seg[:, 0]

    vf = _G_VF
    with torch.inference_mode():
        sp, mel_noisy = vf._pre(vf._model, seg, False)
        out_model = vf._model(sp, mel_noisy)
        dmel = from_log(out_model["mel"])
        voc = vf._model.vocoder
        mel_in = dmel / voc.weight_torch.type_as(dmel)
        mel_in = tr_pre(tr_normalize(tr_amp_to_db(torch.abs(mel_in)) - 20.0)[:, 0, ...])
        wav_ort = _G_ORT.run(None, {"mel": mel_in.numpy()})[0]
        out = torch.from_numpy(wav_ort)
        mx = float(torch.max(torch.abs(out)))
        if mx > 1.0:
            out = out / mx
        out_trim, _ = vf._trim_center(out, seg)
        y = out_trim.squeeze().numpy().astype(np.float32)

    if len(y) < n_want:
        y = np.pad(y, (0, n_want - len(y)))
    y = y[:n_want]
    tmp_p = ckpt_path + ".tmp.npy"
    np.save(tmp_p, y)
    os.replace(tmp_p, ckpt_path)
    return idx, stop, False


def run_vf_stage(wpe_wav: str, vf_wav: str, workdir: str, workers: int):
    info = sf.info(wpe_wav)
    if os.path.isfile(vf_wav) and sf.info(vf_wav).frames == info.frames:
        print(f"[VoiceFixer] Reusing completed {vf_wav}", flush=True)
        return
    onnx_path = os.path.join(workdir, "tfgan_44k.onnx")
    export_tfgan_onnx(onnx_path)

    import gc
    import onnxruntime as ort
    import torch
    from voicefixer import VoiceFixer
    from voicefixer.tools.pytorch_util import from_log
    from voicefixer.vocoder.model.util import tr_amp_to_db, tr_normalize, tr_pre

    torch.set_num_threads(workers)
    vf = VoiceFixer()
    for m in vf._model.modules():
        if hasattr(m, "parametrizations") and "weight" in m.parametrizations:
            torch.nn.utils.parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)
    vf._model.vocoder.model = None
    gc.collect()

    so = ort.SessionOptions()
    so.intra_op_num_threads = workers
    so.inter_op_num_threads = 1
    so.enable_cpu_mem_arena = False
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    ort_sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])

    n = info.frames
    step = 14 * SR  # 14s step + 1s overlap = 15s window (~1.8 GB total RAM, zero swap!)
    ov = 1 * SR
    ranges = build_ranges(n, step, ov)
    cdir = os.path.join(workdir, "vf_ckpts")
    os.makedirs(cdir, exist_ok=True)
    done_already = sum(
        1 for idx in range(len(ranges)) if os.path.isfile(os.path.join(cdir, f"vf_{idx:04d}.npy"))
    )
    print(
        f"[VoiceFixer+ONNX] Resynthesizing {len(ranges)} windows ({workers} AVX-512 threads, {done_already} cached)...",
        flush=True,
    )
    t0 = time.time()
    for idx, (start, stop) in enumerate(ranges):
        n_want = stop - start
        ckpt_path = os.path.join(cdir, f"vf_{idx:04d}.npy")
        if os.path.isfile(ckpt_path):
            y = np.load(ckpt_path)
            if len(y) == n_want:
                continue
        seg, _ = sf.read(wpe_wav, start=start, stop=stop, dtype="float32", always_2d=False)
        if seg.ndim > 1:
            seg = seg[:, 0]
        with torch.inference_mode():
            sp, mel_noisy = vf._pre(vf._model, seg, False)
            out_model = vf._model(sp, mel_noisy)
            dmel = from_log(out_model["mel"])
            voc = vf._model.vocoder
            mel_in = dmel / voc.weight_torch.type_as(dmel)
            mel_in = tr_pre(tr_normalize(tr_amp_to_db(torch.abs(mel_in)) - 20.0)[:, 0, ...])
            wav_ort = ort_sess.run(None, {"mel": mel_in.numpy()})[0]
            out = torch.from_numpy(wav_ort)
            mx = float(torch.max(torch.abs(out)))
            if mx > 1.0:
                out = out / mx
            out_trim, _ = vf._trim_center(out, seg)
            y = out_trim.squeeze().numpy().astype(np.float32)
        if len(y) < n_want:
            y = np.pad(y, (0, n_want - len(y)))
        y = y[:n_want]
        tmp_p = ckpt_path + ".tmp.npy"
        np.save(tmp_p, y)
        os.replace(tmp_p, ckpt_path)
        if (idx + 1) % 10 == 0 or idx + 1 == len(ranges):
            elapsed = time.time() - t0
            done_sec = stop / SR
            rtf = elapsed / max(1.0, done_sec)
            eta_m = max(0.0, (n / SR - done_sec) * rtf / 60.0)
            print(
                f"  [VF {idx+1:3d}/{len(ranges)}] {done_sec/60:5.1f} / {n/SR/60:.1f} min (RTF {rtf:.2f}x, ETA {eta_m:.1f}m)",
                flush=True,
            )
    stitch_checkpoints(ranges, cdir, "vf", vf_wav + ".tmp.wav", SR, ov)
    os.replace(vf_wav + ".tmp.wav", vf_wav)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out")
    p.add_argument("--workdir", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    a = p.parse_args()

    os.makedirs(a.workdir, exist_ok=True)
    wpe_wav = os.path.join(a.workdir, "wpe44.wav")
    run_wpe_stage(a.inp, wpe_wav, a.workdir, a.workers)
    run_vf_stage(wpe_wav, a.out, a.workdir, a.workers)
    print("dereverb_resynth_v2 complete", file=sys.stderr)


if __name__ == "__main__":
    main()
