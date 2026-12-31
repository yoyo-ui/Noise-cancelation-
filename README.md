# Noise cancellation & neural dereverberation – podcast-style cleanup

This repository turns a heavily clipped, echoey lecture-hall PA recording
(`U7 grammar 2nd.mp3`, `01:39:26.93`, Egyptian-Arabic + English grammar lecture)
into dry, close-mic podcast-style audio.

## Full audio downloads (Git LFS)
- **v2 — Neural Dereverb + Speech Resynthesis (`-16.3 LUFS`, `-1.4 dBTP`, 192 kbps MP3, 137 MB) — Recommended:**
  [`audio/U7_grammar_2nd_PODCAST_V2_DEREVERB.mp3`](audio/U7_grammar_2nd_PODCAST_V2_DEREVERB.mp3)
  ([direct download](https://media.githubusercontent.com/media/yoyo-ui/Noise-cancelation-/main/audio/U7_grammar_2nd_PODCAST_V2_DEREVERB.mp3))
- **v1 — DeepFilterNet3 Noise Suppression only (`-16.0 LUFS`, `-1.5 dBTP`, 192 kbps MP3, 137 MB):**
  [`audio/U7_grammar_2nd_PODCAST_CLEAN.mp3`](audio/U7_grammar_2nd_PODCAST_CLEAN.mp3)
  ([direct download](https://media.githubusercontent.com/media/yoyo-ui/Noise-cancelation-/main/audio/U7_grammar_2nd_PODCAST_CLEAN.mp3))
- **Original recording from Google Drive (320 kbps MP3, 228 MB):**
  [`audio/U7_grammar_2nd_ORIGINAL.mp3`](audio/U7_grammar_2nd_ORIGINAL.mp3)
  ([direct download](https://media.githubusercontent.com/media/yoyo-ui/Noise-cancelation-/main/audio/U7_grammar_2nd_ORIGINAL.mp3))

## Quick 60-second A/B/C comparison (`10:00–11:00`)
- Original: [`samples/before_10m00s-11m00s.mp3`](samples/before_10m00s-11m00s.mp3)
- v1 (noise suppression only): [`samples/after_10m00s-11m00s.mp3`](samples/after_10m00s-11m00s.mp3)
- **v2 (WPE dereverb + VoiceFixer neural resynthesis):** [`samples/after_v2_dereverb_10m00s-11m00s.mp3`](samples/after_v2_dereverb_10m00s-11m00s.mp3)

| Original | v1 (DeepFilterNet3) | v2 (WPE + VoiceFixer Resynthesis) |
|---|---|---|
| ![before](samples/spectrogram_before.png) | ![v1](samples/spectrogram_after.png) | ![v2](samples/spectrogram_after_v2.png) |

## What was wrong with the source
| Issue | Measurement |
|---|---|
| PA loudspeaker slapback echo & hall reverb | ~150–300 ms room reflections smearing consecutive syllables |
| Background room noise / hiss / chatter | Noise in pauses only ~19 dB below speech |
| Heavy front-end clipping / limiting | `-5.6 LUFS` integrated, RMS `-6.3 dB`, flat factor `28.7` |
| Low-frequency rumble & fake stereo | Strong energy `<85 Hz`, DC offset `-0.001273`, identical `L == R` |

## v2 Pipeline (`process_v2.sh` + `dereverb_resynth_v2.py`)
Standard noise suppression (`v1`) silences background hiss in pauses, but leaves PA hall echo
intact and can chew up fast echo-smeared consonants. **v2** addresses the room echo and clipping directly:

1. **Pre-clean & de-clip (`ffmpeg`, 44.1 kHz):** `-10 dB` headroom, DC-offset fix, 85 Hz 2-pole high-pass,
   `adeclip`, and `adeclick`.
2. **Adaptive Multi-Tap Blind Dereverberation (`nara_wpe`):** 16-tap Weighted Prediction Error
   linear prediction filter (`size=2048, shift=512, delay=3`) adapted in 20-second `complex64`
   blocks to cancel late room & PA slapback reflections across the lecture without phase artifacts.
3. **Neural Speech Resynthesis (`VoiceFixer` + ONNX Runtime `AVX-512`):** `VoiceFixer` ResUNet
   predicts a clean, dry, declipped 128-bin mel-spectrogram and resynthesizes close-mic speech via
   its 44.1 kHz TFGAN neural vocoder (exported to ONNX Runtime after stripping PyTorch `weight_norm`
   parametrizations for ~5× faster CPU inference), stitched with 1-second raised-cosine crossfades.
4. **Gentle Pause Polish (`df_chunked.py --atten-lim 16`):** light 16 dB DeepFilterNet3 pass removes
   faint vocoder hiss in pauses without touching consonants.
5. **Podcast Mastering (`ffmpeg`):** 95 Hz high-pass, anti-boom cuts at 240 Hz (`-3.5 dB`) &
   450 Hz (`-2.0 dB`), consonant clarity boost at 3.4 kHz (`+3.5 dB`), air shelf at 7 kHz (`+2.5 dB`),
   de-esser, 2.5:1 soft-knee compression, and **2-pass EBU R128 `loudnorm` to `-16 LUFS` / `-1.5 dBTP`**.

### Verified full-file measurements (`01:39:26.93`)
| Metric | Original | v1 (Denoise only) | v2 (Dereverb + Resynthesis) |
|---|---|---|---|
| Duration | `01:39:26.93` | `01:39:26.93` | `01:39:26.93` |
| Hall / PA echo | Heavy slapback | Still present | Stripped (dry close-mic tone) |
| Integrated loudness (`I`) | `-5.6 LUFS` (clipped) | `-16.0 LUFS` | `-16.3 LUFS` |
| Loudness range (`LRA`) | `3.4 LU` (squashed) | `3.5 LU` | `5.0 LU` |
| True peak | `+0.0 dBFS` | `-1.5 dBFS` | `-1.4 dBFS` |

## Run v2 yourself
```bash
sudo apt-get install ffmpeg jq git-lfs
python3 -m venv ~/venv && ~/venv/bin/pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
python3 -m venv ~/venv_v2 && ~/venv_v2/bin/pip install -r requirements_v2.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu

mkdir -p ~/bin
curl -sL https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl \
  -o ~/bin/deep-filter && chmod +x ~/bin/deep-filter

./process_v2.sh "input.mp3" output_v2_name
```
