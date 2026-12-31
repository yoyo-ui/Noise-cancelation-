# Noise cancellation – podcast-style cleanup

This repo turns a noisy classroom/room recording (`U7 grammar 2nd.mp3`, `01:39:26.93`) into
podcast-studio-style audio.

## Full audio downloads (Git LFS)
- **Podcast-cleaned (`-16.0 LUFS`, `-1.5 dBTP`, 192 kbps MP3, 137 MB):**
  [`audio/U7_grammar_2nd_PODCAST_CLEAN.mp3`](audio/U7_grammar_2nd_PODCAST_CLEAN.mp3)
  ([direct download](https://media.githubusercontent.com/media/yoyo-ui/Noise-cancelation-/main/audio/U7_grammar_2nd_PODCAST_CLEAN.mp3))
- **Original recording from Google Drive (320 kbps MP3, 228 MB):**
  [`audio/U7_grammar_2nd_ORIGINAL.mp3`](audio/U7_grammar_2nd_ORIGINAL.mp3)
  ([direct download](https://media.githubusercontent.com/media/yoyo-ui/Noise-cancelation-/main/audio/U7_grammar_2nd_ORIGINAL.mp3))

**Quick listen:** a 60-second before/after comparison (10:00–11:00) is in [`samples/`](samples).

## What was wrong with the source
| Issue | Measurement |
|---|---|
| Background room noise / hiss / hum | Noise in pauses only ~19 dB below speech |
| Heavy clipping / limiting | `-5.6 LUFS` integrated, RMS `-6.3 dB`, flat factor `28.7` (squared-off peaks) |
| Low-frequency rumble | Strong energy below 80 Hz + DC offset (`-0.001273`) |
| Fake stereo | L and R identical (`L - R = -inf dB`) → processed as mono |

## Pipeline (`process.sh` + `df_chunked.py`)
1. **Pre-clean (`ffmpeg`):** `-10 dB` headroom, DC-offset removal, 70 Hz 2-pole high-pass,
   `adeclip` (rebuilds ~5 dB of clipped peaks), and `adeclick`.
2. **AI noise suppression (`df_chunked.py`):** runs [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
   in parallel across CPU cores (using the native Rust `deep-filter` ONNX engine when installed,
   with automatic PyTorch fallback) on overlapping chunks joined with 2-second raised-cosine
   crossfades so long recordings use bounded memory with zero boundary clicks.
3. **Podcast mastering (`ffmpeg`):** 80 Hz high-pass, mud cut @ 250 Hz (`-3 dB`), presence boost
   @ 3.5 kHz (`+2.5 dB`), air shelf @ 10 kHz (`+1.5 dB`), de-esser, 3:1 soft-knee compressor,
   gentle downward expander/gate, and **2-pass EBU R128 `loudnorm` to `-16.0 LUFS` / `-1.5 dBTP`**
   (Apple Podcasts / Spotify spec).

### Verified results (full `01:39:26.93` recording & sample)
| Metric | Original | Podcast-cleaned |
|---|---|---|
| Duration | `01:39:26.93` | `01:39:26.93` |
| Noise floor in pauses vs speech | ~19 dB below | ~64 dB below |
| Integrated loudness (`I`) | `-5.6 LUFS` (clipped) | `-16.0 LUFS` |
| True peak | `+0.0 dBFS` (flat-topped) | `-1.5 dBFS` |

| Before | After |
|---|---|
| ![before](samples/spectrogram_before.png) | ![after](samples/spectrogram_after.png) |

## Run it yourself
```bash
sudo apt-get install ffmpeg jq git-lfs
python3 -m venv ~/venv && ~/venv/bin/pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu

# Optional ~10x faster CPU denoising via native Rust DeepFilterNet3 binary:
mkdir -p ~/bin
curl -sL https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl \
  -o ~/bin/deep-filter && chmod +x ~/bin/deep-filter

./process.sh "input.mp3" output_name
```
Set `DF_ARGS="--atten-lim 30"` if you prefer leaving a touch of natural room tone
instead of full noise suppression.
