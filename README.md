# Noise cancellation – podcast-style cleanup

This repo turns a noisy classroom/room recording (`U7 grammar 2nd.mp3`, 1h39m) into
podcast-studio-style audio.

**Full audio files** (original + cleaned) are attached to the
[GitHub Release](../../releases). They're too big for normal git (over 100 MB).

**Quick listen:** a 60-second before/after comparison (10:00–11:00) is in [`samples/`](samples).

## What was wrong with the source
| Issue | Measurement |
|---|---|
| Background room noise / hiss / hum | Noise in pauses only ~19 dB below speech |
| Heavy clipping / limiting | -5.6 LUFS integrated, RMS -6 dB, flat factor 28 (squared-off peaks) |
| Low-frequency rumble | Strong energy below 80 Hz |
| Fake stereo | L and R identical → processed as mono |

## Pipeline (`process.sh`)
1. **Pre-clean (ffmpeg):** -10 dB headroom, DC-offset fix, 70 Hz high-pass,
   `adeclip` (rebuilds ~5 dB of clipped peaks), `adeclick`.
2. **AI noise suppression:** [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
   removes room tone, hiss, fans and hum, and keeps the voice.
3. **Podcast mastering (ffmpeg):** mud cut @250 Hz, presence boost @3.5 kHz, air shelf,
   de-esser, 3:1 compressor, soft downward expander, then **2-pass loudnorm to
   -16 LUFS / -1.5 dBTP** (Apple Podcasts / Spotify loudness spec).

### Result (measured on the sample)
| | Before | After |
|---|---|---|
| Noise in pauses vs speech | ~19 dB below | ~64 dB below |
| Integrated loudness | -5.6 LUFS (clipped) | -16.0 LUFS |

| Before | After |
|---|---|
| ![before](samples/spectrogram_before.png) | ![after](samples/spectrogram_after.png) |

## Run it yourself
```bash
sudo apt-get install ffmpeg jq
python3 -m venv ~/venv && ~/venv/bin/pip install -r requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu
./process.sh "input.mp3" output_name
```
Set `DF_ARGS="--atten-lim 30"` if you want a little natural room tone left
instead of full suppression.
