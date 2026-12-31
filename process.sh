#!/usr/bin/env bash
# Podcast-style cleanup pipeline.
# Usage: ./process.sh input.(mp3|wav) output_basename [workdir]
#
# Stages:
#   1. Pre-clean (ffmpeg): mono, -10 dB headroom (source is limited to ~-5.6 LUFS),
#      DC removal, 70 Hz high-pass (rumble), de-click/de-clip of squashed peaks.
#   2. AI noise suppression: DeepFilterNet3 via df_chunked.py (parallel across CPU
#      cores with seamless 2s raised-cosine crossfades and bounded memory).
#   3. Podcast mastering (ffmpeg): mud cut, presence/air boost, de-esser,
#      gentle compression, soft downward gate, 2-pass loudness normalisation to
#      -16 LUFS / -1.5 dBTP (Apple Podcasts / Spotify spec).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="$1"
OUT="$2"
WORK="${3:-$(mktemp -d)}"
PY="${PYTHON:-$HOME/venv/bin/python}"
mkdir -p "$WORK"

if [[ "${SKIP_PRE:-0}" == "1" && -s "$WORK/pre.wav" ]]; then
  echo "[1/3] Pre-clean (reusing existing $WORK/pre.wav)"
else
  echo "[1/3] Pre-clean"
  ffmpeg -hide_banner -loglevel error -y -i "$IN" -ac 1 -ar 48000 -af "\
volume=-10dB,\
dcshift=0.001273,\
highpass=f=70:poles=2,\
adeclip=window=55:overlap=75:threshold=10:hsize=1000,\
adeclick" \
    -c:a pcm_f32le "$WORK/pre.wav"
fi

DFOUT="$WORK/pre_DeepFilterNet3.wav"
if [[ "${SKIP_DF:-0}" == "1" && -s "$DFOUT" ]]; then
  echo "[2/3] DeepFilterNet3 noise suppression (reusing existing $DFOUT)"
else
  echo "[2/3] DeepFilterNet3 noise suppression"
  chmod +x "$SCRIPT_DIR/df_chunked.py"
  "$PY" "$SCRIPT_DIR/df_chunked.py" "$WORK/pre.wav" "$DFOUT" ${DF_ARGS:-}
fi

MASTER_CHAIN="\
highpass=f=80:poles=2,\
equalizer=f=250:t=q:w=1.2:g=-3,\
equalizer=f=3500:t=q:w=1.0:g=2.5,\
highshelf=f=10000:g=1.5,\
deesser=i=0.4:m=0.5:f=0.5:s=o,\
acompressor=threshold=-22dB:ratio=3:attack=8:release=120:makeup=3:knee=4,\
agate=threshold=0.003:ratio=2:range=0.25:attack=5:release=250"

echo "[3/3] Mastering + loudness (-16 LUFS)"
STATS=$(ffmpeg -hide_banner -i "$DFOUT" -af "$MASTER_CHAIN,loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json" -f null - 2>&1 | sed -n '/^{/,/^}/p')
mi=$(echo "$STATS" | jq -r .input_i); mtp=$(echo "$STATS" | jq -r .input_tp)
mlra=$(echo "$STATS" | jq -r .input_lra); mth=$(echo "$STATS" | jq -r .input_thresh)
off=$(echo "$STATS" | jq -r .target_offset)
LN="loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=$mi:measured_TP=$mtp:measured_LRA=$mlra:measured_thresh=$mth:offset=$off:linear=true"

ffmpeg -hide_banner -loglevel error -y -i "$DFOUT" -af "$MASTER_CHAIN,$LN,aresample=48000" \
  -c:a pcm_s24le "$OUT.wav"
ffmpeg -hide_banner -loglevel error -y -i "$OUT.wav" -c:a libmp3lame -b:a 192k "$OUT.mp3"
echo "Done: $OUT.wav / $OUT.mp3"
