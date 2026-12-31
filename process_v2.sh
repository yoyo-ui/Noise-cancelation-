#!/usr/bin/env bash
# v2 Neural Dereverb + Speech Resynthesis Podcast Pipeline
# Usage: ./process_v2.sh input.(mp3|wav) output_basename [workdir]
#
# Designed for heavily echoey / reverberant / clipped PA lecture recordings:
#   1. Pre-clean & de-clip (ffmpeg -> 44.1 kHz mono float32): -10 dB headroom,
#      DC removal, 85 Hz rumble high-pass, adeclip + adeclick.
#   2. Adaptive WPE multi-tap dereverberation + ONNX-accelerated VoiceFixer
#      neural speech resynthesis (dereverb_resynth_v2.py across all CPU cores,
#      fully checkpointed & resumable).
#   3. Gentle 16 dB DeepFilterNet3 polish (df_chunked.py --atten-lim 16) to
#      silence faint vocoder hiss in pauses without touching consonants.
#   4. Anti-boom & vocal-clarity podcast mastering + 2-pass EBU R128 loudness
#      normalisation to -16.0 LUFS / -1.5 dBTP.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="$1"
OUT="$2"
WORK="${3:-$(mktemp -d)}"
PY_V2="${PYTHON_V2:-$HOME/venv_v2/bin/python}"
PY_DF="${PYTHON_DF:-$HOME/venv/bin/python}"
mkdir -p "$WORK"

PRE44="$WORK/pre44.wav"
if [[ -s "$PRE44" && "${RESUME:-1}" == "1" ]]; then
  echo "[1/4] Pre-clean (reusing $PRE44)"
else
  echo "[1/4] Pre-clean & de-clip (44.1 kHz)"
  ffmpeg -hide_banner -loglevel error -y -i "$IN" -ac 1 -ar 44100 -af "\
volume=-10dB,\
dcshift=0.001273,\
highpass=f=85:poles=2,\
adeclip=window=55:overlap=75:threshold=10:hsize=1000,\
adeclick" \
    -c:a pcm_f32le "$PRE44.tmp.wav"
  mv "$PRE44.tmp.wav" "$PRE44"
fi

VF44="$WORK/vf44.wav"
echo "[2/4] WPE multi-tap dereverb + VoiceFixer neural resynthesis"
chmod +x "$SCRIPT_DIR/dereverb_resynth_v2.py" "$SCRIPT_DIR/df_chunked.py"
"$PY_V2" "$SCRIPT_DIR/dereverb_resynth_v2.py" "$PRE44" "$VF44" --workdir "$WORK"

DF48="$WORK/vf48_df16.wav"
if [[ -s "$DF48" && "${RESUME:-1}" == "1" ]]; then
  echo "[3/4] Gentle DeepFilterNet3 polish (reusing $DF48)"
else
  echo "[3/4] Resample 48 kHz + gentle 16 dB DeepFilterNet3 pause polish"
  ffmpeg -hide_banner -loglevel error -y -i "$VF44" -ac 1 -ar 48000 -c:a pcm_f32le "$WORK/vf48.wav"
  "$PY_DF" "$SCRIPT_DIR/df_chunked.py" "$WORK/vf48.wav" "$DF48.tmp.wav" --chunk 500 --overlap 2 --atten-lim 16
  mv "$DF48.tmp.wav" "$DF48"
fi

MASTER_CHAIN="\
highpass=f=95:poles=2,\
equalizer=f=240:t=q:w=1.1:g=-3.5,\
equalizer=f=450:t=q:w=1.2:g=-2.0,\
equalizer=f=3400:t=q:w=0.9:g=3.5,\
highshelf=f=7000:g=2.5,\
deesser=i=0.35:m=0.5:f=0.5:s=o,\
acompressor=threshold=-22dB:ratio=2.5:attack=10:release=140:makeup=2.5:knee=4"

echo "[4/4] Podcast mastering + 2-pass loudness (-16.0 LUFS / -1.5 dBTP)"
STATS=$(ffmpeg -hide_banner -i "$DF48" -af "$MASTER_CHAIN,loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json" -f null - 2>&1 | sed -n '/^{/,/^}/p')
mi=$(echo "$STATS" | jq -r .input_i); mtp=$(echo "$STATS" | jq -r .input_tp)
mlra=$(echo "$STATS" | jq -r .input_lra); mth=$(echo "$STATS" | jq -r .input_thresh)
off=$(echo "$STATS" | jq -r .target_offset)
LN="loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=$mi:measured_TP=$mtp:measured_LRA=$mlra:measured_thresh=$mth:offset=$off:linear=true"

ffmpeg -hide_banner -loglevel error -y -i "$DF48" -af "$MASTER_CHAIN,$LN,aresample=48000" \
  -c:a pcm_s24le "$OUT.wav"
ffmpeg -hide_banner -loglevel error -y -i "$OUT.wav" -c:a libmp3lame -b:a 192k "$OUT.mp3"
echo "ALL_V2_DONE: $OUT.wav / $OUT.mp3"
