#!/bin/bash
# record all parts at the same time, then join them; needs a server on port 8766 for site/ and npm i playwright
set -e; out=${1:-film}; cd "$(dirname "$0")/.."
for p in a_open a_why b1_in b2_block b3_out c_near d_race e_look f_street g_limits h_end; do node tools/film.mjs $p "$out" & done; wait
for p in a_open a_why b1_in b2_block b3_out c_near d_race e_look f_street g_limits h_end; do echo "file '$p.mp4'"; done > "$out/list.txt"
ffmpeg -v error -y -f concat -i "$out/list.txt" -c:v libx264 -crf 27 -preset medium -pix_fmt yuv420p -movflags +faststart site/media/film.mp4
ffmpeg -v error -y -ss 19 -i site/media/film.mp4 -frames:v 1 -q:v 3 site/media/film.jpg
