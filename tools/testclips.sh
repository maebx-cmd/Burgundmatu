#!/bin/bash
# Testclips für die automatische Prüfung (freies Material)
set -euo pipefail
mkdir -p "$1"; cd "$1"
R=https://raw.githubusercontent.com
curl -sSfL -o ref.mp4 $R/mediaelement/mediaelement-files/master/big_buck_bunny.mp4
curl -sSfL -o c.mp4 $R/imageio/imageio-binaries/master/images/cockatoo.mp4
F="ffmpeg -y -v error"; E="-c:v libx264 -crf 20 -pix_fmt yuv420p"
$F -ss 20 -i ref.mp4 -frames:v 1 ref.png
$F -i c.mp4 -ss 17.3 -i ref.mp4 -f lavfi -i sine=440 -t 12 -filter_complex "[0:v]fps=30,scale=1280:720[a];[1:v]fps=30,scale=1280:720[b];[b][a]blend=all_mode=normal:all_opacity=0.35:shortest=1,format=yuv420p[v]" -map "[v]" -map 2:a -c:a aac $E a.mp4
$F -i c.mp4 -t 12 -vf "fps=30,scale=1280:720" $E a_soll.mp4
# Hochkant wie vom iPhone: liegend gespeichert, mit Drehvermerk; Overlay als Fenster
$F -i c.mp4 -ss 30 -i ref.mp4 -t 12 -filter_complex "[0:v]fps=30,scale=-2:1280,crop=720:1280[a];[1:v]fps=30,scale=600:-2,format=yuva420p,colorchannelmixer=aa=0.5[b];[a][b]overlay=60:300:shortest=1,transpose=2,format=yuv420p[v]" -map "[v]" $E h0.mp4
$F -display_rotation -90 -i h0.mp4 -c copy hoch.mp4
$F -i c.mp4 -loop 1 -i ref.png -t 12 -filter_complex "[0:v]fps=30,scale=640:360[a];[1:v]fps=30,scale=640:360[b];[b][a]blend=all_mode=normal:all_opacity=0.4:shortest=1,format=yuv420p[v]" -map "[v]" $E bild.mp4
# Inhalt nur im Fenster, Foto randlos und kräftig, keine Vorlage
$F -loop 1 -i ref.png -i c.mp4 -t 12 -filter_complex "[0:v]fps=30,scale=1138:640,crop=360:640[b];[1:v]fps=30,scale=-2:640,crop=276:640,format=yuva420p,colorchannelmixer=aa=0.25[a];[b][a]overlay=42:0:shortest=1,format=yuv420p[v]" -map "[v]" $E fenster.mp4
$F -ss 22 -t 2 -i ref.mp4 -vf scale=640:360 $E l.mp4
$F -i c.mp4 -stream_loop -1 -i l.mp4 -t 13 -filter_complex "[0:v]fps=24,scale=640:360[a];[1:v]fps=24,scale=640:360[b];[b][a]blend=all_mode=normal:all_opacity=0.35:shortest=1,format=yuv420p[v]" -map "[v]" $E loop.mp4
ls -la
