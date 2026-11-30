@echo off
rem v6/v7 weight blends (train/STEMS.md, "v6/v7 blends"): the owner on v7 heard synth much better than v6 and
rem everything else a little worse. tools/blend.py averages the two models' weights at 70/30, 50/50 and 30/70
rem (v6/v7), each blend renders the 15 hardstyle songs and the 9 new test songs to C:, and all five models
rem (v6, the blends, v7) are measured side by side: drum_where, synth_where, lane_dips, lane_bands.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set RUN=D:\stems-clean\runs\blend
set V6=D:\stems-clean\runs\v6
set V7=D:\stems-clean\runs\v7
set OUT=C:\stems-listen
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
cd /d D:\stems-clean\spectra\train
if not exist %RUN% mkdir %RUN%
echo %date% %time% start >> %RUN%\run.log
for %%w in (70 50 30) do (
  %PY% tools\blend.py --a %V6%\best.pt --b %V7%\best.pt --wa 0.%%w --out %RUN%\b%%w.pt >> %RUN%\run.log 2>&1
  for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\b%%w.pt --out %OUT%\listen-stems-b%%w --device cuda "%%f" >> %RUN%\render.log 2>&1
  for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\b%%w.pt --out %OUT%\listen-new-b%%w --device cuda "%%f" >> %RUN%\render.log 2>&1
  echo !date! !time! b%%w rendered >> %RUN%\run.log
)
set M=--model "v6=%OUT%\listen-stems-v6,%OUT%\listen-new-v6" --model "b70=%OUT%\listen-stems-b70,%OUT%\listen-new-b70" --model "b50=%OUT%\listen-stems-b50,%OUT%\listen-new-b50" --model "b30=%OUT%\listen-stems-b30,%OUT%\listen-new-b30" --model "v7=%OUT%\listen-stems-v7,%OUT%\listen-new-v7"
%PY% tools\drum_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
for %%m in (v6 b70 b50 b30 v7) do (
  %PY% tools\lane_dips.py --ours %OUT%\listen-stems-%%m --app %APP% --json %RUN%\dips_%%m.json > %RUN%\dips_%%m.txt 2>&1
  %PY% tools\lane_bands.py %OUT%\listen-stems-%%m --json %RUN%\bands_%%m.json > %RUN%\bands_%%m.txt 2>&1
)
echo !date! !time! all done >> %RUN%\run.log
endlocal
