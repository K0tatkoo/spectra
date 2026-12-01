@echo off
rem Spectra own-stems v9 run (train/STEMS.md, "v9"): from v6's weights again (the owner's rule), 60,000 steps
rem (~10.5 h), v8's recipe plus what the owner heard on v8: the 88 ccMixter "synth" parts labelled only
rem "keyboards"/"keys" out (they taught piano = synth; 148 parts, 6.8 h left, at weight 5 to keep their share),
rem the instrument renders at weight 2 in "other", drops (8 %% of catalog examples: a generated growl or wobble
rem bass, its body synth and its sub bass, half the time over made-up drums at its tempo), sampled noise hats,
rem open hats and shakers in made-up hardstyle kits, and v6's odds for stacked synths (1/2/3 at 55/35/10 %%).
rem Started by the scheduled task "Spectra stems v9" at 23:00. Then renders the 24 songs to C:, builds one
rem compare page and measures v9 against v6, v7 and v8.
rem Stop it: create C:\stems-runs\v9\PAUSE (pauses) or end the python processes.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
rem The run folder is on C: (D: had 1.4 GB free on 2026-12-01; a run folder takes ~0.8 GB).
set RUN=C:\stems-runs\v9
set V7=D:\stems-clean\runs\v7
set V8=D:\stems-clean\runs\v8
set V6=D:\stems-clean\runs\v6
set STEPS=60000
set OUT=C:\stems-listen
set LISTEN=%OUT%\listen-stems-v9
set NEW=%OUT%\listen-new-v9
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
cd /d D:\stems-clean\spectra\train
if not exist C:\stems-runs mkdir C:\stems-runs
if not exist %RUN% mkdir %RUN%
if not exist %OUT% mkdir %OUT%
echo %date% %time% start >> %RUN%\train.log
set TRIES=0
:train
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --init %V6%\best.pt --steps %STEPS% --lr 2e-4 --warmup 500 --device cuda --threads 4 --workers 6 --save-minutes 10 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3,ccmixter-synth=5,rendered-instruments=2" >> %RUN%\train.log 2>&1
set CODE=!errorlevel!
if !CODE! equ 0 goto render
set /a TRIES+=1
echo %date% %time% trainer exited with !CODE!, try !TRIES! >> %RUN%\train.log
if !TRIES! geq 10 goto end
timeout /t 60 /nobreak > nul
goto train
:render
echo %date% %time% training done, rendering the songs >> %RUN%\train.log
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %LISTEN% --device cuda "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %NEW% --device cuda "%%f" >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %LISTEN% --app %APP% --ours %NEW% --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v9-compare --label v9 >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
%PY% tools\drum_where.py --app %APP% --app %APPNEW% --model "v9=%LISTEN%,%NEW%" --model "v8=%OUT%\listen-stems-v8,%OUT%\listen-new-v8" --model "v7=%OUT%\listen-stems-v7,%OUT%\listen-new-v7" --model "v6=%OUT%\listen-stems-v6,%OUT%\listen-new-v6" --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% --model "v9=%LISTEN%,%NEW%" --model "v8=%OUT%\listen-stems-v8,%OUT%\listen-new-v8" --model "v7=%OUT%\listen-stems-v7,%OUT%\listen-new-v7" --model "v6=%OUT%\listen-stems-v6,%OUT%\listen-new-v6" --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
%PY% tools\lane_bands.py %LISTEN% --json %RUN%\lane_bands.json > %RUN%\lane_bands.txt 2>&1
%PY% tools\lane_dips.py --ours %LISTEN% --app %APP% --json %RUN%\dips.json > %RUN%\dips.txt 2>&1
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid %V6%\valid.pt --device cuda > %RUN%\v6_set.txt 2>&1
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid %V8%\valid.pt --device cuda > %RUN%\v8_set.txt 2>&1
%PY% tools\score_on.py --ckpt %V6%\best.pt --valid %RUN%\valid.pt --device cuda > %RUN%\v9_set_v6.txt 2>&1
%PY% tools\score_on.py --ckpt %V8%\best.pt --valid %RUN%\valid.pt --device cuda > %RUN%\v9_set_v8.txt 2>&1
%PY% tools\probe_vocal_leak.py --root D:\stems-clean --ckpt v6=%V6%\best.pt --ckpt v7=%V7%\best.pt --ckpt v8=%V8%\best.pt --ckpt v9=%RUN%\best.pt --device cuda --json %RUN%\vocal_leak.json > %RUN%\vocal_leak.txt 2>&1
%PY% tools\probe_synth.py --songs %LISTEN% --songs %NEW% --app %APP% --app %APPNEW% --ckpt v6=%V6%\best.pt --ckpt v7=%V7%\best.pt --ckpt v8=%V8%\best.pt --ckpt v9=%RUN%\best.pt --device cuda --json %RUN%\probe_synth.json > %RUN%\probe_synth.txt 2>&1
%PY% tools\probe_cues.py --root D:\stems-clean --ckpt %RUN%\best.pt --device cuda --json %RUN%\cues.json > %RUN%\cues.txt 2>&1
echo %date% %time% all done >> %RUN%\train.log
:end
endlocal
