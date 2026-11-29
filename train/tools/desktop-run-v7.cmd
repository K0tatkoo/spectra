@echo off
rem Spectra own-stems v7 run (train/STEMS.md, "v7"): starts from v6's weights (the owner's rule: v6 is
rem the starting point for every next run) and trains 60,000 steps (~10.5 h) with a fresh schedule, aimed
rem at synth: real ccMixter synth and synth-FX parts in the synth lane, Slakh's synth FX, the generator's
rem new anthem leads, screeches, formant leads and FX, generated synths in non-hardstyle examples too,
rem and checkpoints picked also on real held-out synths over a beat (runs\v7\synth.pt). Started by the
rem scheduled task "Spectra stems v7" at 23:00 (the owner's time). Then renders the 15 hardstyle songs
rem and the 9 new test songs to C:, builds one compare page, scores v7 on v4's and v6's held-out sets
rem and v6 on v7's, and measures: lane_bands, dips, cues, vocal_leak, width, synth_where, probe_synth.
rem Stop it: create D:\stems-clean\runs\v7\PAUSE (pauses) or end the python processes.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set RUN=D:\stems-clean\runs\v7
set V6=D:\stems-clean\runs\v6
set STEPS=60000
set OUT=C:\stems-listen
set LISTEN=%OUT%\listen-stems-v7
set NEW=%OUT%\listen-new-v7
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
cd /d D:\stems-clean\spectra\train
if not exist %RUN% mkdir %RUN%
if not exist %OUT% mkdir %OUT%
echo %date% %time% start >> %RUN%\train.log
set TRIES=0
:train
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --init %V6%\best.pt --steps %STEPS% --lr 2e-4 --warmup 500 --device cuda --threads 4 --workers 6 --save-minutes 10 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3,ccmixter-synth=3" >> %RUN%\train.log 2>&1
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
%PY% tools\compare_listen.py --ours %LISTEN% --app %APP% --ours %NEW% --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v7-compare --label v7 >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid D:\stems-clean\runs\v4\valid.pt --device cuda > %RUN%\v4_set.txt 2>&1
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid %V6%\valid.pt --device cuda > %RUN%\v6_set.txt 2>&1
%PY% tools\score_on.py --ckpt %V6%\best.pt --valid %RUN%\valid.pt --device cuda > %RUN%\v7_set_v6.txt 2>&1
%PY% tools\lane_bands.py %LISTEN% --json %RUN%\lane_bands.json > %RUN%\lane_bands.txt 2>&1
%PY% tools\lane_dips.py --ours %LISTEN% --app %APP% --json %RUN%\dips.json > %RUN%\dips.txt 2>&1
%PY% tools\probe_cues.py --root D:\stems-clean --ckpt %RUN%\best.pt --device cuda --json %RUN%\cues.json > %RUN%\cues.txt 2>&1
%PY% tools\probe_vocal_leak.py --root D:\stems-clean --ckpt v4=D:\stems-clean\runs\v4\best.pt --ckpt v6=%V6%\best.pt --ckpt v7=%RUN%\best.pt --device cuda --json %RUN%\vocal_leak.json > %RUN%\vocal_leak.txt 2>&1
%PY% tools\probe_width.py --songs %LISTEN% --app %APP% --ckpt v4=D:\stems-clean\runs\v4\best.pt --ckpt v6=%V6%\best.pt --ckpt v7=%RUN%\best.pt --device cuda --json %RUN%\width.json > %RUN%\width.txt 2>&1
%PY% tools\synth_where.py --app %APP% --app %APPNEW% --model "v7=%LISTEN%,%NEW%" --model "v6=%OUT%\listen-stems-v6,%OUT%\listen-new-v6" --model "v4=D:\stems-clean\listen-stems-v4,D:\stems-clean\listen-new-v4" --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
%PY% tools\probe_synth.py --songs %LISTEN% --songs %NEW% --app %APP% --app %APPNEW% --ckpt v4=D:\stems-clean\runs\v4\best.pt --ckpt v6=%V6%\best.pt --ckpt v7=%RUN%\best.pt --device cuda --json %RUN%\probe_synth.json > %RUN%\probe_synth.txt 2>&1
echo %date% %time% all done >> %RUN%\train.log
:end
endlocal
