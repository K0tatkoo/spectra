@echo off
rem Spectra own-stems v8 run (train/STEMS.md, "v8"): starts from v6's weights again (the owner's rule; v7 and
rem the v6/v7 blends traded synth against everything else, train/STEMS.md "v6/v7 blends") and trains 60,000
rem steps (~10.5 h) with a fresh schedule: v7's synth recipe without what taught it the wrong things. 43 of
rem the 279 ccMixter "synth" parts out (drum loops, hat bleed, vocals, bass lines: tools/audit_parts.py and
rem their energy below G2), no impact FX, short sweeps, sparse zaps, rarer FX and formant leads, and vocal
rem chops as vocals (mixer.vocal_chops, 20 %% of catalog vocals). The synth check also logs the drum lane's
rem 6-16 kHz SDR over made-up and ccMixter drums (not in the pick: v6 and v7 score alike on it). Started by
rem the scheduled task "Spectra stems v8" at 23:00. Then renders the 15 hardstyle songs and the 9 new test
rem songs to C:, builds one compare page and measures v8 against v6 and v7: drum_where first (the hats, the
rem vocal/synth split), synth_where, dips, bands, vocal_leak, width, probe_synth, cues.
rem Stop it: create D:\stems-clean\runs\v8\PAUSE (pauses) or end the python processes.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set RUN=D:\stems-clean\runs\v8
set V7=D:\stems-clean\runs\v7
set V6=D:\stems-clean\runs\v6
set STEPS=60000
set OUT=C:\stems-listen
set LISTEN=%OUT%\listen-stems-v8
set NEW=%OUT%\listen-new-v8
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
%PY% tools\compare_listen.py --ours %LISTEN% --app %APP% --ours %NEW% --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v8-compare --label v8 >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
%PY% tools\drum_where.py --app %APP% --app %APPNEW% --model "v8=%LISTEN%,%NEW%" --model "v7=%OUT%\listen-stems-v7,%OUT%\listen-new-v7" --model "v6=%OUT%\listen-stems-v6,%OUT%\listen-new-v6" --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% --model "v8=%LISTEN%,%NEW%" --model "v7=%OUT%\listen-stems-v7,%OUT%\listen-new-v7" --model "v6=%OUT%\listen-stems-v6,%OUT%\listen-new-v6" --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
%PY% tools\lane_bands.py %LISTEN% --json %RUN%\lane_bands.json > %RUN%\lane_bands.txt 2>&1
%PY% tools\lane_dips.py --ours %LISTEN% --app %APP% --json %RUN%\dips.json > %RUN%\dips.txt 2>&1
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid %V6%\valid.pt --device cuda > %RUN%\v6_set.txt 2>&1
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid %V7%\valid.pt --device cuda > %RUN%\v7_set.txt 2>&1
%PY% tools\score_on.py --ckpt %V6%\best.pt --valid %RUN%\valid.pt --device cuda > %RUN%\v8_set_v6.txt 2>&1
%PY% tools\score_on.py --ckpt %V7%\best.pt --valid %RUN%\valid.pt --device cuda > %RUN%\v8_set_v7.txt 2>&1
%PY% tools\probe_vocal_leak.py --root D:\stems-clean --ckpt v6=%V6%\best.pt --ckpt v7=%V7%\best.pt --ckpt v8=%RUN%\best.pt --device cuda --json %RUN%\vocal_leak.json > %RUN%\vocal_leak.txt 2>&1
%PY% tools\probe_width.py --songs %LISTEN% --app %APP% --ckpt v6=%V6%\best.pt --ckpt v7=%V7%\best.pt --ckpt v8=%RUN%\best.pt --device cuda --json %RUN%\width.json > %RUN%\width.txt 2>&1
%PY% tools\probe_synth.py --songs %LISTEN% --songs %NEW% --app %APP% --app %APPNEW% --ckpt v6=%V6%\best.pt --ckpt v7=%V7%\best.pt --ckpt v8=%RUN%\best.pt --device cuda --json %RUN%\probe_synth.json > %RUN%\probe_synth.txt 2>&1
%PY% tools\probe_cues.py --root D:\stems-clean --ckpt %RUN%\best.pt --device cuda --json %RUN%\cues.json > %RUN%\cues.txt 2>&1
echo %date% %time% all done >> %RUN%\train.log
:end
endlocal
