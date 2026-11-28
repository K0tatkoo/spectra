@echo off
rem Spectra own-stems v6 run (train/STEMS.md, "v6"): v5's base model and length (120,000 steps, ~21 h)
rem with the stereo fix (diffuse space on every lane, whole-mix width up to the owner's masters, some
rem dry centred vocals), the instrument sources indexed after v5 drawn more often (real recordings in
rem every lane, not only vocals), and checkpoints picked on held-out SDR less the vocals leak from
rem vocal-free music (runs\v6\leak.pt). Then renders the owner's 15 hardstyle songs and the 9 new test
rem songs to C: (D: is nearly full), builds one compare page with both, scores v6 on v1's and v4's
rem held-out sets and v4 and v5 on v6's, and measures: lane_bands, dips, cues, vocal_leak, width.
rem Stop it: create D:\stems-clean\runs\v6\PAUSE (pauses) or end the python processes.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set RUN=D:\stems-clean\runs\v6
set STEPS=120000
set OUT=C:\stems-listen
set LISTEN=%OUT%\listen-stems-v6
set NEW=%OUT%\listen-new-v6
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
cd /d D:\stems-clean\spectra\train
if not exist %RUN% mkdir %RUN%
if not exist %OUT% mkdir %OUT%
echo %date% %time% start >> %RUN%\train.log
set TRIES=0
:train
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --preset base --steps %STEPS% --device cuda --threads 4 --workers 6 --save-minutes 10 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3" >> %RUN%\train.log 2>&1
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
%PY% tools\compare_listen.py --ours %LISTEN% --app %APP% --ours %NEW% --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v6-compare --label v6 >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid D:\stems-clean\runs\v1-test\valid.pt --device cuda > %RUN%\old_set.txt 2>&1
%PY% tools\score_on.py --ckpt %RUN%\best.pt --valid D:\stems-clean\runs\v4\valid.pt --device cuda > %RUN%\v4_set.txt 2>&1
for %%v in (v4 v5) do %PY% tools\score_on.py --ckpt D:\stems-clean\runs\%%v\best.pt --valid %RUN%\valid.pt --device cuda > %RUN%\v6_set_%%v.txt 2>&1
%PY% tools\lane_bands.py %LISTEN% --json %RUN%\lane_bands.json > %RUN%\lane_bands.txt 2>&1
%PY% tools\lane_dips.py --ours %LISTEN% --app %APP% --json %RUN%\dips.json > %RUN%\dips.txt 2>&1
%PY% tools\probe_cues.py --root D:\stems-clean --ckpt %RUN%\best.pt --device cuda --json %RUN%\cues.json > %RUN%\cues.txt 2>&1
%PY% tools\probe_vocal_leak.py --root D:\stems-clean --ckpt v4=D:\stems-clean\runs\v4\best.pt --ckpt v5=D:\stems-clean\runs\v5\best.pt --ckpt v6=%RUN%\best.pt --device cuda --json %RUN%\vocal_leak.json > %RUN%\vocal_leak.txt 2>&1
%PY% tools\probe_width.py --songs %LISTEN% --app %APP% --ckpt v4=D:\stems-clean\runs\v4\best.pt --ckpt v5=D:\stems-clean\runs\v5\best.pt --ckpt v6=%RUN%\best.pt --device cuda --json %RUN%\width.json > %RUN%\width.txt 2>&1
echo %date% %time% all done >> %RUN%\train.log
:end
endlocal
