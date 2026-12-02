@echo off
rem Spectra own-stems v10 run (train/STEMS.md, "v10"): a fine-tune of v9 final, the owner's base checkpoint
rem since 2026-12-02 ("the final version"), for what it still misses: One Chance-type processed vocals and the
rem muted trumpet of The Doo Bop Song. 35,000 steps (~6 h) at half v9's rate (1e-4), all of v9's data kept, plus
rem real songs (18 %% of examples: one ccMixter upload's own parts mixed in time), horns and reeds weighted x2 in
rem "other" (a harmon mute on brass now and then, and a horn beside the vocal in 30 %% of catalog examples with
rem vocals), and EDM-processed vocal lines (25 %% of catalog vocals, a formant lead beside them 30 %% of the time).
rem The pick also scores held-out real songs (realsong.pt) and leans less on the synth check, which misled v9.
rem Started by the scheduled task "Spectra stems v10" at 00:00 on 2026-12-03 (the owner's time). Renders the
rem 24 songs with best.pt AND the last weights (checkpoint.pt), and measures both against v9 final and v6.
rem Stop it: create C:\stems-runs\v10\PAUSE (pauses) or end the python processes.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set RUN=C:\stems-runs\v10
set BASE=C:\stems-runs\v9f\best.pt
set V6=D:\stems-clean\runs\v6
set STEPS=35000
set OUT=C:\stems-listen
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
cd /d D:\stems-clean\spectra\train
if not exist C:\stems-runs mkdir C:\stems-runs
if not exist %RUN% mkdir %RUN%
echo %date% %time% start >> %RUN%\train.log
set TRIES=0
:train
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --init %BASE% --steps %STEPS% --lr 1e-4 --warmup 500 --device cuda --threads 4 --workers 6 --save-minutes 10 --realsong-clips 24 --realsong-weight 1.0 --synth-weight 0.1 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3,ccmixter-synth=5,rendered-instruments=2" >> %RUN%\train.log 2>&1
set CODE=!errorlevel!
if !CODE! equ 0 goto render
set /a TRIES+=1
echo %date% %time% trainer exited with !CODE!, try !TRIES! >> %RUN%\train.log
if !TRIES! geq 10 goto end
timeout /t 60 /nobreak > nul
goto train
:render
echo %date% %time% training done, rendering the songs >> %RUN%\train.log
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-stems-v10f --device cuda "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-new-v10f --device cuda "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-stems-v10 --device cuda "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-new-v10 --device cuda "%%f" >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-v10f --app %APP% --ours %OUT%\listen-new-v10f --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v10f-compare --label v10-final >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-v10 --app %APP% --ours %OUT%\listen-new-v10 --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v10-compare --label v10-best >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
set M=--model "v10f=%OUT%\listen-stems-v10f,%OUT%\listen-new-v10f" --model "v10=%OUT%\listen-stems-v10,%OUT%\listen-new-v10" --model "v9f=%OUT%\listen-stems-v9f,%OUT%\listen-new-v9f" --model "v6=%OUT%\listen-stems-v6,%OUT%\listen-new-v6"
%PY% tools\drum_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
for %%m in (v10f v10) do (
  %PY% tools\lane_dips.py --ours %OUT%\listen-stems-%%m --app %APP% --json %RUN%\dips_%%m.json > %RUN%\dips_%%m.txt 2>&1
  %PY% tools\lane_bands.py %OUT%\listen-stems-%%m --json %RUN%\bands_%%m.json > %RUN%\bands_%%m.txt 2>&1
)
set T="v6=%OUT%\listen-new-v6,v9f=%OUT%\listen-new-v9f,v10=%OUT%\listen-new-v10,v10f=%OUT%\listen-new-v10f"
%PY% tools\lane_timeline.py "One Chance" %T% %APPNEW% 250,16000 > %RUN%\timeline_one_chance.txt 2>&1
%PY% tools\lane_timeline.py "Doo Bop" %T% %APPNEW% 250,8000 > %RUN%\timeline_doo_bop.txt 2>&1
%PY% tools\lane_timeline.py "Fight For" "v6=%OUT%\listen-stems-v6,v9f=%OUT%\listen-stems-v9f,v10=%OUT%\listen-stems-v10,v10f=%OUT%\listen-stems-v10f" %APP% 250,8000 > %RUN%\timeline_fight.txt 2>&1
%PY% tools\probe_vocal_leak.py --root D:\stems-clean --ckpt v6=%V6%\best.pt --ckpt v9f=%BASE% --ckpt v10=%RUN%\best.pt --device cuda --json %RUN%\vocal_leak.json > %RUN%\vocal_leak.txt 2>&1
echo %date% %time% all done >> %RUN%\train.log
:end
endlocal
