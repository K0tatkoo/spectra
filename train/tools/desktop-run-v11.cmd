@echo off
rem Spectra own-stems v11 run (train/STEMS.md, "v11"): a fine-tune of v9 final (the base checkpoint) with a
rem synth guard. v10 lost synth (the owner: "much worse", In The Cold quiet after the drop): its real songs were
rem 88 %% instrument parts and pulled synth into "other". v11 drops the real songs, keeps only the targeted
rem changes (a horn beside the vocal, horns x1.5, harmon mutes; EDM-processed vocals with a formant lead beside
rem them), and holds the synth lane to v9 final's on every ordinary example (--guard, weight 0.5), so the new
rem data can re-split vocals and "other" but not pull synth away. 35,000 steps at 1e-4 (~7 h at 0.73 s a step).
rem Started by the scheduled task "Spectra stems v11" at 23:00 on 2026-12-03. Renders the 24 songs with best.pt
rem AND the last weights, measures both against v10 and v9 final, and follows In The Cold, One Chance, The Doo Bop
rem Song and Fight For Something over time.
rem Stop it: create C:\stems-runs\v11\PAUSE (pauses) or end the python processes.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set RUN=C:\stems-runs\v11
set BASE=C:\stems-runs\v9f\best.pt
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
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --init %BASE% --steps %STEPS% --lr 1e-4 --warmup 500 --device cuda --threads 4 --workers 6 --save-minutes 10 --guard %BASE% --guard-weight 0.5 --mix-config "horn_weight=1.5,horn_with_vocals=0.3,horn_mute=0.3,edm_vocals=0.25,edm_contrast=0.3" --realsong-clips 24 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3,ccmixter-synth=5,rendered-instruments=2" >> %RUN%\train.log 2>&1
set CODE=!errorlevel!
if !CODE! equ 0 goto render
set /a TRIES+=1
echo %date% %time% trainer exited with !CODE!, try !TRIES! >> %RUN%\train.log
if !TRIES! geq 10 goto end
timeout /t 60 /nobreak > nul
goto train
:render
echo %date% %time% training done, rendering the songs >> %RUN%\train.log
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-stems-v11f --device cuda "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-new-v11f --device cuda "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-stems-v11 --device cuda "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-new-v11 --device cuda "%%f" >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-v11f --app %APP% --ours %OUT%\listen-new-v11f --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v11f-compare --label v11-final >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-v11 --app %APP% --ours %OUT%\listen-new-v11 --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-v11-compare --label v11-best >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
set M=--model "v11f=%OUT%\listen-stems-v11f,%OUT%\listen-new-v11f" --model "v11=%OUT%\listen-stems-v11,%OUT%\listen-new-v11" --model "v10=%OUT%\listen-stems-v10,%OUT%\listen-new-v10" --model "v9f=%OUT%\listen-stems-v9f,%OUT%\listen-new-v9f"
%PY% tools\drum_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
for %%m in (v11f v11) do (
  %PY% tools\lane_dips.py --ours %OUT%\listen-stems-%%m --app %APP% --json %RUN%\dips_%%m.json > %RUN%\dips_%%m.txt 2>&1
  %PY% tools\lane_bands.py %OUT%\listen-stems-%%m --json %RUN%\bands_%%m.json > %RUN%\bands_%%m.txt 2>&1
)
set TN="v9f=%OUT%\listen-new-v9f,v10=%OUT%\listen-new-v10,v11=%OUT%\listen-new-v11,v11f=%OUT%\listen-new-v11f"
set TH="v9f=%OUT%\listen-stems-v9f,v10=%OUT%\listen-stems-v10,v11=%OUT%\listen-stems-v11,v11f=%OUT%\listen-stems-v11f"
%PY% tools\lane_timeline.py "In The Cold" %TH% %APP% 250,8000 > %RUN%\timeline_in_the_cold.txt 2>&1
%PY% tools\lane_timeline.py "One Chance" %TN% %APPNEW% 250,16000 > %RUN%\timeline_one_chance.txt 2>&1
%PY% tools\lane_timeline.py "Doo Bop" %TN% %APPNEW% 250,8000 > %RUN%\timeline_doo_bop.txt 2>&1
%PY% tools\lane_timeline.py "Fight For" %TH% %APP% 250,8000 > %RUN%\timeline_fight.txt 2>&1
echo %date% %time% all done >> %RUN%\train.log
:end
endlocal
