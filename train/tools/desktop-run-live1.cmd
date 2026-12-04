@echo off
rem Spectra own-stems live1 (train/STEMS.md, "live1"): the first LIVE model, for the mic and other apps' sound,
rem where the app still runs StemgenRT. SpectraGateV11 (v11 final, the base) looks 4 s both ways; live1 is the
rem same network with its time attention made causal (ModelConfig.causal): each frame sees only the past, up to
rem 256 frames (2.97 s) back, so the music after a moment never reaches it, but for one STFT window (2048
rem samples, 46 ms of latency). It starts from SpectraGateV11's weights with v11's data recipe and synth guard
rem (SpectraGateV11 as the frozen teacher of the synth lane), 200,000 steps at 2e-4 (~41 h at 0.73 s a step),
rem over the weekend of 2026-12-05 (the owner: the desktop is free all weekend). Then renders the 24 songs
rem with best.pt AND the last weights the way they would stream (separate_streaming, exact), as 16-bit WAVs
rem (C: has no room for float), builds the listening pages against the app's StemgenRT and against
rem SpectraGateV11, measures, and runs MUSDB18-HQ without writing the estimates (bench_musdb.py run).
rem The scheduled task "Spectra stems live1" also starts it at boot, so a restart resumes the run (train_stems
rem --resume, a checkpoint every 10 min); once train.log says "all done", a start does nothing.
rem Stop it: create C:\stems-runs\live1\PAUSE (pauses) or end the python processes and disable the task.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set RUN=C:\stems-runs\live1
set BASE=C:\stems-runs\v11f\best.pt
set STEPS=200000
set OUT=C:\stems-listen
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
set METRICS=C:\musdb-eval\.venv\Lib\site-packages\museval\metrics.py
cd /d D:\stems-clean\spectra\train
if not exist C:\stems-runs mkdir C:\stems-runs
if not exist %RUN% mkdir %RUN%
if exist %RUN%\train.log findstr /C:"all done" %RUN%\train.log >nul && goto end
rem The task also repeats every 30 min (a restart that skipped the boot trigger): never a second trainer.
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*train_stems.py*stems-runs\live1*' }) { exit 1 } else { exit 0 }"
if errorlevel 1 goto end
echo %date% %time% start >> %RUN%\train.log
set TRIES=0
:train
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --init %BASE% --causal --context 256 --steps %STEPS% --lr 2e-4 --warmup 1000 --device cuda --threads 4 --workers 6 --save-minutes 10 --guard %BASE% --guard-weight 0.5 --mix-config "horn_weight=1.5,horn_with_vocals=0.3,horn_mute=0.3,edm_vocals=0.25,edm_contrast=0.3" --realsong-clips 24 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3,ccmixter-synth=5,rendered-instruments=2" >> %RUN%\train.log 2>&1
set CODE=!errorlevel!
if !CODE! equ 0 goto render
set /a TRIES+=1
echo %date% %time% trainer exited with !CODE!, try !TRIES! >> %RUN%\train.log
if !TRIES! geq 10 goto end
timeout /t 60 /nobreak > nul
goto train
:render
echo %date% %time% training done, rendering the songs >> %RUN%\train.log
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-stems-live1f --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-new-live1f --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-stems-live1 --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-new-live1 --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-live1f --app %APP% --ours %OUT%\listen-new-live1f --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-live1f-compare --label live1-final >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-live1 --app %APP% --ours %OUT%\listen-new-live1 --app %APPNEW% --splitter hs-last --out %OUT%\listen-stems-live1-compare --label live1-best >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-live1f --ref %OUT%\listen-stems-v11f --ours %OUT%\listen-new-live1f --ref %OUT%\listen-new-v11f --ref-label SpectraGateV11 --out %OUT%\listen-v11f-vs-live1f --label live1-final >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
set M=--model "live1f=%OUT%\listen-stems-live1f,%OUT%\listen-new-live1f" --model "live1=%OUT%\listen-stems-live1,%OUT%\listen-new-live1" --model "v11f=%OUT%\listen-stems-v11f,%OUT%\listen-new-v11f"
%PY% tools\drum_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
for %%m in (live1f live1) do (
  %PY% tools\lane_dips.py --ours %OUT%\listen-stems-%%m --app %APP% --json %RUN%\dips_%%m.json > %RUN%\dips_%%m.txt 2>&1
  %PY% tools\lane_bands.py %OUT%\listen-stems-%%m --json %RUN%\bands_%%m.json > %RUN%\bands_%%m.txt 2>&1
)
set TN="v11f=%OUT%\listen-new-v11f,live1=%OUT%\listen-new-live1,live1f=%OUT%\listen-new-live1f"
set TH="v11f=%OUT%\listen-stems-v11f,live1=%OUT%\listen-stems-live1,live1f=%OUT%\listen-stems-live1f"
%PY% tools\lane_timeline.py "In The Cold" %TH% %APP% 250,8000 > %RUN%\timeline_in_the_cold.txt 2>&1
%PY% tools\lane_timeline.py "One Chance" %TN% %APPNEW% 250,16000 > %RUN%\timeline_one_chance.txt 2>&1
%PY% tools\lane_timeline.py "Doo Bop" %TN% %APPNEW% 250,8000 > %RUN%\timeline_doo_bop.txt 2>&1
%PY% tools\lane_timeline.py "Fight For" %TH% %APP% 250,8000 > %RUN%\timeline_fight.txt 2>&1
echo %date% %time% measured, MUSDB18-HQ >> %RUN%\train.log
%PY% -u tools\bench_musdb.py run --ckpt %RUN%\checkpoint.pt --musdb C:\musdb18hq --metrics %METRICS% --json %RUN%\musdb-live1f.json --workers 5 > %RUN%\musdb-live1f.txt 2>&1
%PY% -u tools\bench_musdb.py run --ckpt %RUN%\best.pt --musdb C:\musdb18hq --metrics %METRICS% --json %RUN%\musdb-live1.json --workers 5 > %RUN%\musdb-live1.txt 2>&1
echo %date% %time% all done >> %RUN%\train.log
:end
endlocal
