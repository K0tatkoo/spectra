@echo off
rem Spectra own-stems live2 (train/STEMS.md, "live2"): two fine-tunes of live1 final, one after the other, aimed at
rem what live1 does worse than SpectraGateV11 when measured fairly: real songs (-0.7 dB), mostly synth and drums,
rem with the drums' hats sliding into synth. Both: SpectraGateV11 as the teacher on ALL five lanes and on real
rem songs too (--guard-lanes all --guard-real), real songs in training at last (real_song 0.15; live1 had none),
rem an extra loss on the drum lane's 6-16 kHz (--hat-loss 0.5), and checks scored after 3 s of warm-up the way a
rem stream runs (--valid-warm, the default for a causal model), with the guard's and live1's scores logged first.
rem   live2a: no look-ahead (46 ms of latency, as live1)
rem   live2b: the same plus 4 frames of look-ahead in the first block (--ahead 4: 93 ms of latency)
rem 30,000 steps at 1e-4 each (~6.7 h at 0.8 s a step). After each: renders the 24 songs (last weights and best.pt),
rem a page app / live1 final / the run's final, the measurements and MUSDB18-HQ for the final weights. Last, a
rem page live2a vs live2b. Started 2026-12-07 (the owner: "Yes, start live2").
rem The task "Spectra stems live2" also starts it at boot and every 30 min: a run resumes from its checkpoint, a
rem finished phase is skipped (markers in each train.log), and once C:\stems-runs\live2.log says "all done" a
rem start does nothing. Stop it: create C:\stems-runs\live2a\PAUSE (or live2b), or end the python processes and
rem disable the task.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set INIT=C:\stems-runs\live1f\best.pt
set GUARD=C:\stems-runs\v11f\best.pt
set STEPS=30000
set OUT=C:\stems-listen
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
set METRICS=C:\musdb-eval\.venv\Lib\site-packages\museval\metrics.py
set LOG=C:\stems-runs\live2.log
cd /d D:\stems-clean\spectra\train
if exist %LOG% findstr /C:"all done" %LOG% >nul && goto end
rem The task also repeats every 30 min (a restart that skipped the boot trigger): never a second trainer.
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*train_stems.py*stems-runs\live2*' }) { exit 1 } else { exit 0 }"
if errorlevel 1 goto end
echo %date% %time% start >> %LOG%
call :one live2a 0
if errorlevel 1 goto end
call :one live2b 4
if errorlevel 1 goto end
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-live2bf --ref %OUT%\listen-stems-live2af --ours %OUT%\listen-new-live2bf --ref %OUT%\listen-new-live2af --ref-label live2a-final --out %OUT%\listen-live2a-vs-live2b --label live2b-final >> %LOG% 2>&1
echo %date% %time% all done >> %LOG%
goto end

:one
set R=%1
set RUN=C:\stems-runs\%1
set AHEAD=%2
if not exist %RUN% mkdir %RUN%
if exist %RUN%\train.log findstr /C:"post done" %RUN%\train.log >nul && exit /b 0
if exist %RUN%\train.log findstr /C:"training done" %RUN%\train.log >nul && goto post
echo %date% %time% %R% start >> %LOG%
echo %date% %time% start >> %RUN%\train.log
set TRIES=0
:train
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --init %INIT% --causal --context 256 --ahead %AHEAD% --steps %STEPS% --lr 1e-4 --warmup 500 --device cuda --threads 4 --workers 6 --save-minutes 10 --guard %GUARD% --guard-weight 0.5 --guard-lanes all --guard-real --hat-loss 0.5 --mix-config "horn_weight=1.5,horn_with_vocals=0.3,horn_mute=0.3,edm_vocals=0.25,edm_contrast=0.3,real_song=0.15" --realsong-clips 24 --realsong-weight 0.5 --hat-weight 0.2 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3,ccmixter-synth=5,rendered-instruments=2" >> %RUN%\train.log 2>&1
set CODE=!errorlevel!
if !CODE! equ 0 goto trained
set /a TRIES+=1
echo %date% %time% trainer exited with !CODE!, try !TRIES! >> %RUN%\train.log
if !TRIES! geq 10 exit /b 1
timeout /t 60 /nobreak > nul
goto train
:trained
echo %date% %time% training done >> %RUN%\train.log
:post
echo %date% %time% %R% rendering >> %LOG%
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-stems-%R%f --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-new-%R%f --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-stems-%R% --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-new-%R% --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-%R%f --app %APP% --also %OUT%\listen-stems-live1f --ours %OUT%\listen-new-%R%f --app %APPNEW% --also %OUT%\listen-new-live1f --splitter hs-last --label %R%-final --also-label live1-final --out %OUT%\listen-app-live1f-%R%f >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
set M=--model "%R%f=%OUT%\listen-stems-%R%f,%OUT%\listen-new-%R%f" --model "%R%=%OUT%\listen-stems-%R%,%OUT%\listen-new-%R%" --model "live1f=%OUT%\listen-stems-live1f,%OUT%\listen-new-live1f" --model "v11f=%OUT%\listen-stems-v11f,%OUT%\listen-new-v11f"
%PY% tools\drum_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
for %%m in (%R%f %R%) do (
  %PY% tools\lane_dips.py --ours %OUT%\listen-stems-%%m --app %APP% --json %RUN%\dips_%%m.json > %RUN%\dips_%%m.txt 2>&1
  %PY% tools\lane_bands.py %OUT%\listen-stems-%%m --json %RUN%\bands_%%m.json > %RUN%\bands_%%m.txt 2>&1
)
set TN="v11f=%OUT%\listen-new-v11f,live1f=%OUT%\listen-new-live1f,%R%f=%OUT%\listen-new-%R%f"
set TH="v11f=%OUT%\listen-stems-v11f,live1f=%OUT%\listen-stems-live1f,%R%f=%OUT%\listen-stems-%R%f"
%PY% tools\lane_timeline.py "In The Cold" %TH% %APP% 250,8000 > %RUN%\timeline_in_the_cold.txt 2>&1
%PY% tools\lane_timeline.py "One Chance" %TN% %APPNEW% 250,16000 > %RUN%\timeline_one_chance.txt 2>&1
%PY% tools\lane_timeline.py "Doo Bop" %TN% %APPNEW% 250,8000 > %RUN%\timeline_doo_bop.txt 2>&1
%PY% tools\lane_timeline.py "Fight For" %TH% %APP% 250,8000 > %RUN%\timeline_fight.txt 2>&1
echo %date% %time% measured, MUSDB18-HQ >> %RUN%\train.log
%PY% -u tools\bench_musdb.py run --ckpt %RUN%\checkpoint.pt --musdb C:\musdb18hq --metrics %METRICS% --json %RUN%\musdb-%R%f.json --workers 3 > %RUN%\musdb-%R%f.txt 2>&1
echo %date% %time% post done >> %RUN%\train.log
echo %date% %time% %R% done >> %LOG%
exit /b 0

:end
endlocal
