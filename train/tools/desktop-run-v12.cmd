@echo off
rem Spectra own-stems v12 (train/STEMS.md, "v12"): a fine-tune of SpectraGateV11, the file model, aimed at vocals and
rem synth handing the sound back and forth (live2a's vocals 37 %% of the vocal band against the app's 50 %%; One
rem Chance's two lanes swap 17.5 times a minute, the app 10). New:
rem   - leads on the vocal's own melody (vocal_lead 0.6 of catalog examples whose vocal sings a clear line; 35 %% of
rem     them answer the phrases instead of doubling them): ownstems/melody.py, Mixer._vocal_lead
rem   - 8 s examples instead of 4: more of the line to follow
rem   - those examples train on the truth alone; V11 stays the teacher on all lanes everywhere else, real songs too
rem   - live2's recipe besides: real songs 0.15, the hat loss, horns, EDM-processed vocals with a formant lead
rem   - a held-out check of vocals and synth on the same notes (--vlead-clips: vlead_vocals_sdr, vlead_synth_sdr)
rem 30,000 steps at 1e-4 (~8 h at 0.95 s a step). Then renders the 24 songs (last weights and best.pt), a page
rem app / V11 / v12 final, a page V11 vs v12 final, the measurements against V11 and MUSDB18-HQ for the final weights.
rem The task "Spectra stems v12" starts it at the time the owner picked, at boot and every 30 min: it resumes from
rem its checkpoint, skips a finished phase (markers in train.log), and does nothing once v12.log says "all done".
rem Stop it: create C:\stems-runs\v12\PAUSE, or end the python processes and disable the task.
setlocal EnableDelayedExpansion
set OPENBLAS_NUM_THREADS=1
set PYTHONIOENCODING=utf-8
set PY=D:\synthsplit\spectra\train\.venv\Scripts\python.exe
set BASE=C:\stems-runs\v11f\best.pt
set STEPS=30000
set OUT=C:\stems-listen
set APP=D:\synthsplit\hardstyle-renders
set APPNEW=D:\synthsplit\new-music-renders
set METRICS=C:\musdb-eval\.venv\Lib\site-packages\museval\metrics.py
set LOG=C:\stems-runs\v12.log
set R=v12
set RUN=C:\stems-runs\v12
cd /d D:\stems-clean\spectra\train
if exist %LOG% findstr /C:"all done" %LOG% >nul && goto end
rem The task also repeats every 30 min (a restart that skipped the boot trigger): never a second trainer.
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -like '*train_stems.py*stems-runs\v12*' }) { exit 1 } else { exit 0 }"
if errorlevel 1 goto end
if not exist %RUN% mkdir %RUN%
if exist %RUN%\train.log findstr /C:"training done" %RUN%\train.log >nul && goto post
echo %date% %time% start >> %LOG%
echo %date% %time% start >> %RUN%\train.log
set TRIES=0
:train
%PY% train_stems.py --root D:\stems-clean --out %RUN% --resume --init %BASE% --seconds 8 --steps %STEPS% --lr 1e-4 --warmup 500 --device cuda --threads 4 --workers 6 --save-minutes 10 --guard %BASE% --guard-weight 0.5 --guard-lanes all --guard-real --hat-loss 0.5 --mix-config "horn_weight=1.5,horn_with_vocals=0.3,horn_mute=0.3,edm_vocals=0.25,edm_contrast=0.3,real_song=0.15,vocal_lead=0.6" --realsong-clips 24 --realsong-weight 0.5 --hat-weight 0.2 --vlead-clips 24 --vocal-weights "vocalset=6,ccmixter=10,ccmixter-parts=4,guitar-techs=3,guitarset=3,ccmixter-synth=5,rendered-instruments=2" >> %RUN%\train.log 2>&1
set CODE=!errorlevel!
if !CODE! equ 0 goto trained
set /a TRIES+=1
echo %date% %time% trainer exited with !CODE!, try !TRIES! >> %RUN%\train.log
if !TRIES! geq 10 goto end
timeout /t 60 /nobreak > nul
goto train
:trained
echo %date% %time% training done >> %RUN%\train.log
:post
echo %date% %time% rendering >> %LOG%
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-stems-%R%f --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\checkpoint.pt --out %OUT%\listen-new-%R%f --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\training_songs_hardstyle\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-stems-%R% --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
for %%f in (D:\new_music\*.mp3) do %PY% tools\separate.py --ckpt %RUN%\best.pt --out %OUT%\listen-new-%R% --device cuda --subtype PCM_16 "%%f" >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-%R%f --app %APP% --also %OUT%\listen-stems-v11f --ours %OUT%\listen-new-%R%f --app %APPNEW% --also %OUT%\listen-new-v11f --splitter hs-last --label %R%-final --also-label V11 --out %OUT%\listen-app-v11f-%R%f >> %RUN%\render.log 2>&1
%PY% tools\compare_listen.py --ours %OUT%\listen-stems-%R%f --ref %OUT%\listen-stems-v11f --ours %OUT%\listen-new-%R%f --ref %OUT%\listen-new-v11f --ref-label V11 --out %OUT%\listen-v11f-vs-%R%f --label %R%-final >> %RUN%\render.log 2>&1
echo %date% %time% renders done, measuring >> %RUN%\train.log
set M=--model "%R%f=%OUT%\listen-stems-%R%f,%OUT%\listen-new-%R%f" --model "%R%=%OUT%\listen-stems-%R%,%OUT%\listen-new-%R%" --model "v11f=%OUT%\listen-stems-v11f,%OUT%\listen-new-v11f"
%PY% tools\drum_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\drum_where.json > %RUN%\drum_where.txt 2>nul
%PY% tools\synth_where.py --app %APP% --app %APPNEW% %M% --json %RUN%\synth_where.json > %RUN%\synth_where.txt 2>&1
for %%m in (%R%f %R% v11f) do (
  %PY% tools\lane_dips.py --ours %OUT%\listen-stems-%%m --app %APP% --json %RUN%\dips_%%m.json > %RUN%\dips_%%m.txt 2>&1
  %PY% tools\lane_bands.py %OUT%\listen-stems-%%m --json %RUN%\bands_%%m.json > %RUN%\bands_%%m.txt 2>&1
)
set TN="v11f=%OUT%\listen-new-v11f,%R%=%OUT%\listen-new-%R%,%R%f=%OUT%\listen-new-%R%f"
set TH="v11f=%OUT%\listen-stems-v11f,%R%=%OUT%\listen-stems-%R%,%R%f=%OUT%\listen-stems-%R%f"
%PY% tools\lane_timeline.py "In The Cold" %TH% %APP% 250,8000 > %RUN%\timeline_in_the_cold.txt 2>&1
%PY% tools\lane_timeline.py "One Chance" %TN% %APPNEW% 250,16000 > %RUN%\timeline_one_chance.txt 2>&1
%PY% tools\lane_timeline.py "Doo Bop" %TN% %APPNEW% 250,8000 > %RUN%\timeline_doo_bop.txt 2>&1
%PY% tools\lane_timeline.py "Fight For" %TH% %APP% 250,8000 > %RUN%\timeline_fight.txt 2>&1
echo %date% %time% measured, MUSDB18-HQ >> %RUN%\train.log
%PY% -u tools\bench_musdb.py run --ckpt %RUN%\checkpoint.pt --musdb C:\musdb18hq --metrics %METRICS% --json %RUN%\musdb-%R%f.json --workers 3 > %RUN%\musdb-%R%f.txt 2>&1
echo %date% %time% post done >> %RUN%\train.log
echo %date% %time% all done >> %LOG%
:end
endlocal
