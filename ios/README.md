# Spectra for iPhone

The same analyser as the Android and Windows builds, rebuilt for iOS 26 and
later. The interface is iOS's own Liquid Glass, and the engine is a Swift port
of the shared Kotlin engine, checked against it.

```
ios/
├─ SpectraCore/      Swift package: the engine. Builds and tests on the Mac, no simulator.
│  ├─ Sources/SpectraCore    dsp/, dsp/nes, audio/, paint/, settings/: same files as the Kotlin;
│  │                         dsp/Tempo*: the tempo and the beat (iPhone first, from tools/tempo)
│  ├─ Sources/SpectraStems   stems/: the stem separator and synth splitter, on ONNX Runtime;
│  │                         gate/: SpectraGate over a playing file, separated ahead of the playhead
│  └─ Tests/                 every class against the Kotlin engine's own results (fixtures)
├─ Spectra/          the app: capture, the analysis loop, the SwiftUI pages and painters
├─ SpectraBroadcast/ the screen-broadcast extension: iOS's only route to other apps' sound
├─ Shared/           the App Group ring the extension and the app share
├─ Vendor/onnxruntime/ ONNX Runtime 1.24.2 for the stems, kept here: Microsoft's package went away
├─ tools/            the app icon (from tools/launcher-icon.py), the stem-model build phase, and
│                     spectragate-model.sh: SpectraGate (Spectra's own stem model) from ~/stems-models
│                     into the bundle; not in git (the model is not public)
├─ project.yml       XcodeGen: `cd ios && xcodegen` regenerates Spectra.xcodeproj
└─ PORTING.md        the rules that keep the Swift engine and the Kotlin one in step
```

## Tempo

The player bar shows the tempo of whatever is heard, with a light that flashes
on the beat and the other count (half or double time) small beside it; tapping
it opens the tempo over time, the beats of the bar (3 or 4 boxes, the one
heard now lit; tap on the 1 to set it) and a button to show the other count
instead.
Spectra counts the way DJs do (drum & bass 174, dubstep 140, hip-hop 90). Live
(the mic, other apps) it reads the newest 8 s every half second; a file is read
whole in the background (about 4 s for a song), so its tempo curve and every
beat are known ahead. "No steady beat" for speech, free tempo or a held sound.
Signal maths only, no model: the method and its measurements are in
`tools/tempo/README.md` (GiantSteps 95 %, GTZAN 92 %, Ballroom 95 % right up to
an octave).

## Settings: Simple and Advanced

Settings has two modes, switched at its top. **Simple** is for people who don't
make music: a few choices in everyday words (Detail, Movement, Compare with
Spotify or Apple Music, Battery saver…), each of which sets the numbers
underneath it. **Advanced** is every number, as on Android and Windows. Both
edit the same settings: a number changed in Advanced still applies in Simple,
where its choice reads "Custom". A fresh install starts in Simple, and the
welcome tour asks "Do you make or mix music?"; an install from before keeps
Advanced. The mappings are in `SpectraCore/settings/Settings.swift`
(`SimpleDetail`, `SimpleMovement`, `SimpleSmoothness`, `LoudnessReference`).
iPhone only for now.

## Build and run

```bash
cd ios && xcodegen        # after editing project.yml (brew install xcodegen)
open Spectra.xcodeproj    # pick an iPhone simulator, ▶ Run
```

The engine on its own:

```bash
cd ios/SpectraCore && swift test
```

After any change to the Kotlin engine, regenerate the reference results and rerun:

```bash
export JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home"
./gradlew :desktop:iosFixtures && (cd ios/SpectraCore && swift test)
```

## Where the sound comes from

- **Microphone.** Uses iOS's measurement mode (no gain control or noise
  suppression), and records stereo on iPhones whose built-in mics can.
- **Audio file.** Played through Spectra and heard at the output unit, so what
  is analysed is exactly what plays. This is the clean digital signal that
  Android's device-audio capture gives, and the one oscilloscope music needs.
- **Other apps.** iOS lets an app hear other apps only inside a
  screen-broadcast extension. `SpectraBroadcast` passes the app audio to the
  app through a file in the App Group. DRM-protected audio such as Apple Music
  arrives as silence. Broadcast extensions don't run in the simulator, so this
  path is only testable on a real iPhone.

iOS has no counterpart to the Android build's notification graph, floating
overlay or widget, and an iPhone app cannot update itself.

## On a real iPhone

```bash
ios/tools/run-on-iphone.sh
```

builds a release, signs it with the Apple ID's team, installs it on the iPhone
on the cable and starts it. Free Apple ID signing works, but an install stops
launching after 7 days: run the script again to renew it.

Once per Mac and Apple ID:

1. On the iPhone: Settings → Privacy & Security → Developer Mode on. The switch
   only appears after a Mac's developer tools have asked for it;
   `idevicedevmodectl reveal` (libimobiledevice) does that.
2. Xcode → Settings → Apple Accounts → Sign In…, then the Personal Team →
   Manage Certificates… → + → Apple Development. The script reads the team ID
   from that certificate, so it is never written into the project.
3. Register the App Group: open `Spectra.xcodeproj`, and on Signing &
   Capabilities pick the team for **both** targets. Xcode's editor registers
   `group.com.n3d.spectra`; `xcodebuild -allowProvisioningUpdates` alone makes
   profiles with an empty group list. Then `git checkout` the project file, which
   Xcode has just rewritten with the team ID in it.
4. After the first install: Settings → General → VPN & Device Management →
   the Apple ID → Trust.
