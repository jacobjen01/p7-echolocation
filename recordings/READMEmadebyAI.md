# pingcheck: check ultrasonic pings with an AudioMoth

`pingcheck.py` records sound from an AudioMoth at 384 kHz and checks the
frequency of the pings from an ultrasonic transducer (about 50 kHz).

## Why Audacity stopped at 24 kHz

On Windows, programs normally *share* the microphone. Shared sound goes
through the Windows mixer, which runs at 48 kHz. A recording at 48 kHz can
only hold sounds up to half of that, 24 kHz. Everything higher is thrown away,
even if the program then saves the file as "384 kHz".

This tool uses **WASAPI exclusive mode**, which takes the microphone for
itself and skips the mixer. It was tested on this PC:

| How it was recorded | What `check` found |
|---|---|
| exclusive mode (`record`) | REAL: sound all the way up to 192 kHz |
| shared (MME, like Audacity) | CONVERTED: cuts off at 22.8 kHz |

Audacity can't use exclusive mode, so record with this tool. You can still
**open** the recorded WAV files in Audacity and look at them there.

## 1. Install (once)

1. Install Python from <https://www.python.org/downloads/>. On Windows, tick
   **"Add python.exe to PATH"** on the first screen of the installer.
2. Open a terminal in this folder:
   - **Windows:** open the folder in File Explorer, click the address bar,
     type `cmd` and press Enter.
   - **macOS:** right-click the folder in Finder and choose
     **New Terminal at Folder**.
3. Install the packages the tool needs:

   ```
   pip install -r requirements.txt
   ```

   On macOS, type `pip3` and `python3` wherever this guide says `pip` and `python`.
4. Optional: check that the maths works. You don't need the AudioMoth for this.

   ```
   python pingcheck.py selftest
   ```

   It should end with `selftest ok`.

## 2. Before every session

- Plug in the AudioMoth. It should be running the USB microphone firmware and
  set to 384 kHz in the AudioMoth Live app.
- **Close AudioMoth Live and Audacity.** While they are open they can hold on to
  the microphone, and exclusive mode will then fail.

## 3. The commands

### `devices`: find the AudioMoth and test what works

```
python pingcheck.py devices
```

This lists every microphone, then shows a table of the ways to open the
AudioMoth. The last column is the one that matters: **"yes, untouched"**
means real 384 kHz audio, and **"NO"** means the system converts the audio
first. At the end it prints the **BEST OPTION**, which `record` will use.

If it says PROBLEM, follow the advice it prints. On Windows, tick *Allow
applications to take exclusive control* under *Sound settings > Recording >
AudioMoth > Properties > Advanced*. On macOS, set 384,000 Hz in *Audio MIDI
Setup*.

### `record`: record a WAV file

```
python pingcheck.py record
python pingcheck.py record --seconds 10 --out pings.wav
```

It counts down 15 seconds first, so you can step away and be quiet
(`--delay 0` skips the countdown, `--delay 30` waits longer). Then it records
5 seconds unless you give `--seconds`, saves a WAV file with 384000 Hz in its
header, and runs `check` on it automatically.

### `check`: is the high-frequency sound real?

```
python pingcheck.py check pings.wav
```

This ignores the number in the file header and looks at what is actually in
the sound:

- **REAL**: no sudden cutoff, so the file really contains high frequencies.
- **CONVERTED**: the sound stops dead at about 20 to 24 kHz. The file went
  through 48 kHz somewhere and the ultrasound is gone. It tells you what to
  change.

A good test is to jingle keys near the AudioMoth while recording. In a real
file, the spectrogram from `analyse` shows the keys reaching far above 50 kHz.

### `analyse`: pictures and ping detection

```
python pingcheck.py analyse pings.wav
```

This runs `check` first, then:

- saves `pings_spectrogram.png`, a picture of time (left to right) against
  frequency (bottom to top). Brighter means louder. Each ping shows up as a
  short bright mark.
- saves `pings_spectrum.png`, which shows how loud each frequency is. The
  strongest peak is marked and labelled in kHz.
- finds each ping and prints a table: when it starts, how long it lasts, its
  frequency, how loud it is, and the time until the next ping starts.
- ends with a one-line verdict, for example
  `VERDICT: 50 pings found at 49.6 kHz, every 100 ms. This matches the transducer.`

Settings you can change if the result looks wrong:

| Option | What it does | Default |
|---|---|---|
| `--threshold 8` | Lower it to catch fainter pings, raise it if noise counts as pings | 15 dB |
| `--merge 50` | Join echoes onto their ping (raise it if you see extra "pings" shortly after each real one) | 20 ms |
| `--fmin 30` | Ignore everything below this frequency (voices, fans, clicks) | 20 kHz |
| `--show 200` | Number of pings to list | 50 |

### `reference`: separate the ping from background noise

```
python pingcheck.py reference quiet.wav pings.wav
```

Give it two recordings made the same way: one without pings, one with pings.
It then:

- lists **steady tones** (thin electronic whines) and says whether each one
  was already there, or only appears while the board runs.
- lines up every ping exactly and **averages** them into one clean
  "reference ping". The ping is identical each time, so it adds up, while
  random noise cancels out. 60 pings make the noise about 18 dB quieter.
- prints the reference ping's length, how its pitch moves, its strongest
  frequency after the background is subtracted, and a pitch-over-time list.
- saves `pings_reference.wav` (the averaged ping, to compare future
  recordings with) and `pings_reference.png` (waveform, pitch over time, and
  the ping's spectrum against the background).

**How to record for it:**

1. Set up once and don't touch anything between recordings: same distance
   (1 m, transducer pointing at the AudioMoth), same gain, same cables.
2. Run the laptop on battery (charger unplugged). Chargers can put electrical
   noise on the USB cable. Keep the USB cable away from the driver board's wires.
3. Record about a minute each, staying still and quiet:
   - `quiet_off.wav`: board switched off (room + AudioMoth + PC only)
   - `quiet_idle.wav`: board powered but not pinging, if it can do that
   - `pings_1s.wav`: board pinging every second
   ```
   python pingcheck.py record --seconds 60 --out quiet_off.wav
   ```
4. Compare:
   - `reference quiet_off.wav pings_1s.wav` shows everything the board adds.
   - `reference quiet_idle.wav pings_1s.wav` shows only what the pinging adds.

## 4. If USB doesn't work: the SD-card fallback

If `devices` can't find a mode marked "yes, untouched", you can't get true
384 kHz audio over USB on that computer. Instead:

1. Flash the AudioMoth with the standard firmware, set it to 384 kHz with the
   AudioMoth Configuration App, and let it record to its SD card.
2. Copy the WAV files to the computer.
3. Run `python pingcheck.py analyse <file>.wav` on them. The sample rate is
   read from each file, so this works the same way.

## Related

`seesound.py` shows a live spectrogram from the AudioMoth, also in exclusive
mode. It needs `pip install pyqtgraph PyQt6`.
