# echo_core

The fixed signal-processing front-end. It turns one ping (7 microphone recordings) into an echo image of 64 directions x 512 range bins. Training (`machine_learning/`) and the ROS inference node both use it, so the robot builds images exactly the way the network was trained on.

```python
from echo_core.frontend import ping_to_image
<<<<<<< HEAD
image = ping_to_image(audio, mic_offsets, temperature_c)  # int16 [7, n] -> float32 [64, 512]
=======
image = ping_to_image(audio, temperature_c)  # int16 [7, n] -> float32 [64, 512]
>>>>>>> 854fe103c699c3f48e062fe77b3dbf07ab76bab3
```

How it works is described at the top of `frontend.py`. All settings, including the microphone positions, are in `config.py`.

## Install

From the repository root:

```
pip install -e echo_core
python -m pytest echo_core/tests
```

`-e` means changes to the code take effect without installing again.

## Before real use

The array is not built yet, so three things are placeholders:

1. `MIC_POSITIONS_M` in `config.py`: an ideal 20 cm ring. Replace with measured positions. 1 mm of error is about 3 µs of timing error.
2. `MIC_DELAY_CORRECTION_S`: zeros. Point the array straight at a flat wall 1-2 m away and record. For each microphone, the difference between the measured and the expected wall echo time goes here.
3. `chirp_template.npy`: one chirp recorded by one microphone. Each microphone hears the direct chirp from a different angle, so one template per microphone, averaged over about 100 pings into open space, will sync better and remove more of the direct chirp.

Check the first array recordings for clipping (samples at -32768 or 32767). A clipped direct chirp cannot be subtracted cleanly.

Measured so far: on the single-microphone recording `recordings/data/pings_2m_wallbounce.wav`, the matched filter finds clear echoes about 25 dB above the noise, the same on every ping. In simulation, a point echo lands in the right pixel. The beamforming artefacts (bright spots in other directions) are 7-9 dB below the real echo. That is expected with 7 microphones far apart, and the network learns to reject them.
