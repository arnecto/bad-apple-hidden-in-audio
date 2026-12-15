# Bad Apple!! hidden in its own song

This is the original **Bad Apple!!** song with the shadow-art animation drawn into its
**spectrogram**. Play the file and you hear the song. Look at the sound in a spectrogram
and you see the dance.

There are two versions:

| | 4 fps version | Ultrasound version |
|---|---|---|
| File | 44.1 kHz | 96 kHz |
| Where the picture is | 11–20.5 kHz | 23–46.5 kHz (above human hearing) |
| Pictures per second | 4 | 10 |
| Grid | 48 × 36 | 48 × 36 |
| What happens to the music | kept as is below 10.5 kHz, the quiet "air" above it is replaced by the picture | untouched |
| Picture level | 40 dB below the music (A-weighted) | 35 dB below the music (RMS) |
| Can you hear it? | a faint high hiss, the song sounds slightly duller at the top | no |
| Match with the video (IoU, whole song) | 0.93 shapes / 0.91 background | 0.95 shapes / 0.93 background |

![4 fps version](docs/still_4fps.jpg)
![Ultrasound version](docs/still_ultrasound.jpg)

The audio and the spectrogram videos are in the **Releases** of this repository, not in the
code. The hidden picture survives only in those files: YouTube, Telegram and most messengers
re-encode audio and cut everything above about 16–20 kHz, which removes it.

## See it yourself in Audacity

1. Open the FLAC (or WAV) in Audacity.
2. Click the track name, then **Spectrogram** (or **Multi-view**), then **Spectrogram Settings…**
3. Use these settings:

| Setting | 4 fps version | Ultrasound version |
|---|---|---|
| Scale | Linear | Linear |
| Min frequency | 10000 Hz | 22000 Hz |
| Max frequency | 21000 Hz | 48000 Hz |
| Window size | 256 | 256 |
| Window type | Hann | Hann |
| Zero padding factor | 4 | 4 |
| Scheme | Inverse grayscale (loud = black, like the video) | same |
| Gain / Range | start at 20 dB / 60 dB, then adjust until the shapes are crisp | same |

4. Make the track tall and zoom in so that about **0.5 s** fills the window for the 4 fps
   version, or about **0.2 s** for the ultrasound version. Each picture is 0.25 s (or 0.1 s)
   wide and they follow one after another from the start of the file.

The ultrasound version needs the project rate to be 96000 Hz, otherwise Audacity cannot show
anything above 22 kHz. It is set automatically when the 96 kHz file is the first one you open.

The spectrogram videos in the release look cleaner than Audacity: they use the same window,
a fixed colour scale, and a sweep display where each picture stays in place while it is drawn.

## How it works

1. The song is decoded and, for the 4 fps version, the music above 10.5 kHz is removed with
   a smooth edge. The source audio is empty above 16 kHz anyway.
2. Each video frame is reduced to a 48 × 36 black-and-white grid. Dark pixels become sound,
   light pixels become silence, so the spectrogram draws loud as black.
3. The pictures are laid out along time, one picture every 0.25 s (or 0.1 s). Each column of
   a picture uses the video frame of the moment that column is played (a rolling shutter),
   so the picture under the cursor is always current.
4. A short-time Fourier transform target is built from these grids and turned into sound with
   Griffin-Lim (40 iterations, STFT window 256, hop 32), then band-passed and mixed with the
   music at a fixed level.
5. The mix is encoded and decoded again, and the spectrogram video is computed **from the
   decoded audio**, never from the video frames.

### Why not more frames per second?

A sound cannot be short in time and narrow in frequency at once. The number of picture cells
you can draw per second is roughly the width of the frequency band in hertz. 11–20.5 kHz
gives room for about 48 × 36 cells four times a second. The ultrasound band is about 2.5
times wider, so it fits 10 pictures per second. A wider band in the audible range would mean
cutting into the music.

### How the match is measured

The picture is read back from the spectrogram of the decoded file and averaged onto the same
48 × 36 grid. A cell counts as dark if it is louder than 20 dB under the picture level, which
is what reads darker than mid-gray in the video. IoU is computed for the dark cells (shapes)
and the light cells (background). The untouched song scores 0.31 on the same test.
Full numbers are in [docs/report_4fps.json](docs/report_4fps.json) and
[docs/report_ultrasound.json](docs/report_ultrasound.json).

## Run it

You need Python 3.10 or newer, [ffmpeg](https://ffmpeg.org/) on your PATH, and your own copy
of the Bad Apple!! PV as an MP4 with sound (30 fps). It is not included here.

```
pip install -r requirements.txt

# 4 fps version, about 10 minutes for the whole song
python src/build.py bad_apple.mp4 out/4fps --name full

# ultrasound version, about 25 minutes
python src/build_ultra.py bad_apple.mp4 out/ultrasound --name ultra_full

# a quick 10-second test
python src/build.py bad_apple.mp4 out/test --start 58 --end 68 --name test
```

Each run writes a FLAC, a 24-bit WAV, the AAC audio, a 1920 × 1080 spectrogram video, a
`report_*.json` with the measurements and optional stills (`--stills 30 63.3`).

| File | What it does |
|---|---|
| `src/core.py` | picture grid, time–frequency target, Griffin-Lim, measurement |
| `src/build.py` | the 4 fps version: audio, encoding, measurement, video |
| `src/build_ultra.py` | the ultrasound version: same pipeline with 96 kHz settings |

## Credits

"Bad Apple!!" feat. nomico by Alstroemeria Records, arranged from the Touhou Project music by
ZUN. The shadow-art PV is by Anira. This repository contains only code; the song and the
video belong to their authors.
