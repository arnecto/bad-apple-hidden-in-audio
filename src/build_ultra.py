"""Ultrasound variant: 96 kHz file, picture in 23-46.5 kHz (inaudible),
10 pictures per second, the music itself left untouched.

Same pipeline and video layout as build.py, with these settings.
Usage: python3 build_ultra.py SRC_MP4 OUT_DIR [--start S --end E] [--name NAME]
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
core.SR = 96000
import build

SR = 96000
build.SR = SR
build.PAGE = float(os.environ.get("PAGE", 0.10))
build.F_LO, build.F_HI = 23000.0, 46500.0
build.MUSIC_CUT = None                # music untouched
build.REL_DB = float(os.environ.get("REL_DB", -35.0))                 # picture RMS vs music RMS (plain, not A-weighted)
build.LEVEL_NAME = "plain RMS"
build.LEVEL_FN = lambda x: 10 * np.log10(np.mean(np.asarray(x) ** 2) + 1e-30)
build.SYN_WIN, build.SYN_HOP = int(os.environ.get("SYN_WIN", 256)), int(os.environ.get("SYN_HOP", 32))
build.F_TOP = SR / 2
build.PANEL_W = 1410                  # 2 pages x 705 px; band is 529 px tall -> 4:3
build.DISP_WIN, build.DISP_HOP, build.DISP_FFT = 256, 12, 1024
build.INSET_W, build.INSET_H, build.INSET_PAD = 400, 300, 90
build.TICKS_KHZ = [0, 10, 20, 30, 40]
build.AAC_ARGS = ["-b:a", "1000k", "-cutoff", "47000"]  # encoder caps it near 700k
build.STRIP_LEN = 4.0


def info_lines():
    return [
        "Left: live spectrogram of this",
        "file's audio (96 kHz). It is computed",
        "from the sound, not from video frames.",
        "",
        f"Picture: {build.F_LO/1000:.0f}–{build.F_HI/1000:.1f} kHz (ultrasound,",
        f"inaudible), {1/build.PAGE:.0f} frames/s, {build.COLS}×{build.ROWS} grid.",
        "Music: the original song, untouched.",
        "Human hearing ends near 20 kHz.",
        "",
        "Black = loud, white = silence.",
        "Even louder (the music): red, yellow.",
    ]


build.info_lines = info_lines

if __name__ == "__main__":
    build.main()
