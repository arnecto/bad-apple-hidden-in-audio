"""Build the altered song and the spectrogram video.

Usage:
  python3 build.py SRC_MP4 OUT_DIR [--start S --end E] [--name NAME]

Steps:
  1. decode the song, remove the music above ~10.5 kHz (it is quiet there),
  2. draw Bad Apple into 11-20.5 kHz with Griffin-Lim, 40 dB quieter than the
     music (A-weighted), mix,
  3. encode AAC 320k with a 20.8 kHz cutoff, decode it back,
  4. render a sweep spectrogram from the DECODED audio (never from the video
     frames), mux it with the same AAC stream,
  5. measure IoU of the picture read back from the decoded audio.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
from scipy.io import wavfile
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import (SR, FPS, Layout, load_gray, masks_on_grid, target_tf, make_sft,
                  griffin_lim, bandpass, carve_above, a_weight_db, measure)

# ---- parameters -------------------------------------------------------------
PAGE = 0.25            # seconds per picture (4 pictures per second)
COLS, ROWS = 48, 36    # picture grid drawn into the sound
F_LO, F_HI = 11000.0, 20500.0
MUSIC_CUT = 10500.0    # music is kept below this
REL_DB = -40.0
THR_BELOW_INK = 20.0   # IoU threshold, dB under the picture level         # picture level vs music, A-weighted
OUT_GAIN = 0.83        # -1.6 dB headroom (the source decodes above 0 dBFS)
SYN_WIN, SYN_HOP = 256, 32
CHUNK = 20.0           # seconds per Griffin-Lim chunk
XFADE = 0.25

W, H = 1920, 1080
PANEL_W = 1240         # two pages side by side, each 620 px -> picture is 4:3
DISP_WIN, DISP_HOP, DISP_FFT = 256, 16, 1024
F_TOP = SR / 2
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
INSET_W, INSET_H, INSET_PAD = 560, 420, 100   # reference video at the right
TICKS_KHZ = [0, 5, 10, 15, 20]
AAC_ARGS = ["-b:a", "320k", "-cutoff", "20800"]
STRIP_LEN = 20.0       # seconds of spectrogram prepared at once for the video
LEVEL_FN = a_weight_db # how REL_DB is measured
LEVEL_NAME = "A-weighted RMS"


def load_font(size):
    for f in (FONT, "DejaVuSans.ttf", "arial.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def info_lines():
    return [
        "Left: live spectrogram of this file's audio.",
        "It is computed from the sound, not from video frames.",
        "",
        f"Picture: {F_LO/1000:.0f}–{F_HI/1000:.1f} kHz, {1/PAGE:.0f} frames/s,",
        f"{COLS}×{ROWS} grid, {abs(REL_DB):.0f} dB quieter than the music.",
        f"Music below {MUSIC_CUT/1000:.1f} kHz is unchanged.",
        "Black = loud, white = silence.",
        "Even louder (the music): red, yellow.",
    ]


def run(cmd):
    subprocess.run(cmd, check=True)


def synth_picture(gray, n, t0, lay):
    """Picture signal for samples [t0*SR, t0*SR+n), chunked Griffin-Lim."""
    sft = make_sft(SYN_WIN, SYN_HOP)
    grid = masks_on_grid(gray, COLS, ROWS, gray.shape[2], gray.shape[1])
    out = np.zeros(n)
    step = int(CHUNK * SR); xf = int(XFADE * SR)
    pos = 0; k = 0
    while pos < n:
        a = max(0, pos - xf); b = min(n, pos + step)
        seg_n = b - a
        T = target_tf(lay, grid, sft, seg_n, t0=t0 + a / SR)
        y = griffin_lim(sft, T, seg_n, iters=40, seed=k)
        w = np.ones(seg_n)
        if a < pos:  # fade in over the overlap, previous chunk fades out
            r = np.linspace(0, 1, pos - a)
            w[: pos - a] = r
            out[a:pos] *= (1 - r)
        out[a:b] += y * w
        pos = b; k += 1
        print(f"  GL chunk {k}: {b/SR:.1f}s", flush=True)
    return bandpass(out, F_LO - 200, F_HI + 200, order=8)


def colormap(db, ink_db):
    """Fixed map for the whole video: paper white below ink_db-35, black at the
    picture's level, then black -> red -> yellow for louder (the music)."""
    v = np.clip((db - (ink_db - 38.0)) / 32.0, 0, 1)        # 0 white .. 1 black
    u = np.clip((db - (ink_db + 10.0)) / 40.0, 0, 1)          # clearly louder than ink
    g = (1 - v) ** 0.8
    rgb = np.stack([g, g, g], -1)
    hot = np.stack([np.clip(u * 2.2, 0, 1) * 0.95,
                    np.clip(u * 2.2 - 1.0, 0, 1) * 0.85,
                    np.clip(u * 2.2 - 1.8, 0, 1) * 0.6], -1)
    rgb = np.where((u > 0)[..., None], hot, rgb)
    return (rgb * 255).astype(np.uint8)


def spectro_strip(mono, t0, t_from, t_to, px_per_s, ink_db):
    """RGB strip (PANEL_H=H rows, one column per pixel time) from audio."""
    from scipy.signal import ShortTimeFFT
    from scipy.signal.windows import hann
    sft = ShortTimeFFT(hann(DISP_WIN, sym=False), hop=DISP_HOP, fs=SR, mfft=DISP_FFT,
                       scale_to="magnitude")
    i0 = max(0, int((t_from - t0) * SR) - DISP_WIN)
    i1 = min(mono.size, int((t_to - t0) * SR) + DISP_WIN)
    S = np.abs(sft.stft(mono[i0:i1]))
    tt = sft.t(i1 - i0) + t0 + i0 / SR
    # light smoothing of power (about 2 ms x 130 Hz) so the picture is not speckled
    from scipy.ndimage import uniform_filter
    db = 10 * np.log10(np.maximum(uniform_filter(S ** 2, size=(3, 5), mode="nearest"), 0) + 1e-18)
    # frequency -> rows (row 0 = top = F_TOP)
    fr = sft.f
    rows_f = (1 - np.arange(H) / (H - 1)) * F_TOP
    fi = np.interp(rows_f, fr, np.arange(fr.size))
    lo = np.floor(fi).astype(int); hi = np.minimum(lo + 1, fr.size - 1); w = fi - lo
    dbr = db[lo] * (1 - w)[:, None] + db[hi] * w[:, None]
    ncol = int(round((t_to - t_from) * px_per_s))
    tc = t_from + (np.arange(ncol) + 0.5) / px_per_s
    ci = np.clip(np.searchsorted(tt, tc), 0, tt.size - 1)
    return colormap(dbr[:, ci], ink_db)


def render_video(mono, t0, t_end, gray_full, out_mp4, m4a, ink_db, still_times):
    period = 2 * PAGE
    px_per_s = PANEL_W / period
    small = load_font(18)
    # static right column
    base = Image.new("RGB", (W, H), (245, 243, 238))
    d = ImageDraw.Draw(base)
    ox, oy = PANEL_W + INSET_PAD, 60
    IW, IH = INSET_W, INSET_H
    d.text((ox, 20), "Original video (for comparison only)", font=small, fill=(60, 60, 60))
    lines = info_lines()
    for i, s in enumerate(lines):
        d.text((ox, oy + IH + 30 + i * 30), s, font=small, fill=(40, 40, 40))
    # frequency ticks
    for khz in TICKS_KHZ:
        y = int((1 - khz * 1000 / F_TOP) * (H - 1))
        d.line([(PANEL_W, y), (PANEL_W + 8, y)], fill=(0, 0, 0), width=2)
        d.text((PANEL_W + 12, max(0, min(H - 24, y - 11))), f"{khz} kHz", font=small, fill=(0, 0, 0))
    base_np = np.array(base)

    n_frames = int(round((t_end - t0) * FPS))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{W}x{H}", "-r", str(int(FPS)), "-i", "-", "-i", m4a,
                           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium",
                           "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", "-shortest",
                           "-movflags", "+faststart", out_mp4], stdin=subprocess.PIPE)
    strip = None; strip_from = None; strip_len = STRIP_LEN
    stills = {}
    for i in range(n_frames):
        t = t0 + (i + 1) / FPS            # audio up to the end of this video frame
        if strip is None or t > strip_from + strip_len - 1e-6:
            strip_from = np.floor((t - period) / period) * period
            strip = spectro_strip(mono, t0, strip_from, min(strip_from + strip_len + period, t_end + period), px_per_s, ink_db)
        sweep0 = np.floor(t / period) * period
        x_cur = int((t - sweep0) * px_per_s)
        c_new = int(round((sweep0 - strip_from) * px_per_s))
        c_old = int(round((sweep0 - period - strip_from) * px_per_s))
        panel = np.empty((H, PANEL_W, 3), np.uint8)
        panel[:, :x_cur] = strip[:, c_new:c_new + x_cur]
        if c_old >= 0:
            panel[:, x_cur:] = strip[:, c_old + x_cur:c_old + PANEL_W]
        else:
            panel[:, x_cur:] = 255
        # audio before t0 does not exist in a segment render
        if t - period < t0:
            gap = int((t0 - (sweep0 - period)) * px_per_s) - PANEL_W
            if gap > x_cur:
                panel[:, x_cur:gap] = 255
        panel[:, max(0, x_cur - 2):x_cur + 1] = (30, 110, 255)
        frame = base_np.copy()
        frame[:, :PANEL_W] = panel
        fi = min(int(np.floor((t - 1 / FPS) * FPS)), gray_full.shape[0] - 1)
        orig = (gray_full[fi] * 255).astype(np.uint8)
        frame[oy:oy + IH, ox:ox + IW] = np.repeat(orig[..., None], 3, -1)
        ff.stdin.write(frame.tobytes())
        for st in still_times:
            if abs(t - st) < 0.5 / FPS:
                stills[st] = frame.copy()
    ff.stdin.close(); ff.wait()
    return stills


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--name", default="full")
    ap.add_argument("--stills", type=float, nargs="*", default=[])
    ap.add_argument("--reuse-audio", action="store_true", help="skip synthesis, use the m4a already in OUT_DIR")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "_tmp"); os.makedirs(tmp, exist_ok=True)
    t_start = time.time()

    # 1. decode
    src_wav = os.path.join(tmp, "src.wav")
    run(["ffmpeg", "-v", "error", "-y", "-i", a.src, "-vn", "-ac", "2", "-ar", str(SR), "-c:a", "pcm_f32le", src_wav])
    _, x = wavfile.read(src_wav); x = x.astype(np.float64)
    i0 = int(round(a.start * SR)); i1 = x.shape[0] if a.end is None else int(round(a.end * SR))
    x = x[i0:i1]; n = x.shape[0]; t0 = a.start; t_end = t0 + n / SR
    # video frames: 192x144 for the picture grid, 640x480 for the reference inset
    g192 = os.path.join(tmp, "g192.gray"); g640 = os.path.join(tmp, "g640.gray")
    run(["ffmpeg", "-v", "error", "-y", "-i", a.src, "-vf", "scale=192:144:flags=area,format=gray", "-f", "rawvideo", g192])
    run(["ffmpeg", "-v", "error", "-y", "-i", a.src, "-vf", f"scale={INSET_W}:{INSET_H}:flags=bicubic,format=gray", "-f", "rawvideo", g640])
    gray = load_gray(g192, 192, 144)
    gray640 = np.memmap(g640, dtype=np.uint8, mode="r").reshape(-1, INSET_H, INSET_W)

    class G:  # lazy float view of the inset frames
        shape = gray640.shape
        def __getitem__(self, i):
            return gray640[i].astype(np.float32) / 255.0

    lay = Layout(PAGE, COLS, ROWS, F_LO, F_HI)
    wav32 = os.path.join(tmp, "mix.wav")
    m4a = os.path.join(a.out, f"bad_apple_spectrogram_{a.name}.m4a")
    if a.reuse_audio:
        _, mix = wavfile.read(wav32); mix = mix.astype(np.float64)
        gain = float(np.sum(mix * x) / np.sum(x * x))
    else:
        # 2. music + picture
        print("carving music", flush=True)
        music = carve_above(x, MUSIC_CUT) if MUSIC_CUT else x.copy()
        lay = Layout(PAGE, COLS, ROWS, F_LO, F_HI)
        print("synthesizing picture", flush=True)
        pic = synth_picture(gray, n, t0, lay)
        mm = music.mean(1)
        pic *= 10 ** ((REL_DB - (LEVEL_FN(pic) - LEVEL_FN(mm))) / 20)
        mix = (music + pic[:, None]) * OUT_GAIN
        peak = np.abs(mix).max()
        if peak > 0.999:
            mix *= 0.999 / peak
        flac = os.path.join(a.out, f"bad_apple_spectrogram_{a.name}.flac")
        wav32 = os.path.join(tmp, "mix.wav")
        wavfile.write(wav32, SR, mix.astype(np.float32))
        run(["ffmpeg", "-v", "error", "-y", "-i", wav32, "-c:a", "flac", "-sample_fmt", "s32", flac])
        wav24 = os.path.join(a.out, f"bad_apple_spectrogram_{a.name}.wav")
        run(["ffmpeg", "-v", "error", "-y", "-i", wav32, "-c:a", "pcm_s24le", wav24])
        m4a = os.path.join(a.out, f"bad_apple_spectrogram_{a.name}.m4a")
        run(["ffmpeg", "-v", "error", "-y", "-i", wav32, "-c:a", "aac", *AAC_ARGS, m4a])
        gain = OUT_GAIN * (1 if peak <= 0.999 else 0.999 / peak)

    # 3. decode the AAC back: everything below is measured / drawn from it
    dec = os.path.join(tmp, "dec.wav")
    run(["ffmpeg", "-v", "error", "-y", "-i", m4a, "-c:a", "pcm_f32le", dec])
    _, d = wavfile.read(dec); d = d.astype(np.float64)[:n]
    mono = d.mean(1)

    # 4. how well does the spectrogram show the picture?
    grid = masks_on_grid(gray, COLS, ROWS, 192, 144)
    sft = make_sft(SYN_WIN, SYN_HOP)
    S = np.abs(sft.stft(mono)); T = target_tf(lay, grid, sft, n, t0=t0)
    S = S[:, :T.shape[1]]
    ink_db = float(np.median(20 * np.log10(S[T > 0.5] + 1e-12))) if (T > 0.5).any() else -80.0
    del S, T
    thr = ink_db - THR_BELOW_INK
    ink, bg, acc = measure(lay, grid, mono, sft, t0=t0, thr_db=thr); tot = measure.total.copy()
    # the same measure on the untouched song: what "no picture" scores
    ink0, bg0, acc0 = measure(lay, grid, x.mean(1), sft, t0=t0, thr_db=thr); tot0 = measure.total.copy()
    # how much did the audible song change?
    diff_low = carve_above(d - x * gain, MUSIC_CUT or 20000.0)
    report = {
        "segment_s": [round(t0, 3), round(t_end, 3)],
        "page_s": PAGE, "pictures_per_s": 1 / PAGE, "grid": [COLS, ROWS],
        "band_hz": [F_LO, F_HI], "music_kept_below_hz": MUSIC_CUT or "all (untouched)",
        "picture_vs_music_db": REL_DB,
        "level_measure": LEVEL_NAME,
        "iou_ink_mean": float(ink.mean()), "iou_ink_median": float(np.median(ink)),
        "iou_ink_p10": float(np.percentile(ink, 10)),
        "iou_paper_mean": float(bg.mean()), "cell_accuracy_mean": float(acc.mean()),
        "iou_ink_whole_song": float(tot[0] / tot[1]), "iou_paper_whole_song": float(tot[2] / tot[3]),
        "threshold": f"cell is ink if its mean level is above {THR_BELOW_INK:.0f} dB under the picture level (darker than mid-gray in the video)",
        "pages": int(ink.size),
        "baseline_untouched_song": {"iou_ink_mean": float(ink0.mean()), "iou_paper_mean": float(bg0.mean()),
                                    "cell_accuracy_mean": float(acc0.mean()),
                                    "iou_ink_whole_song": float(tot0[0] / tot0[1])},
        "change_audible_band_vs_original_db": float(10 * np.log10(np.mean(diff_low ** 2) / np.mean((x * gain) ** 2) + 1e-30)),
        "measured_on": "decoded AAC from the delivered file",
        "ink_db": ink_db,
    }
    with open(os.path.join(a.out, f"report_{a.name}.json"), "w") as f:
        json.dump(report, f, indent=1)
    np.save(os.path.join(tmp, "iou_ink.npy"), ink)
    print(json.dumps(report, indent=1), flush=True)

    # 5. video
    print("rendering video", flush=True)
    out_mp4 = os.path.join(a.out, f"bad_apple_spectrogram_{a.name}_1920x1080.mp4")
    stills = render_video(mono, t0, t_end, G(), out_mp4, m4a, ink_db, a.stills)
    for st, fr in stills.items():
        Image.fromarray(fr).save(os.path.join(a.out, f"still_{a.name}_{st:07.2f}s.png"))
    print(f"done in {time.time()-t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
