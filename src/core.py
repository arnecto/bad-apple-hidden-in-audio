"""Bad Apple drawn into the spectrogram of its own song.

Core pieces: load video masks, build a time-frequency target, synthesize the
picture signal with Griffin-Lim, mix with the (low-passed) music, and measure
how well the resulting spectrogram matches the target (IoU).
"""
import numpy as np
from scipy.signal import ShortTimeFFT, butter, sosfiltfilt
from scipy.signal.windows import hann

SR = 44100
FPS = 30.0


def load_gray(path, w, h):
    raw = np.fromfile(path, dtype=np.uint8)
    n = raw.size // (w * h)
    return raw[: n * w * h].reshape(n, h, w).astype(np.float32) / 255.0


class Layout:
    """Where the picture lives in time and frequency.

    page:   seconds per sweep page (one full picture width)
    cols, rows: picture grid
    f_lo, f_hi: picture band in Hz (row 0 = f_hi, top of the picture)
    rolling: if True, column c of a page shows the video frame at the time that
             column is drawn (rolling shutter); else the whole page shows the
             frame at the page start.
    """

    def __init__(self, page, cols, rows, f_lo, f_hi, rolling=True):
        self.page, self.cols, self.rows = page, cols, rows
        self.f_lo, self.f_hi, self.rolling = f_lo, f_hi, rolling

    def col_of_time(self, t):
        return np.floor((t % self.page) / self.page * self.cols).astype(int)

    def frame_of_time(self, t):
        if self.rolling:
            tt = t
        else:
            tt = np.floor(t / self.page) * self.page
        return np.clip(np.floor(tt * FPS).astype(int), 0, None)

    def row_of_freq(self, f):
        r = np.floor((self.f_hi - f) / (self.f_hi - self.f_lo) * self.rows).astype(int)
        r = np.minimum(r, self.rows - 1)
        r[(f < self.f_lo) | (f >= self.f_hi)] = -1
        return r


def masks_on_grid(gray, cols, rows, src_w, src_h):
    """Downscale gray frames (n,src_h,src_w) to (n,rows,cols) by area mean."""
    n = gray.shape[0]
    assert src_w % cols == 0 and src_h % rows == 0, (src_w, cols, src_h, rows)
    fx, fy = src_w // cols, src_h // rows
    return gray.reshape(n, rows, fy, cols, fx).mean(axis=(2, 4))


def target_tf(lay, grid, sft, n_samples, t0=0.0, ink_is_dark=True):
    """Target magnitude (0..1) on the STFT grid of `sft`.

    grid: (n_frames, rows, cols) gray in 0..1 (1 = white).
    Sound goes where the picture is dark when ink_is_dark (display draws loud as
    black, like a printed spectrogram)."""
    p = sft.p_num(n_samples)
    t = sft.t(n_samples)[:p] + t0
    f = sft.f
    rows_f = lay.row_of_freq(f)
    cols_t = lay.col_of_time(t)
    fr_t = np.clip(lay.frame_of_time(t), 0, grid.shape[0] - 1)
    ink = (1.0 - grid) if ink_is_dark else grid
    ink = (ink > 0.5).astype(np.float32)
    T = np.zeros((f.size, p), np.float32)
    ok = rows_f >= 0
    rf = rows_f[ok]
    T[ok, :] = ink[fr_t[None, :], rf[:, None], cols_t[None, :]]
    return T


def make_sft(n_win, hop):
    return ShortTimeFFT(hann(n_win, sym=False), hop=hop, fs=SR, scale_to="magnitude")


def griffin_lim(sft, mag, n_samples, iters=40, seed=0):
    rng = np.random.default_rng(seed)
    phase = np.exp(2j * np.pi * rng.random(mag.shape))
    x = sft.istft(mag * phase, k1=n_samples)
    for _ in range(iters):
        S = sft.stft(x)[:, : mag.shape[1]]
        S = mag * np.exp(1j * np.angle(S))
        x = sft.istft(S, k1=n_samples)
    return x


def bandpass(x, lo, hi, order=10):
    sos = butter(order, [lo, hi], btype="bandpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def lowpass(x, fc, order=12):
    sos = butter(order, fc, btype="lowpass", fs=SR, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def a_weight_db(x):
    """A-weighted RMS level in dB (relative, for comparisons only)."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(x.size, 1 / SR)
    f2 = f ** 2
    ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2) + 1e-30)
    y = np.fft.irfft(X * ra * 10 ** (2.0 / 20), n=x.size)
    return 10 * np.log10(np.mean(y ** 2) + 1e-30)


def measure(lay, grid, x_mono, sft, t0=0.0, thr_db=None):
    """Read the picture back from the spectrogram of x_mono and compare with
    the target ink on the picture grid. Returns per-page IoU arrays."""
    S = np.abs(sft.stft(x_mono))
    p = S.shape[1]
    t = sft.t(x_mono.size)[:p] + t0
    db = 20 * np.log10(S + 1e-12)
    rows_f = lay.row_of_freq(sft.f)
    page_idx = np.floor(t / lay.page).astype(int)
    cols_t = lay.col_of_time(t)
    res_ink, res_bg, acc = [], [], []
    tot = np.zeros(4)  # global: inter_ink, union_ink, inter_paper, union_paper
    for k in np.unique(page_idx):
        sel = page_idx == k
        if sel.sum() < lay.cols * 2:
            continue  # partial page
        cell = np.zeros((lay.rows, lay.cols)); cnt = np.zeros_like(cell)
        sub = db[:, sel]
        ct = cols_t[sel]
        for r in range(lay.rows):
            fr = rows_f == r
            m = sub[fr].mean(axis=0)
            np.add.at(cell[r], ct, m); np.add.at(cnt[r], ct, 1)
        cell /= np.maximum(cnt, 1)
        # target ink for the same cells: majority over the times that hit each column
        tt = t[sel]
        fr_t = np.clip(lay.frame_of_time(tt), 0, grid.shape[0] - 1)
        ink = (1.0 - grid[fr_t, :, :][:, :, :]) > 0.5  # (ntimes, rows, cols)
        tgt = np.zeros((lay.rows, lay.cols)); tc = np.zeros(lay.cols)
        for c in range(lay.cols):
            s = ct == c
            tc[c] = s.sum()
            if tc[c]:
                tgt[:, c] = ink[s, :, c].mean(axis=0)
        tgt = tgt > 0.5
        use = np.broadcast_to(tc > 0, tgt.shape)
        # threshold: midpoint between ink level and paper level (two-means)
        thr = np.median(cell)
        for _ in range(20):
            a, b = cell[cell >= thr], cell[cell < thr]
            if a.size == 0 or b.size == 0:
                break
            thr = 0.5 * (a.mean() + b.mean())
        got = cell >= (thr if thr_db is None else thr_db)
        g, tg = got[use], tgt[use]
        inter = (g & tg).sum(); uni = (g | tg).sum()
        res_ink.append(inter / uni if uni else 1.0)
        inter0 = (~g & ~tg).sum(); uni0 = (~g | ~tg).sum()
        res_bg.append(inter0 / uni0 if uni0 else 1.0)
        acc.append((g == tg).mean())
        tot += [inter, uni, inter0, uni0]
    measure.total = tot
    return np.array(res_ink), np.array(res_bg), np.array(acc)


def carve_above(x, f_cut, width=500.0, n_win=4096):
    """Remove music above f_cut with a raised-cosine edge (f_cut-width..f_cut)."""
    sft = ShortTimeFFT(hann(n_win, sym=False), hop=n_win // 4, fs=SR)
    f = sft.f
    g = np.ones_like(f)
    edge = (f > f_cut - width) & (f < f_cut)
    g[edge] = 0.5 * (1 + np.cos(np.pi * (f[edge] - (f_cut - width)) / width))
    g[f >= f_cut] = 0.0
    out = np.empty_like(x)
    for ch in range(x.shape[1]):
        S = sft.stft(x[:, ch])
        out[:, ch] = sft.istft(S * g[:, None], k1=x.shape[0])
    return out
