"""Silnik rozdzielania wokalu od podkładu (MDX-Net / UVR, model ONNX)."""

import os
import ssl
import sys
import urllib.request

import numpy as np

SAMPLE_RATE = 44100

# Model UVR-MDX-NET-Voc_FT – ten sam, którego używa Ultimate Vocal Remover.
MODEL_NAME = "UVR-MDX-NET-Voc_FT.onnx"
MODEL_URL = (
    "https://github.com/TRvlvr/model_repo/releases/download/"
    "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx"
)
MODEL_SIZE = 66_762_490
N_FFT = 7680
HOP = 1024
DIM_F = 3072
DIM_T = 256
COMPENSATE = 1.021


class Anulowano(Exception):
    pass


def app_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    d = os.path.join(base, "Acapella")
    os.makedirs(d, exist_ok=True)
    return d


def model_path():
    return os.path.join(app_dir(), "models", MODEL_NAME)


def model_ready():
    p = model_path()
    return os.path.exists(p) and os.path.getsize(p) == MODEL_SIZE


def download_model(progress=None, cancel=None):
    """Pobiera model (ok. 64 MB) – tylko za pierwszym razem."""
    dst = model_path()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Acapella"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or MODEL_SIZE)
        done = 0
        while True:
            if cancel and cancel():
                raise Anulowano()
            buf = r.read(1 << 16)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if progress:
                progress(done / total, f"Pobieranie modelu… {done / 1e6:.0f} / {total / 1e6:.0f} MB")
    if os.path.getsize(tmp) != MODEL_SIZE:
        os.remove(tmp)
        raise RuntimeError("Model pobrał się niekompletnie. Spróbuj jeszcze raz.")
    os.replace(tmp, dst)


# ---------------------------------------------------------------- audio I/O

def load_audio(path):
    """Wczytuje dowolny plik audio/wideo → float32 (2, N) @ 44.1 kHz."""
    import av

    chunks = []
    with av.open(path) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise RuntimeError("Ten plik nie zawiera dźwięku.")
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray())
    if not chunks:
        raise RuntimeError("Nie udało się odczytać dźwięku z pliku.")
    return np.concatenate(chunks, axis=1).astype(np.float32)


def save_wav(path, audio):
    import soundfile as sf

    sf.write(path, np.clip(audio, -1.0, 1.0).T, SAMPLE_RATE, subtype="PCM_24")


# ---------------------------------------------------------------- STFT

_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(np.float32)


def _stft(x):
    """x: (C, L) → (C, n_fft//2+1, T) zespolone, jak torch.stft(center=True)."""
    pad = N_FFT // 2
    x = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    n_frames = 1 + (x.shape[1] - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = x[:, idx] * _WINDOW  # (C, T, n_fft)
    return np.fft.rfft(frames, axis=-1).transpose(0, 2, 1)


def _istft(spec, length):
    """spec: (C, n_fft//2+1, T) → (C, length)."""
    frames = np.fft.irfft(spec.transpose(0, 2, 1), n=N_FFT, axis=-1) * _WINDOW
    c, t, _ = frames.shape
    total = N_FFT + HOP * (t - 1)
    out = np.zeros((c, total), dtype=np.float64)
    norm = np.zeros(total, dtype=np.float64)
    w2 = _WINDOW.astype(np.float64) ** 2
    for i in range(t):
        s = i * HOP
        out[:, s:s + N_FFT] += frames[:, i]
        norm[s:s + N_FFT] += w2
    norm[norm < 1e-11] = 1.0
    out /= norm
    pad = N_FFT // 2
    return out[:, pad:pad + length].astype(np.float32)


def _to_model(spec):
    """(2, F, T) zespolone → (1, 4, DIM_F, T): [L_re, L_im, R_re, R_im]."""
    s = spec[:, :DIM_F, :]
    x = np.stack([s.real, s.imag], axis=1).reshape(1, 4, DIM_F, s.shape[-1])
    x[:, :, :3, :] = 0.0
    return x.astype(np.float32)


def _from_model(x):
    """(1, 4, DIM_F, T) → (2, n_fft//2+1, T) zespolone."""
    x = x.reshape(2, 2, DIM_F, -1)
    spec = x[:, 0] + 1j * x[:, 1]
    full = np.zeros((2, N_FFT // 2 + 1, spec.shape[-1]), dtype=np.complex64)
    full[:, :DIM_F] = spec
    return full


# ---------------------------------------------------------------- model

class Separator:
    def __init__(self):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        available = ort.get_available_providers()
        providers = []
        if "DmlExecutionProvider" in available:
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers.append("DmlExecutionProvider")
        if "CUDAExecutionProvider" in available:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        try:
            self.session = ort.InferenceSession(model_path(), opts, providers=providers)
        except Exception:
            self.session = ort.InferenceSession(
                model_path(), ort.SessionOptions(), providers=["CPUExecutionProvider"]
            )
        used = self.session.get_providers()[0]
        self.device = "karta graficzna" if used != "CPUExecutionProvider" else "procesor"
        self.input_name = self.session.get_inputs()[0].name

    def _run(self, x):
        return self.session.run(None, {self.input_name: x})[0]

    def vocals(self, mix, high_quality=False, progress=None, cancel=None):
        """mix: (2, N) → wokal (2, N)."""
        chunk = HOP * (DIM_T - 1)
        trim = N_FFT // 2
        gen = chunk - 2 * trim
        n = mix.shape[1]
        pad = gen - n % gen
        padded = np.concatenate(
            [np.zeros((2, trim), np.float32), mix, np.zeros((2, pad + trim), np.float32)], axis=1
        )
        out = []
        steps = list(range(0, n + pad, gen))
        for k, i in enumerate(steps):
            if cancel and cancel():
                raise Anulowano()
            x = _to_model(_stft(padded[:, i:i + chunk]))
            y = self._run(x)
            if high_quality:
                y = 0.5 * y - 0.5 * self._run(-x)
            wave = _istft(_from_model(y), chunk)
            out.append(wave[:, trim:-trim])
            if progress:
                progress((k + 1) / len(steps), None)
        return np.concatenate(out, axis=1)[:, :n] * COMPENSATE


def separate_file(sep, path, out_dir, want_vocals=True, want_instr=True,
                  high_quality=False, progress=None, cancel=None):
    """Zwraca listę zapisanych plików."""
    if progress:
        progress(0.0, "Wczytywanie pliku…")
    mix = load_audio(path)
    peak = float(np.abs(mix).max()) or 1.0
    vocals = sep.vocals(mix / peak, high_quality, progress, cancel) * peak
    name = os.path.splitext(os.path.basename(path))[0]
    saved = []
    if want_vocals:
        p = os.path.join(out_dir, f"{name} - acapella.wav")
        save_wav(p, vocals)
        saved.append(p)
    if want_instr:
        p = os.path.join(out_dir, f"{name} - podkład.wav")
        save_wav(p, mix - vocals)
        saved.append(p)
    return saved


if __name__ == "__main__":
    # Tryb z wiersza poleceń: python engine.py utwór.mp3 [folder_wyjściowy]
    if not model_ready():
        download_model(lambda f, t: print(t, end="\r"))
        print()
    s = Separator()
    print("Liczy:", s.device)
    src = sys.argv[1]
    dst = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(src))
    for f in separate_file(s, src, dst, progress=lambda f, t: print(f"{f * 100:5.1f}%", end="\r")):
        print("\nZapisano:", f)
