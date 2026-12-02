"""Silnik rozdzielania wokalu od podkładu (modele ONNX z ekosystemu UVR)."""

import os
import ssl
import sys
import urllib.request

import numpy as np

SAMPLE_RATE = 44100


class Anulowano(Exception):
    pass


# ---------------------------------------------------------------- modele

MODELS = {
    # BS-Roformer (viperx, ep 317) – obecnie jeden z najlepszych modeli do wokalu.
    "roformer": {
        "label": "Najlepsza jakość (BS-Roformer)",
        "file": "bs_roformer_317.onnx",
        "url": "https://github.com/Kaie267/acapella/releases/download/modele/bs_roformer_317.onnx",
    },
    # MDX-Net Voc_FT – starszy, ale dużo szybszy.
    "mdx": {
        "label": "Szybko (MDX-Net)",
        "file": "UVR-MDX-NET-Voc_FT.onnx",
        "url": "https://github.com/TRvlvr/model_repo/releases/download/"
               "all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx",
    },
}


def app_dir():
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/.local/share")
    d = os.path.join(base, "Acapella")
    os.makedirs(d, exist_ok=True)
    return d


def model_path(key):
    return os.path.join(app_dir(), "models", MODELS[key]["file"])


def model_ready(key):
    p = model_path(key)
    return os.path.exists(p) and os.path.exists(p + ".ok")


def download_model(key, progress=None, cancel=None):
    dst = model_path(key)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    req = urllib.request.Request(MODELS[key]["url"], headers={"User-Agent": "Acapella"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            if cancel and cancel():
                raise Anulowano()
            buf = r.read(1 << 18)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if progress and total:
                progress(done / total,
                         f"Pobieranie modelu (tylko za pierwszym razem)… {done / 1e6:.0f} / {total / 1e6:.0f} MB")
    if total and os.path.getsize(tmp) != total:
        os.remove(tmp)
        raise RuntimeError("Model pobrał się niekompletnie. Spróbuj jeszcze raz.")
    os.replace(tmp, dst)
    open(dst + ".ok", "w").close()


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

def _hann(n):
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)


def stft(x, n_fft, hop):
    """x: (C, L) → (C, T, F) zespolone, jak torch.stft(center=True, hann)."""
    w = _hann(n_fft)
    pad = n_fft // 2
    x = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    n_frames = 1 + (x.shape[1] - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.fft.rfft(x[:, idx] * w, axis=-1).astype(np.complex64)


def istft(spec, n_fft, hop, length):
    """spec: (C, T, F) → (C, length)."""
    w = _hann(n_fft)
    frames = np.fft.irfft(spec, n=n_fft, axis=-1).astype(np.float32) * w
    c, t, _ = frames.shape
    total = n_fft + hop * (t - 1)
    out = np.zeros((c, total), dtype=np.float32)
    norm = np.zeros(total, dtype=np.float32)
    w2 = w ** 2
    for i in range(t):
        s = i * hop
        out[:, s:s + n_fft] += frames[:, i]
        norm[s:s + n_fft] += w2
    norm[norm < 1e-8] = 1.0
    out /= norm
    pad = n_fft // 2
    return out[:, pad:pad + length]


def overlap_add(mix, chunk, overlap, fn, progress=None, cancel=None):
    """Dzieli utwór na zachodzące na siebie kawałki i łączy je płynnym przenikaniem."""
    step = chunk // overlap
    border = chunk - step
    n = mix.shape[1]
    mode = "reflect" if n > border + 1 else "constant"
    mixp = np.pad(mix, ((0, 0), (border, border)), mode=mode)
    L = mixp.shape[1]
    res = np.zeros_like(mixp)
    cnt = np.zeros(L, np.float32)
    fade = np.ones(chunk, np.float32)
    fade[:border] = np.linspace(0, 1, border, dtype=np.float32)
    fade[-border:] = np.linspace(1, 0, border, dtype=np.float32)
    starts = list(range(0, L - border, step)) or [0]
    for k, i in enumerate(starts):
        if cancel and cancel():
            raise Anulowano()
        part = mixp[:, i:i + chunk]
        ln = part.shape[1]
        if ln < chunk:
            part = np.pad(part, ((0, 0), (0, chunk - ln)))
        w = fade.copy()
        if k == 0:
            w[:border] = 1
        if k == len(starts) - 1:
            w[-border:] = 1
        out = fn(part)
        res[:, i:i + ln] += out[:, :ln] * w[:ln]
        cnt[i:i + ln] += w[:ln]
        if progress:
            progress((k + 1) / len(starts), None)
    cnt[cnt < 1e-6] = 1.0
    return (res / cnt)[:, border:border + n]


# ---------------------------------------------------------------- sesja ONNX

def _session(path):
    import onnxruntime as ort

    available = ort.get_available_providers()
    tries = []
    if "DmlExecutionProvider" in available:
        tries.append(["DmlExecutionProvider", "CPUExecutionProvider"])
    if "CUDAExecutionProvider" in available:
        tries.append(["CUDAExecutionProvider", "CPUExecutionProvider"])
    tries.append(["CPUExecutionProvider"])
    for providers in tries:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if providers[0] == "CPUExecutionProvider":
            opts.enable_cpu_mem_arena = False
        try:
            s = ort.InferenceSession(path, opts, providers=providers)
            return s, s.get_providers()[0] != "CPUExecutionProvider"
        except Exception:
            continue
    raise RuntimeError("Nie udało się uruchomić modelu.")


# ---------------------------------------------------------------- BS-Roformer

class RoformerSeparator:
    N_FFT = 2048
    HOP = 441

    def __init__(self):
        self.session, self.gpu = _session(model_path("roformer"))
        self.device = "karta graficzna" if self.gpu else "procesor"
        # Karta: kawałki 8 s jak w oryginale. Procesor: 4 s, żeby nie zapchać pamięci.
        self.chunk = 352800 if self.gpu else 176400

    def _chunk(self, audio):
        s = stft(audio, self.N_FFT, self.HOP)            # (S, T, F)
        S, T, F = s.shape
        x = np.stack([s.real, s.imag], -1).transpose(1, 2, 0, 3).reshape(1, T, F * S * 2)
        m = self.session.run(None, {"x": x.astype(np.float32)})[0].reshape(T, F, S, 2)
        m = (m[..., 0] + 1j * m[..., 1]).transpose(2, 0, 1)
        out = s * m
        out[:, :, 0] = 0
        return istft(out, self.N_FFT, self.HOP, audio.shape[1])

    def vocals(self, mix, high_quality=False, progress=None, cancel=None):
        overlap = 4 if high_quality else 2
        try:
            return overlap_add(mix, self.chunk, overlap, self._chunk, progress, cancel)
        except Anulowano:
            raise
        except Exception:
            if not self.gpu:
                raise
            # Karta graficzna nie dała rady (np. za mało pamięci) → procesor.
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            opts.enable_mem_pattern = False
            opts.enable_cpu_mem_arena = False
            self.session = ort.InferenceSession(model_path("roformer"), opts,
                                                providers=["CPUExecutionProvider"])
            self.gpu = False
            self.device = "procesor"
            self.chunk = 176400
            return overlap_add(mix, self.chunk, overlap, self._chunk, progress, cancel)


# ---------------------------------------------------------------- MDX-Net

class MdxSeparator:
    N_FFT = 7680
    HOP = 1024
    DIM_F = 3072
    DIM_T = 256
    COMPENSATE = 1.021

    def __init__(self):
        self.session, gpu = _session(model_path("mdx"))
        self.device = "karta graficzna" if gpu else "procesor"
        self.name = self.session.get_inputs()[0].name

    def _chunk(self, audio, denoise):
        s = stft(audio, self.N_FFT, self.HOP)[:, :, :self.DIM_F]   # (2, T, DIM_F)
        x = np.stack([s.real, s.imag], 1).transpose(0, 1, 3, 2).reshape(1, 4, self.DIM_F, -1)
        x = x.astype(np.float32)
        x[:, :, :3, :] = 0
        y = self.session.run(None, {self.name: x})[0]
        if denoise:
            y = 0.5 * y - 0.5 * self.session.run(None, {self.name: -x})[0]
        y = y.reshape(2, 2, self.DIM_F, -1)
        spec = (y[:, 0] + 1j * y[:, 1]).transpose(0, 2, 1)
        full = np.zeros((2, spec.shape[1], self.N_FFT // 2 + 1), np.complex64)
        full[:, :, :self.DIM_F] = spec
        return istft(full, self.N_FFT, self.HOP, audio.shape[1])

    def vocals(self, mix, high_quality=False, progress=None, cancel=None):
        chunk = self.HOP * (self.DIM_T - 1)
        trim = self.N_FFT // 2
        gen = chunk - 2 * trim
        peak = float(np.abs(mix).max()) or 1.0
        n = mix.shape[1]
        pad = gen - n % gen
        padded = np.pad(mix / peak, ((0, 0), (trim, pad + trim)))
        steps = list(range(0, n + pad, gen))
        out = []
        for k, i in enumerate(steps):
            if cancel and cancel():
                raise Anulowano()
            out.append(self._chunk(padded[:, i:i + chunk], high_quality)[:, trim:-trim])
            if progress:
                progress((k + 1) / len(steps), None)
        return np.concatenate(out, axis=1)[:, :n] * self.COMPENSATE * peak


def make_separator(key):
    return RoformerSeparator() if key == "roformer" else MdxSeparator()


def separate_file(sep, path, out_dir, want_vocals=True, want_instr=True,
                  high_quality=False, progress=None, cancel=None):
    """Zwraca listę zapisanych plików."""
    if progress:
        progress(0.0, "Wczytywanie pliku…")
    mix = load_audio(path)
    vocals = sep.vocals(mix, high_quality, progress, cancel)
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
    # Tryb z wiersza poleceń: python engine.py [roformer|mdx] utwór.mp3 [folder_wyjściowy]
    key, src = sys.argv[1], sys.argv[2]
    if not model_ready(key):
        download_model(key, lambda f, t: print(t, end="\r"))
        print()
    s = make_separator(key)
    print("Liczy:", s.device)
    dst = sys.argv[3] if len(sys.argv) > 3 else os.path.dirname(os.path.abspath(src))
    for f in separate_file(s, src, dst, progress=lambda f, t: print(f"{f * 100:5.1f}%", end="\r")):
        print("\nZapisano:", f)
