"""Acapella – wycinanie wokalu z utworu. Okno programu."""

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import engine

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except Exception:
    HAS_DND = False

VERSION = "1.2"
AUDIO_EXT = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".wma",
             ".aiff", ".aif", ".mp4", ".mkv", ".webm", ".mov")

BG = "#f6f6f4"
CARD = "#ffffff"
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
ACCENT = "#2f6fdb"
BORDER = "#d9d9d4"
FONT = "Segoe UI"


class App:
    def __init__(self, root):
        self.root = root
        self.files = []
        self.out_dir = None  # None = obok utworu
        self.q = queue.Queue()
        self.worker = None
        self.cancel_flag = False
        self.last_saved = []
        self.separators = {}

        root.title("Acapella")
        root.configure(bg=BG)
        root.geometry("560x660")
        root.minsize(480, 480)

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TCheckbutton", background=CARD, foreground=TEXT, font=(FONT, 10))
        style.configure("Horizontal.TProgressbar", troughcolor="#e8e8e4",
                        background=ACCENT, bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT)

        wrap = tk.Frame(root, bg=BG, padx=22, pady=18)
        wrap.pack(fill="both", expand=True)

        tk.Label(wrap, text="Acapella", bg=BG, fg=TEXT, font=(FONT, 18, "bold")).pack(anchor="w")
        tk.Label(wrap, text="Wycina wokal z utworu i zapisuje go osobno od podkładu.",
                 bg=BG, fg=MUTED, font=(FONT, 10)).pack(anchor="w", pady=(0, 14))

        # Strefa upuszczania
        self.drop = tk.Label(
            wrap, bg=CARD, fg=TEXT, font=(FONT, 11), cursor="hand2", height=5,
            highlightthickness=1, highlightbackground=BORDER, justify="center",
        )
        self.drop.pack(fill="x")
        self.drop.bind("<Button-1>", lambda e: self.pick_files())
        if HAS_DND:
            self.drop.drop_target_register(DND_FILES)
            self.drop.dnd_bind("<<Drop>>", self.on_drop)
            self.drop.dnd_bind("<<DropEnter>>", lambda e: self.drop.configure(highlightbackground=ACCENT))
            self.drop.dnd_bind("<<DropLeave>>", lambda e: self.drop.configure(highlightbackground=BORDER))
        self.refresh_drop()

        # Opcje
        opts = tk.Frame(wrap, bg=CARD, highlightthickness=1, highlightbackground=BORDER, padx=14, pady=10)
        opts.pack(fill="x", pady=(12, 0))
        self.v_voc = tk.BooleanVar(value=True)
        self.v_ins = tk.BooleanVar(value=True)
        self.v_hq = tk.BooleanVar(value=False)
        self.v_model = tk.StringVar(value="roformer")
        style.configure("TRadiobutton", background=CARD, foreground=TEXT, font=(FONT, 10))
        tk.Label(opts, text="Model", bg=CARD, fg=MUTED, font=(FONT, 9)).pack(anchor="w")
        ttk.Radiobutton(opts, text="Najlepsza jakość – BS-Roformer (wolniejszy)", value="roformer",
                        variable=self.v_model).pack(anchor="w")
        ttk.Radiobutton(opts, text="Szybko – MDX-Net (gorsza jakość)", value="mdx",
                        variable=self.v_model).pack(anchor="w")
        tk.Frame(opts, bg=BORDER, height=1).pack(fill="x", pady=8)
        ttk.Checkbutton(opts, text="Acapella (sam wokal)", variable=self.v_voc).pack(anchor="w")
        ttk.Checkbutton(opts, text="Podkład (bez wokalu)", variable=self.v_ins).pack(anchor="w")
        ttk.Checkbutton(opts, text="Dokładniej – czystszy wynik, ale 2× dłużej", variable=self.v_hq).pack(anchor="w")

        row = tk.Frame(opts, bg=CARD)
        row.pack(fill="x", pady=(8, 0))
        self.out_label = tk.Label(row, bg=CARD, fg=MUTED, font=(FONT, 9), anchor="w")
        self.out_label.pack(side="left", fill="x", expand=True)
        self.small_button(row, "Zmień folder", self.pick_out).pack(side="right")
        self.refresh_out()

        # Start + postęp
        self.start_btn = tk.Button(
            wrap, text="Wytnij wokal", command=self.start, bg=ACCENT, fg="white",
            activebackground="#2559b3", activeforeground="white", relief="flat",
            font=(FONT, 11, "bold"), cursor="hand2", pady=8,
        )
        self.start_btn.pack(fill="x", pady=(14, 10))

        self.progress = ttk.Progressbar(wrap, mode="determinate", maximum=1000)
        self.progress.pack(fill="x")
        self.status = tk.Label(wrap, text="", bg=BG, fg=MUTED, font=(FONT, 9), anchor="w", justify="left")
        self.status.pack(fill="x", pady=(6, 0))

        bottom = tk.Frame(wrap, bg=BG)
        bottom.pack(fill="x", side="bottom")
        self.open_btn = self.small_button(bottom, "Otwórz folder z wynikami", self.open_results, bg=BG)
        tk.Label(bottom, text=f"v{VERSION}", bg=BG, fg="#a0a0a0", font=(FONT, 8)).pack(side="right")

        self.root.after(100, self.poll)

    # ------------------------------------------------------------ UI helpers

    def small_button(self, parent, text, cmd, bg=CARD):
        return tk.Button(parent, text=text, command=cmd, bg=bg, fg=ACCENT, relief="flat",
                         activebackground=bg, activeforeground="#2559b3", bd=0,
                         font=(FONT, 9, "underline"), cursor="hand2")

    def refresh_drop(self):
        if not self.files:
            hint = "Przeciągnij tu utwór" if HAS_DND else "Kliknij, żeby wybrać utwór"
            self.drop.configure(text=f"{hint}\nmp3, wav, flac, m4a, a nawet wideo", fg=MUTED)
        elif len(self.files) == 1:
            self.drop.configure(text="🎵  " + os.path.basename(self.files[0]) + "\n(kliknij, żeby zmienić)", fg=TEXT)
        else:
            self.drop.configure(text=f"🎵  Wybrano utworów: {len(self.files)}\n(kliknij, żeby zmienić)", fg=TEXT)

    def refresh_out(self):
        txt = "Zapis: obok utworu" if not self.out_dir else "Zapis: " + self.out_dir
        self.out_label.configure(text=txt)

    def set_files(self, paths):
        good = [p for p in paths if os.path.isfile(p) and p.lower().endswith(AUDIO_EXT)]
        if paths and not good:
            messagebox.showwarning("Acapella", "To nie wygląda na plik muzyczny.")
            return
        if good:
            self.files = good
            self.refresh_drop()
            self.status.configure(text="")
            self.progress["value"] = 0

    def pick_files(self):
        if self.busy():
            return
        paths = filedialog.askopenfilenames(
            title="Wybierz utwór",
            filetypes=[("Pliki audio", " ".join("*" + e for e in AUDIO_EXT)), ("Wszystkie pliki", "*.*")],
        )
        self.set_files(list(paths))

    def on_drop(self, event):
        self.drop.configure(highlightbackground=BORDER)
        if not self.busy():
            self.set_files(list(self.root.tk.splitlist(event.data)))

    def pick_out(self):
        d = filedialog.askdirectory(title="Gdzie zapisać wyniki?")
        if d:
            self.out_dir = d
            self.refresh_out()

    def open_results(self):
        if not self.last_saved:
            return
        path = self.last_saved[0]
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        else:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    # ------------------------------------------------------------ praca

    def start(self):
        if self.busy():
            self.cancel_flag = True
            self.start_btn.configure(text="Przerywam…", state="disabled")
            return
        if not self.files:
            self.pick_files()
            if not self.files:
                return
        if not (self.v_voc.get() or self.v_ins.get()):
            messagebox.showinfo("Acapella", "Zaznacz, co chcesz zapisać: acapellę, podkład albo oba.")
            return
        self.cancel_flag = False
        self.last_saved = []
        self.open_btn.pack_forget()
        self.start_btn.configure(text="Przerwij", bg="#8a8a85", activebackground="#6f6f6a")
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def run(self):
        post = self.q.put
        cancel = lambda: self.cancel_flag
        try:
            key = engine.resolve_model(self.v_model.get())
            if not engine.model_ready(key):
                engine.download_model(key, lambda f, t: post(("p", f, t)), cancel)
            if key not in self.separators:
                post(("p", 0, "Uruchamianie modelu…"))
                self.separators[key] = engine.make_separator(key)
            sep = self.separators[key]
            total = len(self.files)
            for i, path in enumerate(self.files):
                name = os.path.basename(path)
                prefix = f"[{i + 1}/{total}] " if total > 1 else ""

                def prog(f, t, i=i, prefix=prefix, name=name):
                    post(("p", (i + f) / total, t or f"{prefix}{name} – liczy: {sep.device}… {int(f * 100)}%"))

                out_dir = self.out_dir or os.path.dirname(path)
                saved = engine.separate_file(
                    sep, path, out_dir,
                    want_vocals=self.v_voc.get(), want_instr=self.v_ins.get(),
                    high_quality=self.v_hq.get(), progress=prog, cancel=cancel,
                )
                self.last_saved.extend(saved)
            post(("done", None, None))
        except engine.Anulowano:
            post(("cancel", None, None))
        except Exception as ex:
            post(("error", None, str(ex)))

    def poll(self):
        try:
            while True:
                kind, f, t = self.q.get_nowait()
                if kind == "p":
                    self.progress["value"] = int(f * 1000)
                    if t:
                        self.status.configure(text=t, fg=MUTED)
                else:
                    self.finish(kind, t)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def finish(self, kind, msg):
        self.start_btn.configure(text="Wytnij wokal", state="normal", bg=ACCENT, activebackground="#2559b3")
        if kind == "done":
            self.progress["value"] = 1000
            names = "\n".join("✓ " + os.path.basename(p) for p in self.last_saved[:6])
            if len(self.last_saved) > 6:
                names += f"\n…i {len(self.last_saved) - 6} więcej"
            self.status.configure(text="Gotowe!\n" + names, fg="#2e7d32")
            self.open_btn.pack(side="left")
        elif kind == "cancel":
            self.progress["value"] = 0
            self.status.configure(text="Przerwano.", fg=MUTED)
        else:
            self.progress["value"] = 0
            self.status.configure(text="Coś poszło nie tak: " + (msg or ""), fg="#c62828")


def selftest(out):
    """Sprawdzenie zbudowanego .exe (używane przy budowaniu na GitHubie)."""
    import numpy as np
    import onnxruntime as ort
    lines = [f"providers={ort.get_available_providers()}", f"dnd={HAS_DND}",
             f"gpus={engine.list_gpus()}", f"model={engine.resolve_model('roformer')}"]
    tmp = os.path.join(os.path.dirname(out), "selftest.wav")
    engine.save_wav(tmp, np.random.randn(2, 44100).astype(np.float32) * 0.1)
    lines.append(f"audio={engine.load_audio(tmp).shape}")
    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    root.destroy()
    lines.append("OK")
    with open(out, "w") as f:
        f.write("\n".join(lines))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        selftest(sys.argv[2])
        return
    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    if getattr(sys, "frozen", False):
        ico = os.path.join(getattr(sys, "_MEIPASS", ""), "icon.ico")
        if os.path.exists(ico):
            try:
                root.iconbitmap(ico)
            except tk.TclError:
                pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
