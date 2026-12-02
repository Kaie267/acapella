# Acapella

Program na Windowsa, który wycina wokal z utworu. Zapisuje osobno **acapellę** (sam wokal) i **podkład** (bez wokalu).

## Jak używać

1. Pobierz `Acapella.exe` z zakładki **Releases** (po prawej).
2. Uruchom i przeciągnij utwór do okna (mp3, wav, flac, m4a, ogg, a nawet mp4/mkv). Możesz też kliknąć i wybrać kilka plików naraz.
3. Kliknij **Wytnij wokal**.

Wyniki zapisują się obok utworu jako `Nazwa - acapella.wav` i `Nazwa - podkład.wav` (WAV 24-bit / 44.1 kHz, prosto do FL Studio).

- Dwa modele do wyboru:
  - **Najlepsza jakość – BS-Roformer** (domyślny). Najczystsza acapella, ale wolniejszy. Przy pierwszym użyciu pobiera ok. 640 MB.
  - **Szybko – MDX-Net**. Kilka razy szybszy, ale gorszej jakości. Pobiera ok. 64 MB.
- Modele zapisują się w `%LOCALAPPDATA%\Acapella`. Potem program działa bez internetu.
- Liczy na karcie graficznej (DirectML). Jeśli się nie da, liczy na procesorze, co trwa dłużej.
- **Dokładniej** liczy każdy fragment więcej razy i uśrednia wynik. Daje czystsze przejścia, ale trwa 2× dłużej.

Modele: BS-Roformer (viperx, ep 317) i UVR-MDX-NET-Voc_FT, oba z ekosystemu Ultimate Vocal Remover.

Windows może przy pierwszym uruchomieniu pokazać „System Windows ochronił ten komputer”, bo program nie ma podpisu. Kliknij wtedy **Więcej informacji → Uruchom mimo to**.
