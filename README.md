# Acapella

Program na Windowsa, który wycina wokal z utworu. Zapisuje osobno **acapellę** (sam wokal) i **podkład** (bez wokalu).

## Jak używać

1. Pobierz `Acapella.exe` z zakładki **Releases** (po prawej).
2. Uruchom i przeciągnij utwór do okna (mp3, wav, flac, m4a, ogg, a nawet mp4/mkv). Możesz też kliknąć i wybrać kilka plików naraz.
3. Kliknij **Wytnij wokal**.

Wyniki zapisują się obok utworu jako `Nazwa - acapella.wav` i `Nazwa - podkład.wav` (WAV 24-bit / 44.1 kHz, prosto do FL Studio).

- Przy pierwszym użyciu program pobiera model (ok. 64 MB) do `%LOCALAPPDATA%\Acapella`. Potem działa bez internetu.
- Liczy na karcie graficznej (DirectML). Jeśli się nie da, liczy na procesorze, co trwa dłużej.
- **Dokładniej** puszcza utwór przez model dwa razy i uśrednia wynik. Daje trochę mniej szumu, ale trwa 2× dłużej.

Model to UVR-MDX-NET-Voc_FT z projektu Ultimate Vocal Remover.

Windows może przy pierwszym uruchomieniu pokazać „System Windows ochronił ten komputer”, bo program nie ma podpisu. Kliknij wtedy **Więcej informacji → Uruchom mimo to**.
