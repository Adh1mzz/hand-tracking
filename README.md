# Hand Tracking Filter — Audio Sync & Auto Record

Aplikasi **Hand Tracking Filter** real-time dengan efek neon visual, sinkronisasi audio (`lagu.mp3`), dan auto-record video + audio. Tersedia dalam versi **Web Statis** (siap deploy ke Vercel, 100% client-side) dan **Desktop Python** (`hand-track-filter.py`).

## Fitur Utama

- **Deteksi 2 Tangan Real-Time**: Menggunakan MediaPipe Hands (`@mediapipe/hands` di web, `HandLandmarker` di Python) dengan wireframe tangan dinamis.
- **3 Filter & Gestur Tangan**:
  1. **1 / 2 Jempol ke Bawah** → `EXTREME THUNDERSTORM` (hujan miring, kilatan layar, petir bercabang neon cyan, audio detik `0.0`).
  2. **Bentuk Hati 2 Tangan** → `FLYING LOVE` (partikel hati neon kurva parametrik melayang dari tengah tangan, audio detik `6.0`).
  3. **1 / 2 Jari Metal** → `CYBERPUNK LASER CLUB` (bola disko, sinar laser warna-warni, equalizer ritmis, audio detik `12.0`).
- **Auto-Record Video + Audio**: Merekam tampilan filter beserta audio `lagu.mp3` secara otomatis.

## Cara Menjalankan Versi Web (Lokal & Vercel)

```bash
python -m http.server 8000
```

Buka `http://localhost:8000` di browser (Chrome/Edge), lalu klik **Mulai Kamera & Auto-Record**.

Buka `https://hand-tracking-dusky.vercel.app/` di browser (Chrome/Edge), **Untuk vercel langsung siap digunakan**

## Cara Menjalankan Versi Python (Desktop)

```powershell
.\.venv\Scripts\python.exe .\hand-track-filter.py
```

Kontrol keyboard: `[R]` toggle rekam, `[M]` mirror kamera, `[Q]` / `Esc` keluar.
