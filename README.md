## Audiobook Maker (YouTube)

Aplicação em Python para transformar seu MP3 (voz humana) em um vídeo 1920x1080 pronto para YouTube, com:
- Remoção automática de silêncio
- Denoise leve, EQ, compressor e normalização (-16 LUFS)
- Música de fundo opcional (com ducking)
- Imagens (1 ou várias) com zoom sutil ou slideshow com crossfade

### Requisitos
- Windows 10/11
- Python 3.10+
- ffmpeg instalado e no PATH
  - Baixe em `https://ffmpeg.org` e adicione a pasta `bin` ao PATH, ou use Chocolatey: `choco install ffmpeg -y`

### Instalação
```bash
pip install -r requirements.txt
```

### Uso básico
- Uma imagem (fundo fixo com leve zoom):
```bash
python audiobook_maker.py --input "voz.mp3" --images "fundo.jpg" --out "video.mp4"
```

- Múltiplas imagens (slideshow com crossfade):
```bash
python audiobook_maker.py --input "voz.mp3" --images img1.jpg img2.jpg img3.jpg --out "video.mp4"
```

- Pasta de imagens:
```bash
python audiobook_maker.py --input "voz.mp3" --images_dir "imagens/" --out "video.mp4"
```

- Com música de fundo e ducking (música abaixa quando há fala):
```bash
python audiobook_maker.py --input "voz.mp3" --images_dir "imagens/" --bg_music "musica.mp3" --ducking --music_db -20 --out "video.mp4"
```

### Parâmetros importantes
- `--input`: MP3 de voz humana (obrigatório)
- `--images`/`--images_dir`: forneça uma lista de imagens ou uma pasta
- `--bg_music`: arquivo de música (opcional)
- `--music_db`: ganho da música em dB (ex.: -20 para mais baixo). Padrão -18
- `--ducking`: ativa ducking automático
- `--size`: resolução do vídeo, padrão `1920x1080`
- `--fps`: frames por segundo, padrão 30
- `--out`: arquivo mp4 de saída

### Observações
- Os filtros de áudio usam `silenceremove`, `highpass`, `lowpass`, `afftdn`, `acompressor` e `loudnorm` para melhorar inteligibilidade e consistência.
- Ajuste os thresholds de silêncio no código se suas gravações forem muito baixas/altas.
- O slideshow divide o tempo igualmente entre as imagens, com crossfade suave.

### Dicas
- Grave em um único take; o script remove pausas automaticamente.
- Prefira músicas sem voz e com pouca percussão para não competir com a fala.


### Terminal
python audiobook_maker.py --silence_threshold_db -45 --silence_min_ms 600 --denoise_nf -20 --gate  --target_lufs -18

python audiobook_maker.py --bg_music "input/music/m1.mp3"
