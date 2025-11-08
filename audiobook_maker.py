#!/usr/bin/env python3
import argparse
import subprocess
import sys
import shutil
import tempfile
from pathlib import Path
import re
import math
try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None
try:
    import vosk  # offline ASR
except ImportError:
    vosk = None
try:
    from faster_whisper import WhisperModel  # legendas
except Exception:
    WhisperModel = None

def ensure_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        print("ffmpeg/ffprobe não encontrados no PATH. Instale o ffmpeg e tente novamente.", file=sys.stderr)
        sys.exit(1)

def run_cmd(cmd: list[str], capture: bool=False) -> subprocess.CompletedProcess:
    if capture:
        return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return subprocess.run(cmd, check=True)

def run_ffmpeg(args: list[str], capture: bool=False) -> subprocess.CompletedProcess:
    cmd = ["ffmpeg", "-y", "-hide_banner"] + args
    return run_cmd(cmd, capture=capture)

def run_ffprobe_duration(path: Path) -> float:
    try:
        out = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path)
        ])
        return float(out.decode().strip())
    except Exception:
        return 0.0

def ensure_project_dirs(base: Path) -> dict[str, Path]:
    dirs = {
        "audio": base / "input" / "audio",
        "images": base / "input" / "images",
        "pdf": base / "input" / "pdf",
        "music": base / "input" / "music",
        "output": base / "output",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs

def find_latest_file(directory: Path, patterns: list[str]) -> Path | None:
    candidates: list[tuple[float, Path]] = []
    for pat in patterns:
        for f in directory.glob(pat):
            try:
                candidates.append((f.stat().st_mtime, f))
            except Exception:
                pass
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]

def convert_to_wav_48k_stereo(src: Path, dst: Path) -> None:
    run_ffmpeg(["-i", str(src), "-ar", "48000", "-ac", "2", str(dst)])

def ff_silencedetect(path: Path, noise_db: int, dur_sec: float) -> str:
    """Roda silencedetect e retorna stderr (onde saem as mensagens)."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
        "-af", f"silencedetect=noise={noise_db}dB:d={dur_sec}",
        "-f", "null", "-"
    ]
    cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return cp.stderr.decode(errors="ignore")

def parse_silencedetect(stderr: str) -> list[tuple[float, float]]:
    """Retorna lista de (start, end) de silêncios em segundos."""
    starts = []
    ends = []
    for line in stderr.splitlines():
        line = line.strip()
        m1 = re.search(r"silence_start: (\d+(\.\d+)?)", line)
        m2 = re.search(r"silence_end: (\d+(\.\d+)?) \| silence_duration: (\d+(\.\d+)?)", line)
        if m1:
            starts.append(float(m1.group(1)))
        if m2:
            ends.append(float(m2.group(1)))
    # parear
    silences = []
    for i in range(min(len(starts), len(ends))):
        silences.append((starts[i], ends[i]))
    # se começou em silêncio sem end, ignore ou considere até 0
    return silences

def invert_silences_to_voice(silences: list[tuple[float,float]], total_dur: float) -> list[tuple[float,float]]:
    """Gera lista de intervals de voz (start,end) a partir dos silêncios detectados."""
    if not silences:
        return [(0.0, total_dur)]
    voices = []
    cur = 0.0
    for s,e in silences:
        if s > cur + 0.01:
            voices.append((cur, s))
        cur = e
    if cur < total_dur - 0.01:
        voices.append((cur, total_dur))
    # Filtra trechos muito curtos
    voices = [(a,b) for a,b in voices if (b-a) > 0.05]
    return voices

def extract_segments_and_concat(src: Path, voices: list[tuple[float,float]], out: Path, tmpdir: Path) -> None:
    """Extrai segmentos de voz e concatena com concat demuxer."""
    seg_files = []
    for idx,(s,e) in enumerate(voices):
        out_seg = tmpdir / f"seg_{idx:03d}.wav"
        duration = e - s
        # -ss antes do -i é preciso para performance; aqui usamos seek+duration
        run_ffmpeg(["-ss", f"{s:.3f}", "-i", str(src), "-t", f"{duration:.3f}", "-ar", "48000", "-ac", "2", str(out_seg)])
        seg_files.append(out_seg)
    if not seg_files:
        # cria silêncio curto caso nada
        run_ffmpeg(["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-t", "0.01", str(out)])
        return
    list_txt = tmpdir / "concat_list.txt"
    with list_txt.open("w", encoding="utf-8") as f:
        for p in seg_files:
            f.write(f"file '{p.as_posix()}'\n")
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(out)])

def process_voice(
    in_wav: Path,
    out_wav: Path,
    disable_silence_cut: bool = False,
    silence_threshold_db: int = -35,
    silence_min_ms: int = 250,
    denoise_nf: int = -25,
    enable_gate: bool = False,
    enable_deesser: bool = False,
    target_lufs: int = -16,
    bedtime_mode: bool = False,
    debug: bool = False
) -> None:
    """Processa voz com tentativa via silenceremove; se falhar, usa silencedetect + concat."""
    original_dur = run_ffprobe_duration(in_wav)
    if original_dur <= 0:
        raise RuntimeError("Duração do arquivo de entrada inválida.")

    def ff_af_chain(cut_silence: bool, thr_db: int, min_ms: int) -> str:
        parts = []
        if cut_silence:
            dur = max(0.05, min_ms / 1000.0)
            parts.append(
                f"pan=mono|c0=0.5*c0+0.5*c1,"
                f"silenceremove=start_periods=1:start_duration={dur:.3f}:start_threshold={thr_db}dB:stop_periods=1:stop_duration={dur:.3f}:stop_threshold={thr_db}dB"
            )
        
        # Modo para dormir: voz mais suave e relaxante
        if bedtime_mode:
            parts.append("highpass=f=90,lowpass=f=8500")
            parts.append(f"afftdn=nf={denoise_nf - 3}")
            parts.append("acompressor=threshold=-20dB:ratio=2.5:attack=15:release=150:makeup=1.8")
            parts.append("aecho=0.3:0.12:40:0.04")  # só um toque de reverb
            parts.append(f"loudnorm=I={target_lufs - 4}:TP=-2:LRA=6")

        else:
            # Modo normal: voz clara e enérgica
            parts.append("highpass=f=80,lowpass=f=12000")
            parts.append(f"afftdn=nf={denoise_nf}")
            if enable_gate:
                parts.append("agate=threshold=-40dB:ratio=2:attack=5:release=100")
            if enable_deesser:
                parts.append("deesser=i=4")
            parts.append("acompressor=threshold=-18dB:ratio=2:attack=8:release=80:makeup=3")
            parts.append(f"loudnorm=I={target_lufs}:TP=-1.5:LRA=8")
        
        return ",".join(parts)

    tmp_dir = in_wav.parent
    tmp_try1 = tmp_dir / "voice_try1.wav"
    tmp_try2 = tmp_dir / "voice_try2.wav"

    if disable_silence_cut:
        af = ff_af_chain(False, silence_threshold_db, silence_min_ms)
        run_ffmpeg(["-i", str(in_wav), "-af", af, "-ar", "48000", "-ac", "2", str(out_wav)])
        return

    # Tentativa 1: silenceremove com parâmetros originais
    try:
        run_ffmpeg(["-i", str(in_wav), "-af", ff_af_chain(True, silence_threshold_db, silence_min_ms), "-ar", "48000", "-ac", "2", str(tmp_try1)])
    except subprocess.CalledProcessError as e:
        if debug:
            print("Erro ao rodar silenceremove:", e, file=sys.stderr)
        # segue para método alternativo
    dur1 = run_ffprobe_duration(tmp_try1) if tmp_try1.exists() else 0.0

    # Se resultado plausível, aceita; caso contrário tenta relaxar
    if dur1 >= max(1.0, 0.6 * original_dur):
        tmp_try1.replace(out_wav)
        if debug:
            print(f"silenceremove funcionou: {dur1:.2f}s (orig: {original_dur:.2f}s)")
        return

    # Tentativa 2: silenceremove mais suave
    try:
        run_ffmpeg(["-i", str(in_wav), "-af", ff_af_chain(True, silence_threshold_db + 5, silence_min_ms + 150), "-ar", "48000", "-ac", "2", str(tmp_try2)])
    except subprocess.CalledProcessError:
        pass
    dur2 = run_ffprobe_duration(tmp_try2) if tmp_try2.exists() else 0.0
    if dur2 >= max(1.0, 0.6 * original_dur):
        tmp_try2.replace(out_wav)
        if debug:
            print(f"silenceremove suave funcionou: {dur2:.2f}s (orig: {original_dur:.2f}s)")
        return

    # Fallback robusto: usar silencedetect -> parse -> concat dos trechos com voz
    if debug:
        print("silenceremove não foi satisfatório. Executando silencedetect para fallback robusto...", file=sys.stderr)
        print(f"Parâmetros silencedetect: noise={silence_threshold_db}dB, d={silence_min_ms/1000.0}s", file=sys.stderr)

    stderr = ff_silencedetect(in_wav, silence_threshold_db, silence_min_ms / 1000.0)
    if debug:
        # imprime as linhas relevantes pra ajudar no ajuste
        for line in stderr.splitlines():
            if "silence_start" in line or "silence_end" in line:
                print(line, file=sys.stderr)
    silences = parse_silencedetect(stderr)
    voices = invert_silences_to_voice(silences, original_dur)

    # Se não detectar nada de silêncio, simplesmente aplica chain sem remover silêncio
    if not voices or (len(voices) == 1 and abs(voices[0][0] - 0.0) < 0.01 and abs(voices[0][1] - original_dur) < 0.01):
        if debug:
            print("Nenhum silêncio detectado pelo silencedetect — aplicando apenas filtros sem cortar.", file=sys.stderr)
        af = ff_af_chain(False, silence_threshold_db, silence_min_ms)
        run_ffmpeg(["-i", str(in_wav), "-af", af, "-ar", "48000", "-ac", "2", str(out_wav)])
        return

    # Extrai e concatena trechos de voz
    with tempfile.TemporaryDirectory() as td:
        tmpd = Path(td)
        extracted = tmpd / "voice_extracted.wav"
        extract_segments_and_concat(in_wav, voices, extracted, tmpd)
        # Finalmente aplica resto da cadeia de processamento (denoise/eq/compressor/loudnorm) sem silenceremove
        af_final = ff_af_chain(False, silence_threshold_db, silence_min_ms)
        run_ffmpeg(["-i", str(extracted), "-af", af_final, "-ar", "48000", "-ac", "2", str(out_wav)])
        if debug:
            print(f"Fallback por silencedetect gerou {out_wav}", file=sys.stderr)

def mix_with_music(voice_wav: Path, music: Path, out_wav: Path, music_gain_db: float, ducking: bool) -> None:
    # Calcula duração da voz para loopear a música
    voice_dur = run_ffprobe_duration(voice_wav)
    if ducking:
        filter_complex = (
            "[1:a]aloop=loop=-1:size=2e+09[music_loop];"
            "[music_loop]volume={}dB[bg];"
            "[0:a][bg]sidechaincompressor=threshold=-28dB:ratio=6:attack=10:release=250:makeup=3[out]"
        ).format(music_gain_db)
        run_ffmpeg(["-i", str(voice_wav), "-i", str(music),
                    "-filter_complex", filter_complex,
                    "-map", "[out]",
                    "-t", f"{voice_dur:.3f}",
                    "-ac", "2", "-ar", "48000", str(out_wav)])
    else:
        filter_complex = (
            "[1:a]aloop=loop=-1:size=2e+09[music_loop];"
            "[music_loop]volume={}dB[mus];"
            "[0:a][mus]amix=inputs=2:duration=first:dropout_transition=3,volume=1[out]"
        ).format(music_gain_db)
        run_ffmpeg(["-i", str(voice_wav), "-i", str(music),
                    "-filter_complex", filter_complex,
                    "-map", "[out]",
                    "-t", f"{voice_dur:.3f}",
                    "-ac", "2", "-ar", "48000", str(out_wav)])

def collect_images(images_arg: list[str] | None, images_dir: str | None) -> list[Path]:
    paths: list[Path] = []
    if images_arg:
        for p in images_arg:
            pp = Path(p)
            if pp.exists():
                paths.append(pp)
    if images_dir:
        d = Path(images_dir)
        if d.exists() and d.is_dir():
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                for f in sorted(d.glob(ext)):
                    paths.append(f)
    seen = set()
    ordered: list[Path] = []
    for p in paths:
        if p.resolve() not in seen:
            ordered.append(p)
            seen.add(p.resolve())
    return ordered

def render_pdf_pages(pdf_path: Path, out_dir: Path, dpi: int = 180, rotate: int = 90) -> list[Path]:
    if fitz is None:
        raise RuntimeError("PyMuPDF não instalado. Rode: python -m pip install pymupdf")
    doc = fitz.open(str(pdf_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(len(doc)):
        page = doc.load_page(i)
        # Matriz com rotação de 90 graus no sentido horário
        mat = fitz.Matrix(dpi/72, dpi/72).prerotate(rotate)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_path = out_dir / f"page_{i+1:03d}.png"
        pix.save(str(out_path))
        paths.append(out_path)
    doc.close()
    return paths

def compute_page_durations_from_audio(audio: Path, threshold_db: int, min_sil_ms: int) -> list[float]:
    total = run_ffprobe_duration(audio)
    if total <= 0:
        raise RuntimeError("Áudio inválido para sincronização.")
    stderr = ff_silencedetect(audio, threshold_db, max(0.2, min_sil_ms/1000.0))
    sils = parse_silencedetect(stderr)
    # Considera virada de página no final de cada silêncio longo
    cut_points = [0.0]
    for s,e in sils:
        if (e - s) >= max(0.2, min_sil_ms/1000.0):
            cut_points.append(e)
    cut_points.append(total)
    # Gera durações por intervalo
    durations: list[float] = []
    for i in range(len(cut_points)-1):
        d = max(0.3, cut_points[i+1] - cut_points[i])
        durations.append(d)
    return durations

def transcribe_keywords_vosk(audio: Path, model_dir: Path, keywords: list[str]) -> list[tuple[float,str]]:
    if vosk is None:
        raise RuntimeError("Vosk não instalado. Rode: python -m pip install vosk")
    if not model_dir.exists():
        raise RuntimeError("Modelo Vosk não encontrado. Baixe um modelo pt-BR e informe em --vosk_model.")
    # Converte para WAV 16k mono PCM
    with tempfile.TemporaryDirectory() as td:
        wav16 = Path(td) / "audio16k.wav"
        run_ffmpeg(["-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav16)])
        import wave, json
        wf = wave.open(str(wav16), "rb")
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
            raise RuntimeError("Falha ao preparar áudio 16k mono PCM para Vosk.")
        model = vosk.Model(str(model_dir))
        rec = vosk.KaldiRecognizer(model, wf.getframerate())
        rec.SetWords(True)
        # Sugere gramática para priorizar palavras
        if keywords:
            try:
                rec = vosk.KaldiRecognizer(model, wf.getframerate(), json.dumps(keywords, ensure_ascii=False))
                rec.SetWords(True)
            except Exception:
                pass
        results: list[tuple[float,str]] = []
        import json as _json
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                j = _json.loads(rec.Result())
                if "result" in j:
                    for w in j["result"]:
                        word = str(w.get("word", "")).lower()
                        ts = float(w.get("start", 0.0))
                        for k in keywords:
                            if word in k.lower() or k.lower() in word:
                                results.append((ts, k))
            else:
                pass
        # final
        j = _json.loads(rec.FinalResult())
        if "result" in j:
            for w in j["result"]:
                word = str(w.get("word", "")).lower()
                ts = float(w.get("start", 0.0))
                for k in keywords:
                    if word in k.lower() or k.lower() in word:
                        results.append((ts, k))
        return sorted(results, key=lambda x: x[0])

def compute_durations_from_keywords(audio: Path, markers: list[tuple[float,str]], num_pages: int) -> list[float]:
    total = run_ffprobe_duration(audio)
    if total <= 0:
        raise RuntimeError("Áudio inválido para sincronização por palavras.")
    times = [t for t,_ in markers]
    # garante primeiro marcador no 0 se necessário
    if not times or times[0] > 0.5:
        times = [0.0] + times
    # limita quantidade à contagem de páginas
    while len(times) > num_pages:
        times.pop()
    # completa se menos que páginas
    while len(times) < num_pages:
        # divide restante igualmente
        gap = (total - (times[-1] if times else 0.0)) / (num_pages - len(times))
        times.append(times[-1] + gap)
    # calcula durações
    durations: list[float] = []
    for i in range(len(times)):
        start = times[i]
        end = times[i+1] if i+1 < len(times) else total
        durations.append(max(0.3, end - start))
    return durations

def build_video_from_images_with_durations(images: list[Path], durations: list[float], size: str, fps: int, tmpdir: Path) -> Path:
    # Gera segmentos por página e concatena em um único MP4 sem áudio
    segs: list[Path] = []
    w, h = size.split("x")
    for idx, (img, dur) in enumerate(zip(images, durations)):
        seg = tmpdir / f"page_{idx:03d}.mp4"
        vf = f"scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1"
        run_ffmpeg([
            "-loop", "1", "-t", f"{dur:.3f}", "-i", str(img),
            "-vf", vf,
            "-r", str(fps),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium", "-tune", "stillimage",
            str(seg)
        ])
        segs.append(seg)
    # concat
    list_txt = tmpdir / "concat_pages.txt"
    with list_txt.open("w", encoding="utf-8") as f:
        for p in segs:
            f.write(f"file '{p.as_posix()}'\n")
    pages_video = tmpdir / "pages_video.mp4"
    run_ffmpeg(["-f", "concat", "-safe", "0", "-i", str(list_txt), "-c", "copy", str(pages_video)])
    return pages_video

def write_srt(segments: list[tuple[float,float,str]], out_srt: Path) -> None:
    def fmt_time(t: float) -> str:
        h = int(t // 3600); m = int((t % 3600) // 60); s = int(t % 60); ms = int((t - int(t)) * 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
    with out_srt.open("w", encoding="utf-8") as f:
        for idx,(st,ed,txt) in enumerate(segments, start=1):
            f.write(f"{idx}\n{fmt_time(st)} --> {fmt_time(ed)}\n{txt}\n\n")

def generate_subtitles_faster_whisper(audio: Path, model_size: str = "small", language: str = "pt", compute_type: str = "int8") -> list[tuple[float,float,str]]:
    if WhisperModel is None:
        raise RuntimeError("faster-whisper não instalado. Rode: python -m pip install faster-whisper")
    model = WhisperModel(model_size, device="cpu", compute_type=compute_type)
    segments, _info = model.transcribe(str(audio), language=language, vad_filter=True, vad_parameters={"min_silence_duration_ms": 500})
    out: list[tuple[float,float,str]] = []
    for seg in segments:
        out.append((float(seg.start), float(seg.end), seg.text.strip()))
    return out

def generate_subtitles_vosk(audio: Path, model_dir: Path, language: str = "pt") -> list[tuple[float,float,str]]:
    if vosk is None:
        raise RuntimeError("Vosk não instalado. Rode: python -m pip install vosk")
    if not model_dir.exists():
        raise RuntimeError("Modelo Vosk não encontrado.")
    with tempfile.TemporaryDirectory() as td:
        wav16 = Path(td) / "audio16k.wav"
        run_ffmpeg(["-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "wav", str(wav16)])
        import wave, json
        wf = wave.open(str(wav16), "rb")
        model = vosk.Model(str(model_dir))
        rec = vosk.KaldiRecognizer(model, 16000)
        rec.SetWords(True)
        import json as _json
        words: list[dict] = []
        while True:
            data = wf.readframes(4000)
            if len(data) == 0:
                break
            if rec.AcceptWaveform(data):
                j = _json.loads(rec.Result())
                if "result" in j:
                    words.extend(j["result"])
        j = _json.loads(rec.FinalResult())
        if "result" in j:
            words.extend(j["result"])
        # Agrupa palavras em blocos de ~6 segundos
        segments: list[tuple[float,float,str]] = []
        cur_text: list[str] = []
        cur_start = None
        last_end = None
        for w in words:
            start = float(w.get("start", 0.0)); end = float(w.get("end", start))
            txt = str(w.get("word", "")).strip()
            if cur_start is None:
                cur_start = start
            cur_text.append(txt)
            last_end = end
            if last_end - cur_start >= 6.0:
                segments.append((cur_start, last_end, " ".join(cur_text)))
                cur_text = []; cur_start = None; last_end = None
        if cur_text and cur_start is not None and last_end is not None:
            segments.append((cur_start, last_end, " ".join(cur_text)))
        return segments

def make_video_single_image(image: Path, audio: Path, out_mp4: Path, size: str, fps: int) -> None:
    w, h = size.split("x")
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},"
        "zoompan=z='min(zoom+0.0004,1.06)':d=125,setsar=1"
    )
    dur = run_ffprobe_duration(audio)
    if dur <= 0.1:
        raise RuntimeError("Áudio processado com duração ~0s.")
    run_ffmpeg([
        "-loop", "1", "-framerate", str(fps), "-i", str(image),
        "-i", str(audio),
        "-vf", vf,
        "-t", f"{dur:.3f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium",
        "-tune", "stillimage",
        "-c:a", "aac", "-b:a", "192k",
        str(out_mp4)
    ])

def make_video_slideshow(images: list[Path], audio: Path, out_mp4: Path, size: str, fps: int) -> None:
    duration = run_ffprobe_duration(audio)
    if duration <= 0 or len(images) == 0:
        raise RuntimeError("Duração de áudio inválida ou sem imagens.")
    per = max(3.0, duration / len(images))
    inputs: list[str] = []
    for img in images:
        inputs += ["-loop", "1", "-t", f"{per:.3f}", "-i", str(img)]
    w, h = size.split("x")
    chains = []
    for i in range(len(images)):
        chains.append(f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=increase,crop={w}:{h},setsar=1,format=yuv420p[v{i}]")
    if len(images) == 1:
        vmap = "[v0]"
        filter_complex = ",".join(chains)
    else:
        xfade_stream = "[v0][v1]xfade=transition=fade:duration=0.8:offset={:.3f}[x1]".format(per - 0.8)
        xfade_chains = [",".join(chains), xfade_stream]
        for idx in range(2, len(images)):
            xfade_chains.append("[x{prev}][v{cur}]xfade=transition=fade:duration=0.8:offset={off:.3f}[x{n}]".format(
                prev=idx - 1, cur=idx, off=(per - 0.8), n=idx
            ))
        filter_complex = ";".join(xfade_chains)
        vmap = f"[x{len(images) - 1}]"
    run_ffmpeg(inputs + [
        "-i", str(audio),
        "-filter_complex", filter_complex,
        "-map", vmap, "-map", f"{len(images)}:a",
        "-r", str(fps),
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "medium",
        "-c:a", "aac", "-b:a", "192k",
        str(out_mp4)
    ])

def main() -> None:
    parser = argparse.ArgumentParser(description="Gera vídeo de audiolivro infantil para YouTube a partir de MP3 humano")
    parser.add_argument("--input", help="Caminho do áudio MP3 (voz humana)")
    parser.add_argument("--images", nargs="*", help="Lista de imagens em ordem (jpg/png/webp)")
    parser.add_argument("--images_dir", help="Pasta com imagens (serão ordenadas pelo nome)")
    parser.add_argument("--bg_music", help="Caminho para música de fundo (mp3/wav) opcional")
    parser.add_argument("--music_db", type=float, default=-10.0, help="Ganho da música em dB, ex: -20 (mais baixo)")
    parser.add_argument("--ducking", action="store_true", help="Ativa ducking (música abaixa quando há voz)")
    parser.add_argument("--size", default="1920x1080", help="Tamanho do vídeo (padrão 1920x1080)")
    parser.add_argument("--fps", type=int, default=30, help="FPS do vídeo (padrão 30)")
    parser.add_argument("--out", help="Arquivo MP4 de saída")
    parser.add_argument("--no_silence_cut", action="store_true", help="Desliga o corte automático de silêncio")
    parser.add_argument("--silence_threshold_db", type=int, default=-35, help="Limite dB para detecção de silêncio (ex.: -35)")
    parser.add_argument("--silence_min_ms", type=int, default=900, help="Duração mínima do silêncio em ms (ex.: 250)")
    parser.add_argument("--denoise_nf", type=int, default=-25, help="Força do afftdn (mais negativo = mais redução)")
    parser.add_argument("--gate", action="store_true", help="Ativa noise gate (reduz ruído entre falas)")
    parser.add_argument("--deesser", action="store_true", help="Ativa de-esser leve")
    parser.add_argument("--target_lufs", type=int, default=-16, help="Normalização LUFS alvo (ex.: -16)")
    parser.add_argument("--bedtime", action="store_true", help="Modo para dormir: voz suave, quente e relaxante com volume mais baixo")
    parser.add_argument("--debug", action="store_true", help="Mostra logs de debug (silencedetect etc.)")
    parser.add_argument("--pdf", help="Documento PDF com páginas para sincronizar")
    parser.add_argument("--sync_mode", choices=["auto","none","keywords"], default="none", help="auto=pausas; keywords=detectar palavras; none=distribuir igualmente")
    parser.add_argument("--page_silence_threshold_db", type=int, default=-35, help="Threshold dB p/ detectar pausas de virada de página")
    parser.add_argument("--page_min_silence_ms", type=int, default=900, help="Duração mínima de pausa p/ virada de página (ms)")
    parser.add_argument("--keywords", nargs="*", help="Lista de palavras-chave na ordem (ex.: capa 'pagina 1' 'pagina 2')")
    parser.add_argument("--vosk_model", help="Pasta do modelo Vosk pt-BR")
    parser.add_argument("--preset_keywords", choices=["capa_paginas"], help="Gera palavras automaticamente: 'capa', 'pagina 1..N'")
    parser.add_argument("--pages_count", type=int, help="Número de páginas para presets (se não informado, usa páginas do PDF)")
    parser.add_argument("--advance_words", nargs="*", help="Palavras genéricas para avançar página (ex.: proxima 'proxima pagina' 'próxima página')")
    parser.add_argument("--use_project_dirs", action="store_true", help="Usa pastas padrão input/* e output/ do projeto (auto)")
    parser.add_argument("--subs", choices=["none","srt","burn"], default="none", help="Gera legendas: none, srt (arquivo), burn (queimadas no vídeo)")
    parser.add_argument("--subs_model", default="small", help="Modelo do faster-whisper (tiny, base, small, medium)")
    parser.add_argument("--vosk_subs_model", help="Pasta do modelo Vosk para fallback de legendas")
    args = parser.parse_args()

    ensure_ffmpeg()
    base = Path.cwd()
    proj = ensure_project_dirs(base)

    # Seleciona áudio
    src: Path | None = Path(args.input) if args.input else None
    if src is None:
        # tenta pegar o mais recente em input/audio
        src = find_latest_file(proj["audio"], ["*.mp3", "*.wav", "*.m4a"])  # mais recente
    if src is None or not src.exists():
        print(f"Coloque seu áudio em {proj['audio']} (mp3/wav) ou informe --input.", file=sys.stderr); sys.exit(1)

    images = collect_images(args.images, args.images_dir)
    pdf_pages: list[Path] = []
    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print("PDF não encontrado.", file=sys.stderr); sys.exit(1)
    else:
        # tenta PDF mais recente em input/pdf
        _pdf = find_latest_file(proj["pdf"], ["*.pdf"])
        if _pdf is not None:
            args.pdf = str(_pdf)
            pdf_path = _pdf

    # Se imagens não foram passadas e não há PDF, tenta usar input/images
    if len(images) == 0 and not args.pdf:
        img_dir = proj["images"]
        images = collect_images(None, str(img_dir))

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        voice_wav = tmp / "voice_48k.wav"
        voice_proc = tmp / "voice_proc.wav"
        final_audio = tmp / "final_audio.wav"

        convert_to_wav_48k_stereo(src, voice_wav)

        process_voice(
            voice_wav,
            voice_proc,
            disable_silence_cut=args.no_silence_cut,
            silence_threshold_db=args.silence_threshold_db,
            silence_min_ms=args.silence_min_ms,
            denoise_nf=args.denoise_nf,
            enable_gate=args.gate,
            enable_deesser=args.deesser,
            target_lufs=args.target_lufs,
            bedtime_mode=args.bedtime,
            debug=args.debug
        )

        final_audio_path = voice_proc
        # Música: se não informada, tenta pegar a mais recente em input/music
        bg_path: Path | None = Path(args.bg_music) if args.bg_music else find_latest_file(proj["music"], ["*.mp3", "*.wav", "*.m4a", "*.flac", "*.aac", "*.ogg"])  # noqa
        if bg_path:
            print(f"Música encontrada: {bg_path}")
            if not bg_path.exists():
                print("Música de fundo não encontrada, seguindo sem música...", file=sys.stderr)
            else:
                print(f"Mixando música com ganho {args.music_db}dB, ducking={'sim' if args.ducking else 'não'}")
                mix_with_music(voice_proc, bg_path, final_audio, args.music_db, args.ducking)
                final_audio_path = final_audio
        else:
            print("Nenhuma música encontrada em input/music/")

        # Saída: se não informada, salva em output/<nome_do_audio>.mp4
        out_mp4 = Path(args.out) if args.out else (proj["output"] / f"{src.stem}.mp4")
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        if args.pdf:
            # Renderiza páginas do PDF
            pages_dir = tmp / "pdf_pages"
            pdf_pages = render_pdf_pages(pdf_path, pages_dir, dpi=180)
            if len(pdf_pages) == 0:
                print("PDF sem páginas renderizáveis.", file=sys.stderr); sys.exit(1)
            if args.sync_mode == "keywords":
                if not args.vosk_model:
                    print("Para keywords, informe --vosk_model (modelo Vosk pt-BR).", file=sys.stderr); sys.exit(1)
                # Monta lista de palavras: prioridades -> keywords explícitas > preset > advance_words
                vocab: list[str] = []
                num_pages = len(pdf_pages)
                # Preset automático "capa, pagina 1..N"
                if args.preset_keywords == "capa_paginas":
                    total_pages = args.pages_count or num_pages
                    total_pages = max(1, total_pages)
                    vocab.append("capa")
                    for i in range(1, total_pages + 1):
                        vocab.append(f"pagina {i}")
                        vocab.append(f"página {i}")
                # Keywords explícitas do usuário
                if args.keywords:
                    for k in args.keywords:
                        if k not in vocab:
                            vocab.append(k)
                # Palavras de avanço genéricas (próxima página, etc.)
                if args.advance_words:
                    for w in args.advance_words:
                        if w not in vocab:
                            vocab.append(w)
                    # Sempre incluir variantes sem acento
                    for w in list(args.advance_words):
                        w2 = w.replace("á", "a").replace("ã", "a").replace("â", "a")
                        if w2 not in vocab:
                            vocab.append(w2)
                if not vocab:
                    print("Nenhuma palavra-chave definida. Use --keywords, --preset_keywords ou --advance_words.", file=sys.stderr); sys.exit(1)
                markers = transcribe_keywords_vosk(final_audio_path, Path(args.vosk_model), vocab)
                # Converte marcadores em durações no tamanho das páginas do PDF
                durs = compute_durations_from_keywords(final_audio_path, markers, num_pages)
            elif args.sync_mode == "auto":
                durs = compute_page_durations_from_audio(final_audio_path, args.page_silence_threshold_db, args.page_min_silence_ms)
                # Ajusta contagem de durações = número de páginas
                if len(durs) < len(pdf_pages):
                    # Preenche últimas páginas com duração mínima de 2s
                    durs = durs + [2.0] * (len(pdf_pages) - len(durs))
                elif len(durs) > len(pdf_pages):
                    durs = durs[:len(pdf_pages)]
            else:
                # Distribui igualmente
                total = run_ffprobe_duration(final_audio_path)
                per = max(2.0, total / len(pdf_pages))
                durs = [per] * len(pdf_pages)
            pages_video = build_video_from_images_with_durations(pdf_pages, durs, args.size, args.fps, tmp)
            # Legendas (opcionais)
            srt_path: Path | None = None
            if args.subs in ("srt", "burn"):
                try:
                    segs = generate_subtitles_faster_whisper(final_audio_path, model_size=args.subs_model)
                except Exception:
                    if args.vosk_subs_model:
                        segs = generate_subtitles_vosk(final_audio_path, Path(args.vosk_subs_model))
                    else:
                        segs = []
                if segs:
                    srt_path = (Path.cwd() / "output" / f"{src.stem}.srt")
                    srt_path.parent.mkdir(parents=True, exist_ok=True)
                    write_srt(segs, srt_path)
            # Une vídeo de páginas com áudio final (e queima legendas se solicitado)
            if args.subs == "burn" and srt_path and srt_path.exists():
                run_ffmpeg(["-i", str(pages_video), "-vf", f"subtitles={srt_path.as_posix()}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp/"burned.mp4")])
                pages_video = tmp/"burned.mp4"
            run_ffmpeg(["-i", str(pages_video), "-i", str(final_audio_path), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", str(out_mp4)])
        else:
            if len(images) == 0:
                print("Nenhuma imagem fornecida. Use --images/--images_dir ou forneça --pdf.", file=sys.stderr); sys.exit(1)
            if len(images) == 1:
                # Legendas (opcionais)
                srt_path: Path | None = None
                if args.subs in ("srt", "burn"):
                    try:
                        segs = generate_subtitles_faster_whisper(final_audio_path, model_size=args.subs_model)
                    except Exception:
                        if args.vosk_subs_model:
                            segs = generate_subtitles_vosk(final_audio_path, Path(args.vosk_subs_model))
                        else:
                            segs = []
                    if segs:
                        srt_path = (Path.cwd() / "output" / f"{src.stem}.srt")
                        srt_path.parent.mkdir(parents=True, exist_ok=True)
                        write_srt(segs, srt_path)
                if args.subs == "burn" and srt_path and srt_path.exists():
                    # Gera vídeo base e depois reabre para queimar SRT com libass
                    base_mp4 = Path.cwd() / "output" / f"{src.stem}_base.mp4"
                    base_mp4.parent.mkdir(parents=True, exist_ok=True)
                    make_video_single_image(images[0], final_audio_path, base_mp4, args.size, args.fps)
                    run_ffmpeg(["-i", str(base_mp4), "-vf", f"subtitles={srt_path.as_posix()}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4)])
                else:
                    make_video_single_image(images[0], final_audio_path, out_mp4, args.size, args.fps)
            else:
                # Slideshow com opção de queimar ou apenas gerar SRT separado
                srt_path: Path | None = None
                temp_video = out_mp4
                if args.subs in ("srt", "burn"):
                    try:
                        segs = generate_subtitles_faster_whisper(final_audio_path, model_size=args.subs_model)
                    except Exception:
                        if args.vosk_subs_model:
                            segs = generate_subtitles_vosk(final_audio_path, Path(args.vosk_subs_model))
                        else:
                            segs = []
                    if segs:
                        srt_path = (Path.cwd() / "output" / f"{src.stem}.srt")
                        srt_path.parent.mkdir(parents=True, exist_ok=True)
                        write_srt(segs, srt_path)
                if args.subs == "burn" and srt_path and srt_path.exists():
                    temp_video = (Path.cwd() / "output" / f"{src.stem}_base.mp4")
                    make_video_slideshow(images, final_audio_path, temp_video, args.size, args.fps)
                    run_ffmpeg(["-i", str(temp_video), "-vf", f"subtitles={srt_path.as_posix()}", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4)])
                else:
                    make_video_slideshow(images, final_audio_path, out_mp4, args.size, args.fps)

        dur = run_ffprobe_duration(final_audio_path)
        print(f"Vídeo pronto: {out_mp4} | duração ~ {dur:.1f}s")

if __name__ == "__main__":
    main()