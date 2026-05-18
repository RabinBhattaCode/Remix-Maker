import re
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio
from .ast_classifier import choose_genre_loop_from_audio
from .config import (CLIP_FRAMES, DRUM_LOOP_ROOT, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE,)
from .separator import extract_separator_feature_from_waveform, load_separator_checkpoint

try:
    import librosa
    HAS_LIBROSA = True
except ModuleNotFoundError:
    librosa = None
    HAS_LIBROSA = False

from scipy.ndimage import median_filter

# References:
# FMP Ch.2 (Muller) - STFT, Hann window, inverse STFT for spectral resynthesis
# FMP Ch.6 (Muller) - onset detection, spectral novelty, peak picking, tempo/beat
# https://www.audiolabs-erlangen.de/resources/MIR/FMP/C6/C6S1_OnsetDetection.html
# https://www.audiolabs-erlangen.de/resources/MIR/FMP/C6/C6S2_TempoBeat.html


# Genre and BPM constants
REMIX_GENRES = ["house", "trap", "garage", "jersey"]
GENRE_KEYWORDS = {"house": ["house"], "trap": ["trap"], "garage": ["garage"], "jersey": ["jersey"]}
GENRE_METER = {genre: 4 for genre in REMIX_GENRES}
DEFAULT_GENRE_BPM = {"house": 121.0, "trap": 154.0, "garage": 130.0, "jersey": 140.0}

# Audio loading and conversion helpers
def _to_mono(w):
    if w.dim() == 1: return w
    if w.shape[0] == 1: return w.squeeze(0)
    return w.mean(dim=0)

def _normalize_genre_name(genre):
    return str(genre).strip().lower().replace("-", "_").replace(" ", "_")

def _resample_if_needed(waveform, sr, target_sr=SAMPLE_RATE):
    if sr == target_sr: return waveform, sr
    return torchaudio.functional.resample(waveform, orig_freq=sr, new_freq=target_sr), target_sr

#  Median filter for mask smoothing along time axis
def _median_filter_time_2d(x, kernel_size):
    k = int(kernel_size)
    if k <= 1: return x
    if k % 2 == 0: k += 1
    return torch.from_numpy(median_filter(x.numpy(), size=(1, k))).float()

# Normalize separator features using per bin training stats
def _normalize_separator_feature(feat, mix_mean=None, mix_std=None):
    if mix_mean is not None and mix_std is not None:
        mm, ms = mix_mean.squeeze(0), mix_std.squeeze(0)
        if mm.shape[0] == feat.shape[0]:
            return (feat - mm) / ms
    local_mean = feat.mean(dim=1, keepdim=True)
    local_std  = feat.std(dim=1, keepdim=True) + 1e-6
    return (feat - local_mean) / local_std

# Predict drum mask from full waveform using trained separator
def separator_mask_from_waveform(separator_model, waveform_mono, device, separator_feature_mode="mel_db",
                                  separator_n_fft=N_FFT, separator_n_mels=N_MELS, separator_stft_n_freq_bins=None,
                                  mask_threshold=None, mask_median_kernel=1, mix_mean=None, mix_std=None):
    separator_model.eval()
    feat = extract_separator_feature_from_waveform(waveform_mono, feature_mode=separator_feature_mode,
           sample_rate=SAMPLE_RATE, n_fft=separator_n_fft, hop_length=HOP_LENGTH, n_mels=separator_n_mels,
           stft_n_freq_bins=separator_stft_n_freq_bins)
    feat_norm = _normalize_separator_feature(feat, mix_mean=mix_mean, mix_std=mix_std)
    f_bins, t_frames = feat_norm.shape
    mask_sum = torch.zeros((f_bins, t_frames), dtype=torch.float32)
    counts = torch.zeros((f_bins, t_frames), dtype=torch.float32) + 1e-8

    with torch.no_grad():
        for start in range(0, t_frames, CLIP_FRAMES):
            chunk = feat_norm[:, start : start + CLIP_FRAMES]
            valid = chunk.shape[-1]
            if valid < CLIP_FRAMES:
                chunk = F.pad(chunk, (0, CLIP_FRAMES - valid))
            inp  = chunk.unsqueeze(0).unsqueeze(0).to(device)
            mask = separator_model(inp).squeeze(0).squeeze(0).cpu()
            if mask_median_kernel > 1:
                mask = _median_filter_time_2d(mask, mask_median_kernel)
            if mask_threshold is not None:
                mask = torch.where(mask >= float(mask_threshold), mask, torch.zeros_like(mask))
            mask_sum[:, start : start + valid] += mask[:, :valid]
            counts[:, start : start + valid]   += 1.0

    return (mask_sum / counts).clamp(0.0, 1.0)

# Apply spectral mask using STFT, multiply, then inverse STFT
def apply_separator_spectral_mask(mix_mono, mask_2d, n_fft=N_FFT, hop_length=HOP_LENGTH, strength=1.0, floor=0.05):
    window = torch.hann_window(n_fft, device=mix_mono.device, dtype=mix_mono.dtype)
    spec   = torch.stft(mix_mono, n_fft=n_fft, hop_length=hop_length,
                        win_length=n_fft, window=window, return_complex=True)

    mask = mask_2d.to(spec.device).to(spec.real.dtype)
 # Align mask rows (freq bins) to spec
    if mask.shape[0] < spec.shape[0]:
        mask = torch.cat([mask, mask[-1:, :].repeat(spec.shape[0] - mask.shape[0], 1)], dim=0)
    elif mask.shape[0] > spec.shape[0]:
        mask = mask[:spec.shape[0], :]
# Align mask columns (time frames) to spec
    if mask.shape[1] < spec.shape[1]:
        mask = torch.cat([mask, mask[:, -1:].repeat(1, spec.shape[1] - mask.shape[1])], dim=1)
    elif mask.shape[1] > spec.shape[1]:
        mask = mask[:, :spec.shape[1]]

    gain          = (1.0 - float(strength) * mask).clamp(float(floor), 1.0)
    drumless_spec = spec * gain
    drums_spec    = spec - drumless_spec
    istft_kw = dict(n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
                    window=window, length=mix_mono.shape[0])
    return torch.istft(drumless_spec, **istft_kw).float(), torch.istft(drums_spec, **istft_kw).float()

# Envelope ducking fallback when spectral mask is unavailable
def apply_separator_envelope(mix_mono, activity, strength=0.75, floor=0.15):
    frames  = np.arange(activity.shape[0], dtype=np.float64) * HOP_LENGTH
    samples = np.arange(mix_mono.shape[0], dtype=np.float64)
    gain    = np.clip(1.0 - strength * np.interp(samples, frames, activity.numpy()), floor, 1.0)
    mix_np  = mix_mono.numpy().astype(np.float64)
    return torch.from_numpy(mix_np * gain).float(), torch.from_numpy(mix_np * (1.0 - gain)).float(), torch.from_numpy(gain).float()

# Parse BPM and bar count from loop filename
def _parse_bpm_from_name(name_lower):
    m = re.search(r"(\d+(?:\.\d+)?)\s*bpm", name_lower)
    return float(m.group(1)) if m else None

def _parse_bars_from_name(name_lower):
    m = re.search(r"(\d+)\s*bars?", name_lower)
    return int(m.group(1)) if m else None

# Estimate bar count from audio duration
# Reference: FMP C6S2 beat period formula,  1 bar = meter x (60 / BPM) seconds (Muller)
def _estimate_bars_from_audio(path, bpm, meter=4):
    if not bpm or bpm <= 0: return 1
    try:
        info = torchaudio.info(str(path))
        bars = int(round((info.num_frames / info.sample_rate) / (meter * 60.0 / bpm)))
        return max(1, bars)
    except Exception:
        return 1

# Score loop file candidates by genre keyword, BPM, and bar count
def _candidate_score(genre, stem_lower, bpm, bars):
    return 3 * (GENRE_KEYWORDS[genre][0] in stem_lower) + 2 * (bpm is not None) + (bars is not None)

# Scan loop folder and index best match per genre
def discover_genre_loops(loop_dir=DRUM_LOOP_ROOT):
    table = {g: {"path": None, "source_bpm": float(DEFAULT_GENRE_BPM[g]), "bars": 1, "score": -1}
             for g in REMIX_GENRES}
    for wav_path in sorted(list(Path(loop_dir).glob("*.wav")) + list(Path(loop_dir).glob("*.mp3"))):
        stem_lower = wav_path.stem.lower().replace("-", " ")
        bpm  = _parse_bpm_from_name(stem_lower)
        bars = _parse_bars_from_name(stem_lower)
        for genre in [g for g, kws in GENRE_KEYWORDS.items() if any(k in stem_lower for k in kws)]:
            meter         = GENRE_METER.get(genre, 4)
            resolved_bpm  = float(bpm) if bpm is not None else float(DEFAULT_GENRE_BPM[genre])
            resolved_bars = bars if bars is not None else _estimate_bars_from_audio(wav_path, resolved_bpm, meter)
            score = _candidate_score(genre, stem_lower, bpm, bars)
            if score > table[genre]["score"]:
                table[genre] = {"path": wav_path, "source_bpm": resolved_bpm,
                                "bars": max(1, int(resolved_bars)), "score": score}
    return table

# Detect first percussive onset using HPSS + spectral novelty
def detect_first_percussive_onset_time(waveform_mono, sample_rate=SAMPLE_RATE, max_search_seconds=12.0, backoff_s=0.03):
    if not HAS_LIBROSA: return 0.0, "fallback_no_librosa"
    y = waveform_mono.detach().cpu().numpy().astype(np.float32)
    if y.ndim != 1 or len(y) < 2048: return 0.0, "fallback_short_audio"
    if max_search_seconds and max_search_seconds > 0:
        y = y[:int(max_search_seconds * sample_rate)]
    if len(y) < 2048: return 0.0, "fallback_short_audio"

    try:
        _, y_perc = librosa.effects.hpss(y)
        onset_env = librosa.onset.onset_strength(y=y_perc, sr=sample_rate, hop_length=HOP_LENGTH, aggregate=np.median)
        # pre_max, post_max, pre_avg, post_avg, delta are peak-picking window params (FMP C6S1)
        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sample_rate,
                        hop_length=HOP_LENGTH, units="frames", pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.2, wait=0)
        if onset_frames.size == 0: return 0.0, "fallback_no_onset"
        onset_t = float(librosa.frames_to_time(int(onset_frames[0]), sr=sample_rate, hop_length=HOP_LENGTH))
        return max(0.0, onset_t - float(max(0.0, backoff_s))), "librosa_percussive_onset"
    except Exception:
        return 0.0, "fallback_onset_error"

# Detect low frequency onset times (kick/bass band, 20-220 Hz)
def detect_low_frequency_onset_times(waveform_mono, sample_rate=SAMPLE_RATE, max_search_seconds=30.0, fmin_hz=20.0, fmax_hz=220.0):
    if not HAS_LIBROSA: return np.array([], dtype=np.float64), "fallback_no_librosa"
    y = waveform_mono.detach().cpu().numpy().astype(np.float32)
    if y.ndim != 1 or len(y) < 2048: return np.array([], dtype=np.float64), "fallback_short_audio"
    if max_search_seconds and max_search_seconds > 0:
        y = y[:int(max_search_seconds * sample_rate)]
    if len(y) < 2048: return np.array([], dtype=np.float64), "fallback_short_audio"

    try:
        spec  = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT)) ** 2
        freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=N_FFT)
        band  = (freqs >= float(fmin_hz)) & (freqs <= float(fmax_hz))
        if not np.any(band): return np.array([], dtype=np.float64), "fallback_no_band_bins"

        low_spec = spec[band, :]
        if low_spec.size == 0 or low_spec.shape[-1] < 2:
            return np.array([], dtype=np.float64), "fallback_no_band_energy"

        onset_env = librosa.onset.onset_strength(S=librosa.power_to_db(low_spec, ref=np.max),
                        sr=sample_rate, hop_length=HOP_LENGTH, aggregate=np.median)
# pre_max, post_max, pre_avg, post_avg, delta are peak-picking window params (FMP C6S1)
        onset_frames = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sample_rate,
                        hop_length=HOP_LENGTH, units="frames",
                        pre_max=3, post_max=3, pre_avg=3, post_avg=5, delta=0.2, wait=1)
        if onset_frames.size == 0: return np.array([], dtype=np.float64), "fallback_no_onset"
        return (np.asarray(librosa.frames_to_time(onset_frames, sr=sample_rate, hop_length=HOP_LENGTH),
                           dtype=np.float64), "librosa_low_onsets")
    except Exception:
        return np.array([], dtype=np.float64), "fallback_low_onset_error"

# Snap predicted bar start to nearest low-frequency onset
def refine_first_bar_with_low_onsets(predicted_time_s, low_onset_times_s, max_shift_s=0.35):
    if low_onset_times_s is None or len(low_onset_times_s) == 0:
        return float(predicted_time_s), None, 0.0, False
    arr     = np.asarray(low_onset_times_s, dtype=np.float64)
    idx     = int(np.argmin(np.abs(arr - float(predicted_time_s))))
    matched = float(arr[idx])
    shift   = float(matched - float(predicted_time_s))
    if abs(shift) <= float(max_shift_s):
        return matched, matched, shift, True
    return float(predicted_time_s), matched, shift, False

# Time stretch audio to match target BPM
# Reference: FMP C6S2 tempo  based bar alignment (Muller) librosa.effects.time_stretch (McFee et al.)
def stretch_audio_to_bpm(audio_mono, source_bpm, target_bpm):
    source_bpm, target_bpm = float(source_bpm), float(target_bpm)
    if source_bpm <= 0 or target_bpm <= 0: return audio_mono
    rate = target_bpm / source_bpm
    if abs(rate - 1.0) < 1e-3 or not HAS_LIBROSA: return audio_mono
    audio_np     = audio_mono.detach().cpu().numpy().astype(np.float32)
    stretched_np = librosa.effects.time_stretch(audio_np, rate=rate)
    if stretched_np.ndim != 1 or len(stretched_np) == 0: return audio_mono
    return torch.from_numpy(stretched_np.copy()).float()

# Load loop file and resolve genre, BPM, and bar count
def load_or_make_loop(discovered_loops, genre, loop_wav_path=None, custom_loop_bars=1):
    normalized_genre = _normalize_genre_name(genre)
    selected_genre   = normalized_genre if normalized_genre in REMIX_GENRES else REMIX_GENRES[0]
    meter = GENRE_METER.get(selected_genre, 4)

    if loop_wav_path is not None and Path(loop_wav_path).exists():
        wav, sr = torchaudio.load(str(loop_wav_path))
        wav, _  = _resample_if_needed(wav, sr, SAMPLE_RATE)
        return (_to_mono(wav), str(loop_wav_path), float(DEFAULT_GENRE_BPM[selected_genre]),
                int(max(1, custom_loop_bars)), meter, selected_genre)

    info    = discovered_loops[selected_genre]
    wav, sr = torchaudio.load(str(info["path"]))
    wav, _  = _resample_if_needed(wav, sr, SAMPLE_RATE)
    return _to_mono(wav), str(info["path"]), float(info["source_bpm"]), int(info["bars"]), meter, selected_genre

# Overlay loop onto base audio starting at first bar time.
def overlay_loop(base_mono, loop_mono, start_time_s, sample_rate=SAMPLE_RATE, loop_gain=0.8):
    out   = base_mono.clone()
    start = int(start_time_s * sample_rate)
    if start >= out.shape[0]: return out
    remaining = out.shape[0] - start
    tiled = loop_mono.repeat(-(-remaining // loop_mono.shape[0]))[:remaining]
    out[start:] += loop_gain * tiled
    return out.clamp(-1.0, 1.0)

# Step 5d: Trim leading near-silence from loop before overlay
def trim_leading_silence(audio_mono, sample_rate=SAMPLE_RATE, threshold_db=-40.0, backoff_s=0.01):
    if audio_mono.numel() == 0: return audio_mono, 0.0
    max_amp = float(audio_mono.abs().max().item())
    if max_amp <= 1e-8: return audio_mono, 0.0
    threshold_amp = max_amp * 10.0 ** (float(threshold_db) / 20.0)
    idx = torch.where(audio_mono.abs() >= threshold_amp)[0]
    if len(idx) == 0: return audio_mono, 0.0
    first_idx = max(0, int(idx[0].item()) - int(max(0.0, backoff_s) * sample_rate))
    if first_idx == 0: return audio_mono, 0.0
    return audio_mono[first_idx:], float(first_idx / sample_rate)

# Step 6: Main pipeline — load → separate → detect bar start → overlay loop
def run_pipeline_demo(separator_model, separator_checkpoint, input_audio_path,
                      output_dir, device, discovered_genre_loops,
                      genre="house", use_ast_genre_classifier=False,
                      ast_model=None, ast_top_k=10, ast_local_files_only=False,
                      manual_input_bpm=None, loop_wav_path=None,
                      custom_loop_bars=1, bpm_match_mode="input_to_loop", max_seconds=30.0,
                      attenuation_strength=0.75, manual_first_bar_time_s=None,
                      use_percussive_onset_anchor=False, onset_search_seconds=12.0, onset_backoff_s=0.03,
                      use_low_onset_refinement=True, low_onset_fmin_hz=20.0, low_onset_fmax_hz=220.0,
                      low_onset_max_shift_s=0.35, trim_loop_leading_silence=True, loop_trim_threshold_db=-40.0,
                      manual_start_offset_s=0.0, separator_feature_mode="mel_db",
                      separator_n_fft=N_FFT, separator_n_mels=N_MELS, separator_stft_n_freq_bins=None,
                      use_spectral_separator=True, separator_mask_threshold=None,
                      separator_mask_median_kernel=1, mix_mean=None, mix_std=None):

    if bpm_match_mode not in {"input_to_loop", "loop_to_input"}:
        raise ValueError("bpm_match_mode must be 'input_to_loop' or 'loop_to_input'")

    if not load_separator_checkpoint(separator_model, separator_checkpoint, device):
        raise RuntimeError("Separator checkpoint missing. Run separator training notebook first.")

    wav, _   = _resample_if_needed(*torchaudio.load(str(input_audio_path)), SAMPLE_RATE)
    mix_mono = _to_mono(wav)
    if max_seconds: mix_mono = mix_mono[:int(max_seconds * SAMPLE_RATE)]

    if not manual_input_bpm or float(manual_input_bpm) <= 0:
        raise ValueError("manual_input_bpm is required — pass the known BPM of your input track.")
    input_bpm, input_bpm_source = float(manual_input_bpm), "manual_user_input"

    mask_2d  = separator_mask_from_waveform(separator_model, mix_mono, device=device,
                    separator_feature_mode=separator_feature_mode, separator_n_fft=separator_n_fft,
                    separator_n_mels=separator_n_mels, separator_stft_n_freq_bins=separator_stft_n_freq_bins,
                    mask_threshold=separator_mask_threshold, mask_median_kernel=separator_mask_median_kernel,
                    mix_mean=mix_mean, mix_std=mix_std)
    activity = mask_2d.mean(dim=0)

    if use_spectral_separator and separator_feature_mode in {"stft_mag", "stft_logmag"}:
        drumless_mono, drums_est_mono = apply_separator_spectral_mask(mix_mono, mask_2d,
                n_fft=separator_n_fft, hop_length=HOP_LENGTH, strength=attenuation_strength, floor=0.05)
        separator_method = "spectral_mask_istft"
    else:
        drumless_mono, drums_est_mono, _ = apply_separator_envelope(mix_mono, activity,
                strength=attenuation_strength, floor=0.15)
        separator_method = "envelope_ducking"

    ast_remix_category, ast_top_labels, ast_error, genre_source = None, [], None, "manual_user_genre"
    g = _normalize_genre_name(genre)
    selected_genre_for_loop = g if g in REMIX_GENRES else REMIX_GENRES[0]

    if use_ast_genre_classifier:
        try:
            ast_result = choose_genre_loop_from_audio(mix_mono, top_k=ast_top_k,
                            ast_model=ast_model, sample_rate=SAMPLE_RATE,
                            local_files_only=ast_local_files_only)
            selected_genre_for_loop = ast_result["selected_genre"]
            ast_remix_category      = ast_result["remix_category"]
            ast_top_labels          = ast_result["labels_with_scores"]
            genre_source            = "ast_classifier_mapping"
        except Exception as exc:
            ast_error    = f"{type(exc).__name__}: {exc}"
            genre_source = "ast_classifier_failed_fallback_user_genre"

    loop_mono, loop_source, loop_source_bpm, loop_bars, loop_meter, selected_genre = load_or_make_loop(
        discovered_genre_loops, genre=selected_genre_for_loop,
        loop_wav_path=loop_wav_path, custom_loop_bars=custom_loop_bars)
    loop_source_bpm = float(DEFAULT_GENRE_BPM[selected_genre])

    if trim_loop_leading_silence:
        loop_mono, _ = trim_leading_silence(loop_mono, sample_rate=SAMPLE_RATE,
                           threshold_db=loop_trim_threshold_db, backoff_s=0.01)

    if bpm_match_mode == "input_to_loop":
        remix_bpm      = float(loop_source_bpm)
        base_original  = stretch_audio_to_bpm(mix_mono,       source_bpm=input_bpm, target_bpm=remix_bpm)
        base_drumless  = stretch_audio_to_bpm(drumless_mono,  source_bpm=input_bpm, target_bpm=remix_bpm)
        base_drums_est = stretch_audio_to_bpm(drums_est_mono, source_bpm=input_bpm, target_bpm=remix_bpm)
        loop_for_overlay = loop_mono
    else:
        remix_bpm        = float(input_bpm)
        base_original    = mix_mono
        base_drumless    = drumless_mono
        base_drums_est   = drums_est_mono
        loop_for_overlay = stretch_audio_to_bpm(loop_mono, source_bpm=loop_source_bpm, target_bpm=remix_bpm)

    if use_percussive_onset_anchor:
        onset_anchor_time_s, onset_anchor_source = detect_first_percussive_onset_time(base_original,
                sample_rate=SAMPLE_RATE, max_search_seconds=onset_search_seconds, backoff_s=onset_backoff_s)
    else:
        onset_anchor_time_s, onset_anchor_source = 0.0, "disabled"

    if int(onset_anchor_time_s * SAMPLE_RATE) >= base_original.shape[0] - 1:
        onset_anchor_time_s = 0.0
        if use_percussive_onset_anchor: onset_anchor_source += "_fallback_oob"
    predicted_first_bar_time_s = float(onset_anchor_time_s)

    if use_low_onset_refinement:
        low_onset_times_s, low_onset_source = detect_low_frequency_onset_times(base_original,
                sample_rate=SAMPLE_RATE, max_search_seconds=max_seconds,
                fmin_hz=low_onset_fmin_hz, fmax_hz=low_onset_fmax_hz)
        refined_first_bar_time_s, low_onset_matched_time_s, low_onset_shift_s, low_onset_applied = (
            refine_first_bar_with_low_onsets(predicted_first_bar_time_s, low_onset_times_s,
                                             max_shift_s=low_onset_max_shift_s))
    else:
        low_onset_times_s, low_onset_source = np.array([], dtype=np.float64), "disabled"
        refined_first_bar_time_s, low_onset_matched_time_s = predicted_first_bar_time_s, None
        low_onset_shift_s, low_onset_applied = 0.0, False

    if manual_first_bar_time_s is not None and float(manual_first_bar_time_s) >= 0.0:
        first_bar_time_s = float(manual_first_bar_time_s)
        first_bar_source = "manual_user_input"
    else:
        first_bar_time_s = max(0.0, float(refined_first_bar_time_s + manual_start_offset_s))
        first_bar_source = "heuristic_plus_low_onset" if low_onset_applied else "heuristic_onset_auto"

    remix_mono = overlay_loop(base_drumless, loop_for_overlay, first_bar_time_s,
                              sample_rate=SAMPLE_RATE, loop_gain=0.8)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem   = Path(input_audio_path).stem.replace(" ", "_")
    tagged = f"{stem}_{selected_genre}"
    paths  = {
        "original_input": output_dir / f"{tagged}_original_input.wav",
        "original":       output_dir / f"{tagged}_base_for_remix.wav",
        "drumless":       output_dir / f"{tagged}_drumless.wav",
        "drums_est":      output_dir / f"{tagged}_drums_est.wav",
        "remix":          output_dir / f"{tagged}_remix.wav",
    }
    for key, audio in zip(paths, [mix_mono, base_original, base_drumless, base_drums_est, remix_mono]):
        torchaudio.save(str(paths[key]), audio.unsqueeze(0), SAMPLE_RATE)

    return {
        "genre": selected_genre, "genre_source": genre_source,
        "ast_remix_category": ast_remix_category, "ast_top_labels": ast_top_labels, "ast_error": ast_error,
        "input_bpm": float(input_bpm), "input_bpm_source": input_bpm_source,
        "first_bar_time_s": float(first_bar_time_s), "first_bar_source": first_bar_source,
        "loop_source": loop_source, "loop_source_bpm": float(loop_source_bpm), "loop_target_bpm": float(remix_bpm),
        "separator_method": separator_method, "paths": {k: str(v) for k, v in paths.items()},
    }


def run_pipeline_demo_ast(separator_model, separator_checkpoint, input_audio_path,
                           output_dir, device, discovered_genre_loops, **kwargs):
# AST driven pipeline wrapper, soheuristic/onset alignment only
    return run_pipeline_demo(separator_model=separator_model, separator_checkpoint=separator_checkpoint,
        input_audio_path=input_audio_path, output_dir=output_dir, device=device,
        discovered_genre_loops=discovered_genre_loops, **kwargs)
