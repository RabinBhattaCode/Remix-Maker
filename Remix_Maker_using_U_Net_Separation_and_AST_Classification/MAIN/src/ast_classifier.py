from pathlib import Path

import numpy as np
import torch
import torchaudio

from .config import SAMPLE_RATE

# Main sources for this file are:
# Lab 4: pretrained model loading, freeze/eval pattern
# Gong et al. 2021 (AST: Audio Spectrogram Transformer, Interspeech): model architecture and AudioSet pretraining
# Gemmeke et al. 2017 (AudioSet, ICASSP): 527-class label taxonomy used by AST
# HuggingFace Transformers AST docs: ASTFeatureExtractor + ASTForAudioClassification API
# https://huggingface.co/docs/transformers/model_doc/audio-spectrogram-transformer


AST_MODEL_ID_DEFAULT = "MIT/ast-finetuned-audioset-10-10-0.4593"
REMIX_CATEGORY_ROCK = "rock"
REMIX_CATEGORY_ELECTRONIC = "electronic"
REMIX_CATEGORY_POP = "pop"
REMIX_CATEGORY_OTHER = "other"
REMIX_CATEGORIES = [REMIX_CATEGORY_ROCK, REMIX_CATEGORY_ELECTRONIC, REMIX_CATEGORY_POP, REMIX_CATEGORY_OTHER]
REMIX_CATEGORY_TO_GENRE = {REMIX_CATEGORY_ROCK: "jersey", REMIX_CATEGORY_ELECTRONIC: "trap",
                            REMIX_CATEGORY_POP: "house", REMIX_CATEGORY_OTHER: "garage"}
_CATEGORY_KEYWORDS_STRONG = {
    REMIX_CATEGORY_ROCK: ["rock music", "punk rock", "heavy metal", "hard rock", "alternative rock", "indie rock", "blues"],
    REMIX_CATEGORY_ELECTRONIC: ["electronic music", "electronic dance music", "techno", "house music", "electronica", "dubstep", "drum and bass", "trance music", "ambient music", "synthesizer"],
    REMIX_CATEGORY_POP: ["pop music", "soul music", "rhythm and blues", "hip hop music", "funk", "disco"],
}
# REMIX_CATEGORY_OTHER is the fallback so no keywords needed

_IGNORE_LABEL_KEYWORDS = ["speech", "conversation", "narration", "babbling", "shouting", "yell", "screaming", "laughter", "crying", "cough", "sneeze",
                           "animal", "dog", "cat", "bird", "insect", "thunder", "rain", "wind", "vehicle", "engine", "car", "train", "aircraft", "noise",
                           "percussion", "drum", "drum kit", "drum machine", "snare", "bass drum", "cymbal", "hi-hat", "tambourine", "maraca", "gong"]

# Step 1a: Audio utility,  convert stereo waveform to mono
def _to_mono(waveform):
    if waveform.dim() == 1: return waveform
    if waveform.shape[0] == 1: return waveform.squeeze(0)
    return waveform.mean(dim=0)

# Step 1b: Audio utility, fix transposed channel/sample dims from numpy arrays
def _fix_channel_order(waveform):
    if waveform.dim() == 2 and waveform.shape[0] > waveform.shape[1] and waveform.shape[1] <= 8:
        return waveform.transpose(0, 1)
    return waveform

# Step 1c: Accept file path, tensor, numpy array, or (waveform, sr) tuple then convert to mono tensor + sr
def _prepare_audio_waveform(audio_path_or_waveform, sample_rate=None):
    if isinstance(audio_path_or_waveform, (str, Path)):
        wav, sr = torchaudio.load(str(audio_path_or_waveform))
        return _to_mono(wav).float(), int(sr)
    if isinstance(audio_path_or_waveform, tuple) and len(audio_path_or_waveform) == 2:
        waveform_obj, sr = audio_path_or_waveform
        return _to_mono(_fix_channel_order(torch.as_tensor(waveform_obj).float())).float(), int(sr)
    waveform = _fix_channel_order(torch.as_tensor(audio_path_or_waveform).float())
    return _to_mono(waveform).float(), int(SAMPLE_RATE if sample_rate is None else sample_rate)

def _select_torch_device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

# Step 2: Keyword matching helper used in label to category scoring
def _has_any_keyword(label_lower, keywords):
    return any(k in label_lower for k in keywords)

# Step 3: Load pretrained AST model from HuggingFace Hub 
def load_ast_classifier(model_id=AST_MODEL_ID_DEFAULT, device=None, local_files_only=False):
    try:
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
        from transformers.utils import is_torch_available
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("transformers is required: pip install transformers") from exc
    except ImportError as exc:
        raise ImportError("transformers could not load AST classes. Use torch==2.2.2 with transformers<5.") from exc
    if not is_torch_available():
        raise RuntimeError("transformers torch backend unavailable. Install torch==2.2.2 and transformers<5.")
    model_device = torch.device(device) if device is not None else _select_torch_device()
    fe = ASTFeatureExtractor.from_pretrained(model_id, local_files_only=local_files_only)
    model = ASTForAudioClassification.from_pretrained(model_id, local_files_only=local_files_only)
    model.to(model_device).eval()
    return {"model_id": model_id, "device": model_device, "feature_extractor": fe, "model": model}

# Step 4: Run AST forward pass, resample to 16kHz, extract features, return top-k AudioSet labels
def classify_audio_with_ast(audio_path_or_waveform, top_k=10, ast_model=None,
                             sample_rate=None, model_id=AST_MODEL_ID_DEFAULT, device=None, local_files_only=False):
    ast_model = ast_model or load_ast_classifier(model_id=model_id, device=device, local_files_only=local_files_only)
    fe, model, model_device = ast_model["feature_extractor"], ast_model["model"], ast_model["device"]
    waveform_mono, sr = _prepare_audio_waveform(audio_path_or_waveform, sample_rate=sample_rate)
    target_sr = int(fe.sampling_rate)
    if sr != target_sr:
        waveform_mono = torchaudio.functional.resample(waveform_mono.unsqueeze(0), sr, target_sr).squeeze(0)
    audio_np = waveform_mono.detach().cpu().numpy().astype(np.float32)
    inputs = {k: v.to(model_device) for k, v in fe(audio_np, sampling_rate=target_sr, return_tensors="pt").items()}
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits.squeeze(0), dim=-1)
    k = max(1, min(int(top_k), int(probs.numel())))
    values, indices = torch.topk(probs, k)
    id2label = model.config.id2label
    return [{"label": str(id2label.get(int(i), f"class_{int(i)}")), "score": float(s)} for s, i in zip(values.tolist(), indices.tolist())]

# Step 5a: Sum AST label scores per genre category using keyword matching 
def score_ast_labels_by_remix_category(labels_with_scores):
    rows = []
    for item in labels_with_scores:
        if isinstance(item, dict):
            rows.append((str(item.get("label", "")), float(item.get("score", 0.0))))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            rows.append((str(item[0]), float(item[1])))
    scores = {c: 0.0 for c in REMIX_CATEGORIES}
    for label, score in rows:
        ll = label.lower()
        if _has_any_keyword(ll, _IGNORE_LABEL_KEYWORDS): continue
        for category, keywords in _CATEGORY_KEYWORDS_STRONG.items():
            if _has_any_keyword(ll, keywords):
                scores[category] += float(score)
    return scores

# Step 5b: Pick highest scoring category, so fall back to 'other' if score is zero or too vauge
def map_ast_labels_to_remix_category(labels_with_scores):
    scores = score_ast_labels_by_remix_category(labels_with_scores)
    best, best_score = max(scores.items(), key=lambda x: x[1])
    total = sum(scores.values())
    if best_score <= 0 or (total > 0 and best_score / total < 0.40):
        return REMIX_CATEGORY_OTHER
    return best

# Step 5c: Convert genre category to drum loop genre name 
def map_remix_category_to_genre(category):
    return REMIX_CATEGORY_TO_GENRE.get(category, REMIX_CATEGORY_TO_GENRE[REMIX_CATEGORY_OTHER])

# Step 6: Full pipeline: classify audio -> map to genre category -> return loop genre + debug info
def choose_genre_loop_from_audio(audio, top_k=10, ast_model=None,
                                  sample_rate=None, model_id=AST_MODEL_ID_DEFAULT, device=None, local_files_only=False):
    ast_model = ast_model or load_ast_classifier(model_id=model_id, device=device, local_files_only=local_files_only)
    labels = classify_audio_with_ast(audio, top_k=top_k, ast_model=ast_model, sample_rate=sample_rate, local_files_only=local_files_only)
    category = map_ast_labels_to_remix_category(labels)
    return {"selected_genre": map_remix_category_to_genre(category), "remix_category": category,
            "labels_with_scores": labels, "model_id": str(ast_model.get("model_id", model_id))}
