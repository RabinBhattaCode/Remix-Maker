from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .ast_classifier import (classify_audio_with_ast, map_ast_labels_to_remix_category,
map_remix_category_to_genre)


# Sources:
# Gong et al. 2021 AST paper - pretrained model used for inference
# MUSDB18 dataset (Rafii et al. 2017)


# Pick n random test tracks from MUSDB to evaluate AST on
def get_eval_tracks(musdb_root, n_items=16, split="test", seed=7):
    import musdb
    all_tracks = list(musdb.DB(root=str(musdb_root), is_wav=False))
    tracks = [t for t in all_tracks if str(getattr(t, "subset", "")).lower() == split.lower()]

    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(tracks), size=min(n_items, len(tracks)), replace=False)

    rows = []
    for i in chosen:
        t = tracks[int(i)]
        rows.append({"track_name": t.name, "split": split, "start_sec": 0.0, "duration_sec": 12.0})
    return pd.DataFrame(rows)


# get accompaniment (bass + vocals + other, no drums) as a tensor
def _get_acc_clip(track, start_sec, duration_sec):
    sr = int(track.rate)
    s = int(start_sec * sr)
    e = min(track.audio.shape[0], s + int(duration_sec * sr))
    acc = (track.targets["bass"].audio[s:e]
         + track.targets["vocals"].audio[s:e]
         + track.targets["other"].audio[s:e])
    return torch.as_tensor(acc, dtype=torch.float32).transpose(0, 1).contiguous(), sr


# Run AST on each clip and collect predictions
def run_ast_eval(clip_df, musdb_root, ast_model=None, top_k=10, local_files_only=False):
    import musdb
    tracks_by_name = {t.name: t for t in musdb.DB(root=str(musdb_root), is_wav=False)}

    rows = []
    for _, row in clip_df.iterrows():
        name = row["track_name"]
        if name not in tracks_by_name:
            continue

        clip, sr = _get_acc_clip(tracks_by_name[name], row["start_sec"], row["duration_sec"])
        labels = classify_audio_with_ast((clip, sr), top_k=top_k,
                     ast_model=ast_model, local_files_only=local_files_only)

        cat = map_ast_labels_to_remix_category(labels)
        rows.append({**row.to_dict(), "pred_bucket": cat, "pred_genre": map_remix_category_to_genre(cat), "topk_labels": labels})

    return pd.DataFrame(rows)
