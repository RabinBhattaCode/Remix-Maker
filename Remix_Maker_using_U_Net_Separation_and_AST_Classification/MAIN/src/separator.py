import random
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import Dataset
from .config import CLIP_FRAMES, HOP_LENGTH, N_FFT, N_MELS, SAMPLE_RATE

# Main sources for this file are:
# Lab 2: Training loop, ConvBlock pattern, DataLoader, normalisation, loss curve
# Lab 5: Sigmoid output activations for frame-wise predictions
# Spleeter (Hennequin et al. 2020, github.com/deezer/spleeter) U-Net mask-based separation approach and L1 loss
# Open-Unmix (Stoter et al. 2019, github.com/sigsep/open-unmix-pytorch) per frequency bin normalisation idea
# Choi et al. 2020: U-Net variants for spectrogram source separation
# He et al. 2015: Kaiming initialisation for ReLU CNNs
# FMP Ch.2 (Muller): STFT and log mag feature theory
#-------------------------------
SEPARATOR_FEATURE_MODES = {"mel_db", "stft_mag", "stft_logmag"}

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Step 1a: Compute STFT magnitude from a mono waveform
def _stft_magnitude(audio, n_fft=N_FFT, hop_length=HOP_LENGTH):
    window = torch.hann_window(n_fft, device=audio.device, dtype=audio.dtype)
    spec = torch.stft(audio.squeeze(0), n_fft=n_fft, hop_length=hop_length,
                      win_length=n_fft, window=window, return_complex=True)
    return spec.abs().unsqueeze(0)

# Step 1b: Extract spectrogram features from a waveform for inference/demo
def extract_separator_feature_from_waveform(waveform_mono, feature_mode="mel_db", sample_rate=SAMPLE_RATE,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS, stft_n_freq_bins=None):
    if feature_mode not in SEPARATOR_FEATURE_MODES:
        raise ValueError(f"feature_mode must be one of {sorted(SEPARATOR_FEATURE_MODES)}")
    if waveform_mono.dim() == 2:
        if waveform_mono.shape[0] != 1:
            waveform_mono = waveform_mono.mean(dim=0, keepdim=True)
    else:
        waveform_mono = waveform_mono.unsqueeze(0)
    if feature_mode == "mel_db":
        mel = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_fft=n_fft, win_length=n_fft,
                                                    hop_length=hop_length, n_mels=n_mels, power=2.0)(waveform_mono)
        return torchaudio.transforms.AmplitudeToDB(stype="power")(mel).squeeze(0)
    stft_mag = _stft_magnitude(waveform_mono, n_fft=n_fft, hop_length=hop_length).squeeze(0)
    if stft_n_freq_bins is not None:
        stft_mag = stft_mag[: int(stft_n_freq_bins), :]
    if feature_mode == "stft_logmag":
        stft_mag = torch.log1p(stft_mag)
    return stft_mag

# Step 2a: Dataset that loads MUSDB stems and returns spectrogram pairs
class MusdbDrumDataset(Dataset):
    def __init__(self, tracks, clips_per_track=16, random_crop=True, sample_rate=SAMPLE_RATE,
                 n_fft=N_FFT, hop_length=HOP_LENGTH, feature_mode="stft_logmag", stft_n_freq_bins=None,
                 clip_frames=CLIP_FRAMES, include_nondrum_target=False, drum_active_sampling=False, active_sampling_tries=1):
        self.tracks = tracks
        self.clips_per_track = clips_per_track
        self.random_crop = random_crop
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        if feature_mode not in SEPARATOR_FEATURE_MODES:
            raise ValueError(f"feature_mode must be one of {sorted(SEPARATOR_FEATURE_MODES)}")
        self.feature_mode = feature_mode
        self.stft_n_freq_bins = None if stft_n_freq_bins is None else int(stft_n_freq_bins)
        self.clip_frames = clip_frames
        self.include_nondrum_target = include_nondrum_target  # Enables non-drum supervision (project-specific extension)
        self.drum_active_sampling = drum_active_sampling # Prefer louder drum crops (project-specific extension)
        self.active_sampling_tries = max(1, int(active_sampling_tries))
        self.target_samples = self.clip_frames * self.hop_length

    # Normalisation stats set externally via set_normalization() after estimate_pair_stats()
        self.mix_mean = None
        self.mix_std = None
        self.drum_mean = None
        self.drum_std = None
        self.nondrum_mean = None
        self.nondrum_std = None

    def __len__(self):
        return len(self.tracks) * self.clips_per_track

    def set_normalization(self, mix_mean, mix_std, drum_mean, drum_std, nondrum_mean=None, nondrum_std=None):
        self.mix_mean = mix_mean
        self.mix_std = mix_std
        self.drum_mean = drum_mean
        self.drum_std = drum_std
        self.nondrum_mean = nondrum_mean
        self.nondrum_std = nondrum_std

    def _to_mono(self, audio_np):
        x = torch.from_numpy(audio_np).float()
        if x.ndim == 2:
            x = x.mean(dim=1)
        return x.unsqueeze(0)

    def _crop_or_pad_audio(self, audio, start_idx):
        n = audio.shape[-1]
        if n < self.target_samples:
            return F.pad(audio, (0, self.target_samples - n))
        return audio[:, start_idx : start_idx + self.target_samples]

    def _fix_frame_count(self, spec):
        t = spec.shape[-1]
        if t < self.clip_frames:
            return F.pad(spec, (0, self.clip_frames - t))
        return spec[..., : self.clip_frames]

    def _audio_to_feature(self, audio_clip):
        if self.feature_mode == "mel_db":
            mel = torchaudio.transforms.MelSpectrogram(sample_rate=self.sample_rate, n_fft=self.n_fft,
                                                        win_length=self.n_fft, hop_length=self.hop_length,
                                                        n_mels=N_MELS, power=2.0)(audio_clip)
            return torchaudio.transforms.AmplitudeToDB(stype="power")(mel)
        stft_mag = _stft_magnitude(audio_clip, n_fft=self.n_fft, hop_length=self.hop_length)
        if self.stft_n_freq_bins is not None:
            stft_mag = stft_mag[:, : self.stft_n_freq_bins, :]
        if self.feature_mode == "stft_logmag":
            return torch.log1p(stft_mag)
        return stft_mag

    def _sample_start(self, n_samples, idx, drum_audio=None):
        max_start = max(0, n_samples - self.target_samples)
        if max_start == 0:
            return 0
        if self.random_crop:
            if self.drum_active_sampling and drum_audio is not None:
                best_start, best_energy = 0, float("-inf")
                for _ in range(self.active_sampling_tries):
                    start = random.randint(0, max_start)
                    energy = self._crop_or_pad_audio(drum_audio, start).abs().mean().item()
                    if energy > best_energy:
                        best_energy = energy
                        best_start = start
                return best_start
            return random.randint(0, max_start)
        return max_start // 2

    def __getitem__(self, idx):
        track = self.tracks[idx // self.clips_per_track]
        mix_audio = self._to_mono(track.audio)
        drum_audio = self._to_mono(track.targets["drums"].audio)
        nondrum_audio = None

        if self.include_nondrum_target:
            nondrum_audio = self._to_mono(
                track.targets["bass"].audio + track.targets["vocals"].audio + track.targets["other"].audio)
        start_idx = self._sample_start(mix_audio.shape[-1], idx, drum_audio=drum_audio)
        mix_clip  = self._crop_or_pad_audio(mix_audio, start_idx)
        drum_clip = self._crop_or_pad_audio(drum_audio, start_idx)
        nondrum_clip = self._crop_or_pad_audio(nondrum_audio, start_idx) if nondrum_audio is not None else None
        mix_spec    = self._fix_frame_count(self._audio_to_feature(mix_clip))
        drum_spec   = self._fix_frame_count(self._audio_to_feature(drum_clip))
        nondrum_spec = self._fix_frame_count(self._audio_to_feature(nondrum_clip)) if nondrum_clip is not None else None

        # Z-score normalise using per-bin stats from the training split
        if self.mix_mean is not None:
            mix_spec = (mix_spec - self.mix_mean) / self.mix_std
        if self.drum_mean is not None:
            drum_spec = (drum_spec - self.drum_mean) / self.drum_std
        if nondrum_spec is not None and self.nondrum_mean is not None:
            nondrum_spec = (nondrum_spec - self.nondrum_mean) / self.nondrum_std
        if nondrum_spec is None:
            return mix_spec.float(), drum_spec.float()
        return mix_spec.float(), drum_spec.float(), nondrum_spec.float()

# Step 2b: Estimate per frequency bin normalisation stats from the training split
# Stats learned from train set only
def estimate_pair_stats(dataset, n_items=128, include_nondrum=None):
    n_items = min(n_items, len(dataset))
    use_nondrum = dataset.include_nondrum_target if include_nondrum is None else include_nondrum

    mix_specs, drum_specs, nd_specs = [], [], []
    for i in range(n_items):
        sample = dataset[i]
        mix_specs.append(sample[0].squeeze(0))  # [freq, time]
        drum_specs.append(sample[1].squeeze(0))
        if use_nondrum:
            nd_specs.append(sample[2].squeeze(0))

    all_mix  = torch.cat(mix_specs, dim=1)  # [freq, total_frames]
    mix_mean = all_mix.mean(dim=1, keepdim=True).unsqueeze(0)
    mix_std  = all_mix.std(dim=1, keepdim=True).unsqueeze(0) + 1e-6

    all_drum  = torch.cat(drum_specs, dim=1)
    drum_mean = all_drum.mean(dim=1, keepdim=True).unsqueeze(0)
    drum_std  = all_drum.std(dim=1, keepdim=True).unsqueeze(0) + 1e-6

    if use_nondrum:
        all_nd  = torch.cat(nd_specs, dim=1)
        nd_mean = all_nd.mean(dim=1, keepdim=True).unsqueeze(0)
        nd_std  = all_nd.std(dim=1, keepdim=True).unsqueeze(0) + 1e-6
        return mix_mean, mix_std, drum_mean, drum_std, nd_mean, nd_std
    return mix_mean, mix_std, drum_mean, drum_std


# Step 3a: Reusable double conv block used in each encoder and decoder level
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.act1  = nn.ReLU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.act2  = nn.ReLU()

    def forward(self, x):
        return self.act2(self.bn2(self.conv2(self.act1(self.bn1(self.conv1(x))))))

# Step 3b: The U Net separator model
class UNetSeparator(nn.Module):
    def __init__(self, base_channels=24, use_two_masks=True):
        super().__init__()
        self.base_channels = int(base_channels)
        self.use_two_masks = bool(use_two_masks)
        c1, c2, c3, c4 = self.base_channels, self.base_channels * 2, self.base_channels * 4, self.base_channels * 8
# Encoder doubles channels at each level, halves spatial resolution
        self.enc1 = ConvBlock(1, c1)
        self.enc2 = ConvBlock(c1, c2)
        self.enc3 = ConvBlock(c2, c3)
        self.enc4 = ConvBlock(c3, c4)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = ConvBlock(c4, c4)

# Decoder upsamples then concatenates encoder skip connection at each level
        self.up4  = nn.ConvTranspose2d(c4, c4, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(c4 + c4, c4)
        self.up3  = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(c3 + c3, c3)
        self.up2  = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(c2 + c2, c2)
        self.up1  = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(c1 + c1, c1)

    # Two logits lets the model choose drums vs non-drums with a softmax competition
        out_channels = 2 if self.use_two_masks else 1
        self.out = nn.Conv2d(c1, out_channels, kernel_size=1)
        self.apply(self._init_weights)

    def _init_weights(self, module):
    # Kaiming uniform init - designed for ReLU, keeps gradient variance stable (He et al. 2015)
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            torch.nn.init.kaiming_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def _match_size(self, x, ref):
        # ConvTranspose2d can be off by 1 pixel on odd input sizes
        if x.shape[-2:] != ref.shape[-2:]:
            x = nn.functional.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)

        s1 = self.enc1(x);  x = self.pool(s1)
        s2 = self.enc2(x);  x = self.pool(s2)
        s3 = self.enc3(x);  x = self.pool(s3)
        s4 = self.enc4(x);  x = self.pool(s4)

        x = self.bottleneck(x)

        x = self.dec4(torch.cat([self._match_size(self.up4(x), s4), s4], dim=1))
        x = self.dec3(torch.cat([self._match_size(self.up3(x), s3), s3], dim=1))
        x = self.dec2(torch.cat([self._match_size(self.up2(x), s2), s2], dim=1))
        x = self.dec1(torch.cat([self._match_size(self.up1(x), s1), s1], dim=1))

        logits = self.out(x)
        if self.use_two_masks:
# Softmax masks sum to 1, so broad drum activation is penalised by the non-drum class
            return torch.softmax(logits, dim=1)[:, :1]

# Sigmoid gives a soft mask in [0, 1], multiplied by mixture to estimate drums similar to Spleeter.
        return torch.sigmoid(logits)

# Step 4: Evaluate the model on one epoch without updating weights
def evaluate_separator_epoch(model, data_loader, device, loss_nondrum_weight=0.0, loss_mse_weight=0.0):
    model.eval()
    epoch_loss = 0.0
    l1_criterion  = nn.L1Loss()
    mse_criterion = nn.MSELoss()
    with torch.no_grad():
        for batch in data_loader:
            mix, drums = batch[0].to(device), batch[1].to(device)
            nondrums = batch[2].to(device) if len(batch) == 3 else None
            mask = model(mix)
            pred_drums = mask * mix
            loss = l1_criterion(pred_drums, drums)
            if loss_mse_weight > 0:
                loss = loss + loss_mse_weight * mse_criterion(pred_drums, drums)
            if nondrums is not None and loss_nondrum_weight > 0:
        # Opposite side of mask should explain the non-drum stems
                loss = loss + loss_nondrum_weight * l1_criterion((1.0 - mask) * mix, nondrums)
            epoch_loss += loss.item()
    return epoch_loss / max(1, len(data_loader))


# Step 5: Full training loop with Adam optimiser and ReduceLROnPlateau scheduler
def train_separator(model, train_loader, valid_loader, device, epochs=4, lr=1e-3, checkpoint_path=None,
                    loss_nondrum_weight=0.0, loss_mse_weight=0.0, weight_decay=0.0, scheduler_patience=3, early_stop_patience=None):
    l1_criterion  = nn.L1Loss()
    mse_criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=scheduler_patience, factor=0.5)
    best_valid = float("inf")
    train_losses, valid_losses = [], []
    early_stop_counter = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            mix, drums = batch[0].to(device), batch[1].to(device)
            nondrums = batch[2].to(device) if len(batch) == 3 else None
            mask = model(mix)
            pred_drums = mask * mix  # Spleeter style: mask × mixture
            loss = l1_criterion(pred_drums, drums)
            if loss_mse_weight > 0:
                loss = loss + loss_mse_weight * mse_criterion(pred_drums, drums)
            if nondrums is not None and loss_nondrum_weight > 0:
# Opposite side of mask should explain the non-drum stems
                loss = loss + loss_nondrum_weight * l1_criterion((1.0 - mask) * mix, nondrums)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / max(1, len(train_loader))
        valid_loss = evaluate_separator_epoch(model, valid_loader, device, loss_nondrum_weight, loss_mse_weight)
        scheduler.step(valid_loss)
        train_losses.append(float(train_loss))
        valid_losses.append(float(valid_loss))

        current_lr = optimizer.param_groups[0]["lr"]
        print(f"[{epoch + 1}] train loss: {train_loss:.6f} | valid loss: {valid_loss:.6f} | lr: {current_lr:.2e}")

    # Save best checkpoint by validation loss
        if checkpoint_path is not None and valid_loss < best_valid:
            best_valid = valid_loss
            early_stop_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saving best model -> {checkpoint_path}")
        else:
            if early_stop_patience is not None:
                early_stop_counter += 1
                if early_stop_counter >= early_stop_patience:
                    print(f"Early stopping at epoch {epoch + 1} (no improvement for {early_stop_patience} epochs)")
                    break

    return train_losses, valid_losses


# Step 6: Load a saved checkpoint into the model
def load_separator_checkpoint(model, checkpoint_path, device):
    if not Path(checkpoint_path).exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return False
    state = torch.load(checkpoint_path, map_location=device)
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        print(f"Checkpoint does not match this separator architecture: {checkpoint_path}")
        print("Retrain the separator notebook so a matching checkpoint is created.")
        return False
    model.to(device)
    model.eval()
    return True
