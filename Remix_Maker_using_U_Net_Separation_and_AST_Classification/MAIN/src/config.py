from pathlib import Path

# Project root 
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

SAMPLE_RATE = 44100
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
CLIP_FRAMES = 216  

MUSDB_ROOT      = PROJECT_ROOT / "Data" / "MUSDB18" / "musdb18"
MUSDB_7S_ROOT   = PROJECT_ROOT / "Data" / "MUSDB18_7s_sample"
DRUM_LOOP_ROOT = PROJECT_ROOT / "Data" / "DrumLoops"

CHECKPOINT_DIR = PROJECT_ROOT / "MAIN" / "checkpoints"
