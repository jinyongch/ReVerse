import os
import json
import math
import subprocess
import numpy as np
import librosa
import torchaudio
import torch
from speechbrain.inference.separation import SepformerSeparation


class AudioProcessor:
    """Pipeline for audio extraction, noise estimation, and optional speech separation."""

    def __init__(self, sep_model_path=None, snr_threshold=10, gpu=0):
        """
        Initialize processor and load separation model once.
        :param sep_model_path: Directory to download SpeechBrain SepFormer
        :param snr_threshold: If SNR < threshold => apply separation
        :param gpu: GPU index (default: 0)
        """
        self.snr_threshold = snr_threshold
        if sep_model_path is None:
            sep_model_path = os.getenv(
                "SEPFORMER_MODEL_DIR",
                "pretrained/sepformer-wsj02mix",
            )

        # Select device
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{gpu}")
        else:
            self.device = torch.device("cpu")
        print(f"Using device: {self.device}")

        # Load SepFormer model on the selected device
        print("Loading speech separation model...")
        self.sep_model = SepformerSeparation.from_hparams(
            source="speechbrain/sepformer-wsj02mix",
            savedir=sep_model_path,
            run_opts={"device": str(self.device)}
        )

    def extract_audio(self, video_path: str, wav_path: str):
        """
        Extract audio from video using ffmpeg.
        """
        os.makedirs(os.path.dirname(wav_path), exist_ok=True)

        command = (
            f"ffmpeg -v error -y -i \"{video_path}\" "
            f"-vn -acodec pcm_s16le -ar 16000 -ac 1 \"{wav_path}\""
        )

        result = subprocess.run(
            command, shell=True, capture_output=True, text=True
        )

        if result.stderr:
            print("FFmpeg Warning/Error:", result.stderr)

        return wav_path

    def compute_snr_no_reference(self, wav_path: str, noise_percent=0.1):
        """
        Estimate SNR without reference using low-energy frames as noise.
        """
        audio, sr = librosa.load(wav_path, sr=None)
        audio = audio.astype(np.float64)

        frame_len = int(0.02 * sr)  # 20ms
        hop_len = frame_len // 2

        frames = librosa.util.frame(audio, frame_length=frame_len, hop_length=hop_len)
        energies = np.sum(frames ** 2, axis=0)

        num_noise_frames = int(len(energies) * noise_percent)
        noise_indices = np.argsort(energies)[:num_noise_frames]

        noise_power = np.mean(energies[noise_indices])
        signal_power = np.mean(energies)

        snr = 10 * math.log10(signal_power / noise_power)
        return snr

    def separate_audio(self, wav_path: str, save_prefix: str):
        """
        Separate foreground and background using SepFormer.
        """
        # Load original audio to get sampling rate
        original_audio, original_sr = torchaudio.load(wav_path)
        print(f"Original audio sampling rate: {original_sr} Hz")

        # Perform separation (model outputs 8kHz audio)
        est_sources = self.sep_model.separate_file(wav_path)

        # Resample back to original sr
        resampler = torchaudio.transforms.Resample(8000, original_sr).to(self.device)

        fg = resampler(est_sources[:, :, 1])
        bg = resampler(est_sources[:, :, 0])

        fg_path = f"{save_prefix}_fg.wav"
        bg_path = f"{save_prefix}_bg.wav"

        torchaudio.save(fg_path, fg.detach().cpu(), original_sr)
        torchaudio.save(bg_path, bg.detach().cpu(), original_sr)

        return fg_path, bg_path

    def process_video(self, video_path: str, output_dir: str):
        """
        Full pipeline:
        1. Extract audio
        2. Compute SNR
        3. If noisy, separate into fg/bg
        4. Return output file paths
        """
        os.makedirs(output_dir, exist_ok=True)

        base = os.path.splitext(os.path.basename(video_path))[0]
        wav_path = os.path.join(output_dir, f"{base}.wav")

        print("\n[1] Extracting audio...")
        self.extract_audio(video_path, wav_path)

        print("[2] Computing SNR...")
        snr = self.compute_snr_no_reference(wav_path)
        print(f"SNR = {snr:.2f} dB")

        if snr < self.snr_threshold:
            print("[3] Low SNR detected → applying speech separation...")
            fg_path, bg_path = self.separate_audio(wav_path, os.path.join(output_dir, base))
            return {
                "snr": snr,
                "is_noisy": True,
                "foreground": fg_path,
                "background": bg_path,
                "original": wav_path
            }
        else:
            print("[3] Audio is clean → no separation needed.")
            return {
                "snr": snr,
                "is_noisy": False,
                "original": wav_path
            }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Video Audio Processor")
    parser.add_argument("--video_path", type=str, required=True, help="Path to input video")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save audio outputs")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index (default: 0)")

    args = parser.parse_args()

    processor = AudioProcessor(gpu=args.gpu)
    result = processor.process_video(args.video_path, args.output_dir)

    print("\nFinal result:")
    print(json.dumps(result, indent=2))
