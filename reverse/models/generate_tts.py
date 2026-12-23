import os
import json
from indextts.infer_v2 import IndexTTS2

class TTSGenerator:
    """A wrapper for IndexTTS2 to generate speech from text using a reference audio."""

    def __init__(self, cfg_path="checkpoints/config.yaml", model_dir="checkpoints",
                 use_fp16=False, use_cuda_kernel=False, use_deepspeed=False):
        """
        Initialize TTS model once.
        """
        self.tts = IndexTTS2(cfg_path=cfg_path, model_dir=model_dir,
                             use_fp16=use_fp16, use_cuda_kernel=use_cuda_kernel,
                             use_deepspeed=use_deepspeed)

    def load_antonyms_from_json(self, json_path):
        """
        Load antonym phrases from a JSON file (pos1_antonym and pos2_antonym if exists).
        """
        with open(json_path, "r") as f:
            data = json.load(f)

        replacements = []
        pos1 = data.get("replacement_details", {}).get("antonym_phrase_1")
        pos2 = data.get("replacement_details", {}).get("antonym_phrase_2")

        if pos1:
            replacements.append(pos1)
        if pos2:
            replacements.append(pos2)

        return replacements

    def get_reference_audio(self, base_audio_path):
        """
        Check if fg audio exists. If yes, use fg audio, otherwise use original.
        """
        fg_audio_path = base_audio_path.replace(".wav", "_fg.wav")
        if os.path.exists(fg_audio_path):
            return fg_audio_path
        return base_audio_path

    def generate(self, base_audio_path, antonym_phrases):
        """
        Generate TTS for each phrase in antonym_phrases.
        Save generated files in the same directory as base audio.
        Naming:
          - 1 phrase → <basename>_gen.wav
          - 2 phrases → <basename>_gen1.wav, <basename>_gen2.wav
        """
        ref_audio = self.get_reference_audio(base_audio_path)
        print(f"Using reference audio: {ref_audio}")
        output_dir = os.path.dirname(ref_audio)
        base_name = os.path.splitext(os.path.basename(base_audio_path))[0]

        output_paths = []

        for i, phrase in enumerate(antonym_phrases, start=1):
            suffix = f"_gen{i}.wav"
            output_path = os.path.join(output_dir, base_name + suffix)

            print(f"Generating TTS for phrase {i}: {phrase}")
            self.tts.infer(
                ref_audio,
                phrase,
                output_path,
                emo_vector=[0, 0, 0, 0, 0, 0, 0.45, 0],
                use_random=False,
                verbose=True
            )
            output_paths.append(output_path)

        return ref_audio, output_paths


# ============================================================
#                       MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate TTS for antonym phrases from JSON")
    parser.add_argument("--json", type=str, required=True, help="Path to generated antonym JSON file")
    parser.add_argument("--audio", type=str, required=True, help="Path to original audio (wav)")
    args = parser.parse_args()

    # Initialize TTS generator
    tts_gen = TTSGenerator()

    # Load antonym phrases
    phrases = tts_gen.load_antonyms_from_json(args.json)
    if not phrases:
        print("No antonym phrases found in JSON.")
        exit(0)

    # Generate audio
    output_paths = tts_gen.generate(args.audio, phrases)[1]
    print("Generated files:", output_paths)
