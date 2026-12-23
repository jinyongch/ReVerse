import argparse
import json
import os
from pathlib import Path

from tqdm import tqdm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Audio")
    parser.add_argument("--json", type=str, required=True)
    parser.add_argument("--cuda_visible_devices", type=str, default=None)
    parser.add_argument("--tts_cfg", type=str, default="checkpoints/config.yaml")
    parser.add_argument("--tts_model_dir", type=str, default="checkpoints")

    args = parser.parse_args()
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    from models.generate_tts import TTSGenerator

    tts_gen = TTSGenerator(cfg_path=args.tts_cfg, model_dir=args.tts_model_dir)

    log_dir = Path(args.json).parent / "log"
    
    with open(args.json, "r") as f:
        video_list = json.load(f)

    for idx, video_path in enumerate(tqdm(video_list, desc="Audio")):
        vdir = Path(video_path).parent
        vid = Path(video_path).stem

        try:
            phrases = tts_gen.load_antonyms_from_json(f"{vdir}/captions/{vid}_antonym.json")     
            tts_gen.generate(f"{vdir}/audios/{vid}.wav", phrases)
            
        except Exception as e:
            with open(f"{log_dir}/audio_error.log", "a") as log_f:
                log_f.write(
                    f"[ERROR] vdir={vdir}, vid={vid}, idx{idx}\n"
                    f"error={str(e)}\n\n"
                )
            continue
