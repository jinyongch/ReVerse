import argparse
import json
import os
import subprocess
from pathlib import Path

from tqdm import tqdm

pipe = None


def generate_video(vdir, vid, snum):
    for sid in range(1, snum + 1):
        image_path = f"{vdir}/frames/real{sid}.png"
        if os.path.exists(f"{vdir}/audios/{vid}_fg.wav"):
            audio_path = f"{vdir}/audios/{vid}_fake{sid}+bg.wav"
        else:
            audio_path = f"{vdir}/audios/{vid}_fake{sid}.wav"
        output_path = f"{vdir}/{vid}_gen{sid}.mp4"

        pipe.process(
            image_path,
            audio_path,
            output_path,
            min_resolution=224,
            inference_steps=25,
            dynamic_scale=1.0,
        )

        get_resolution = f'''ffprobe -v error -select_streams v:0 -show_entries stream=width,height -of csv=p=0 "{vdir}/{vid}.mp4"'''
        resolution = (
            subprocess.run(get_resolution, shell=True, capture_output=True, text=True, check=True)
            .stdout.strip()
            .replace(",", ":")
        )

        video_resize = f'''ffmpeg -v error -y -i "{vdir}/{vid}_gen{sid}.mp4" -vf "scale={resolution}" -c:a copy "{vdir}/{vid}_fake{sid}.mp4"'''
        subprocess.run(video_resize, shell=True, text=True, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Video")
    parser.add_argument("--json", type=str, required=True)
    parser.add_argument("--cuda_visible_devices", type=str, default=None)
    parser.add_argument("--gpu", type=int, default=0)

    args = parser.parse_args()
    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    from sonic import Sonic

    pipe = Sonic(args.gpu)
    
    log_dir = Path(args.json).parent / "log"
    
    with open(args.json, "r") as f:
        video_list = json.load(f)

    for idx, video_path in enumerate(tqdm(video_list, desc="Video")):
        vdir = Path(video_path).parent
        vid = Path(video_path).stem

        try:
            with open(f"{vdir}/captions/{vid}_antonym.json", "r") as f:
                snum = json.load(f)["snum"]

            generate_video(vdir, vid, snum)
            
        except Exception as e:
            with open(f"{log_dir}/video_error.log", "a") as log_f:
                log_f.write(
                    f"[ERROR] vdir={vdir}, vid={vid}, idx{idx}\n"
                    f"error={str(e)}\n\n"
                )
            continue
