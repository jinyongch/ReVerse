import warnings
warnings.filterwarnings("ignore")

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import gc
import time


####################################################################################################

parser = argparse.ArgumentParser(description="Auto Generate Dataset")
parser.add_argument("--root_dir", default="data/REVERSE/raw", type=str, required=True)
parser.add_argument("--reptype", default="1s", choices=["1s", "1l", "2"], type=str, required=False)
parser.add_argument("--cuda_visible_devices", default=None, type=str)
parser.add_argument("--whisper_device", default="cuda", choices=["cuda", "cpu"], type=str)
parser.add_argument("--whisper_compute_type", default="float16", type=str)
parser.add_argument("--sep_model_path", default=None, type=str)
parser.add_argument("--tts_python", default=sys.executable, type=str)
parser.add_argument("--tts_cuda_visible_devices", default=None, type=str)
parser.add_argument("--tts_cfg", default="checkpoints/config.yaml", type=str)
parser.add_argument("--tts_model_dir", default="checkpoints", type=str)
parser.add_argument("--video_python", default=sys.executable, type=str)
parser.add_argument("--video_cuda_visible_devices", default=None, type=str)
parser.add_argument("--video_gpu", default=0, type=int)
parser.add_argument("--rife_bin", default=os.getenv("RIFE_BIN", "rife-ncnn-vulkan"), type=str)
parser.add_argument("--rife_model", default="rife-v4.6", type=str)
parser.add_argument("--enable_clearml", action="store_true")

args = parser.parse_args()
if args.cuda_visible_devices is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

import numpy as np
import torchaudio
import whisperx
from moviepy import ImageClip, VideoFileClip, concatenate_videoclips
from tqdm import tqdm

from models.antonym_replacer import AntonymReplacer
from models.audio_processor import AudioProcessor
from models.cal_vps import find_phrase_time_range, load_phrase_from_json

####################################################################################################

root_dir = Path(args.root_dir)

task_name = str(root_dir).split("/")[-1]
if args.enable_clearml:
    from clearml import Task

    Task.init(project_name="DDL", task_name=task_name, auto_connect_frameworks=False)

log_dir = root_dir / "log"
log_dir.mkdir(parents=True, exist_ok=True)

video_list_file = root_dir / "video_list.json"

if video_list_file.exists():
    with open(str(video_list_file), "r") as f:
        video_list = json.load(f)
    print(f"[INFO] Load video list from {video_list_file}, len={len(video_list)}")
else:
    print(f"[INFO] Generate video list from {root_dir}")
    video_list = [str(video_file) for video_file in root_dir.rglob("*.mp4")]

    video_list = sorted(video_list)

    with open(str(video_list_file), "w") as f:
        json.dump(video_list, f, indent=4)
    print(f"[INFO] Save video list to {video_list_file}, len={len(video_list)}")

####################################################################################################


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        return super().default(obj)


audio_processor = AudioProcessor(sep_model_path=args.sep_model_path)

model_a = whisperx.load_model(
    "large-v2",
    args.whisper_device,
    compute_type=args.whisper_compute_type,
)
model_b, metadata = whisperx.load_align_model(language_code="en", device=args.whisper_device)


def extract_txt(audio_path, save_path):
    audio = whisperx.load_audio(audio_path)
    result = model_a.transcribe(audio, batch_size=16, language="en")
    result = whisperx.align(
        result["segments"],
        model_b,
        metadata,
        audio,
        args.whisper_device,
        return_char_alignments=False,
    )

    print(save_path)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, "w") as f:
        json.dump(result, f, cls=NumpyEncoder, indent=4)


####################################################################################################


def get_ref(video_path):
    vdir = Path(video_path).parent
    vid = Path(video_path).stem
    return vdir, vid


for idx, video_path in enumerate(tqdm(video_list, desc="Extracting")):
    vdir, vid = get_ref(video_path)

    try:
        audio_processor.process_video(f"{vdir}/{vid}.mp4", f"{vdir}/audios")
        extract_txt(f"{vdir}/audios/{vid}.wav", f"{vdir}/captions/{vid}.json")
    except Exception as e:
        with open(f"{log_dir}/extract_error.log", "a") as log_f:
            log_f.write(
                f"[ERROR] vdir={vdir}, vid={vid}, idx={idx}\n"
                f"error={str(e)}\n\n"
            )
        continue

####################################################################################################

replacer = AntonymReplacer()

for idx, video_path in enumerate(tqdm(video_list, desc="Replacing")):
    vdir, vid = get_ref(video_path)

    try:
        results = replacer.process(f"{vdir}/captions/{vid}.json", reptype=args.reptype)
    except Exception as e:
        with open(f"{log_dir}/replacer_error.log", "a") as log_f:
            log_f.write(
                f"[ERROR] vdir={vdir}, vid={vid}, idx={idx}\n"
                f"error={str(e)}\n\n"
            )
        continue

####################################################################################################

audio_env = os.environ.copy()
if args.tts_cuda_visible_devices is not None:
    audio_env["CUDA_VISIBLE_DEVICES"] = args.tts_cuda_visible_devices
generate_audio = [
    args.tts_python,
    "reverse/generate_audio.py",
    "--json",
    str(root_dir / "video_list.json"),
    "--tts_cfg",
    args.tts_cfg,
    "--tts_model_dir",
    args.tts_model_dir,
]
if args.tts_cuda_visible_devices is not None:
    generate_audio.extend(["--cuda_visible_devices", args.tts_cuda_visible_devices])
subprocess.run(generate_audio, text=True, check=True, env=audio_env)

####################################################################################################


def split_atempo(speed, max_times=2):  # 0.5 - 2.0
    filters = []
    times = 0
    while speed > 2.0 and times < max_times:
        filters.append("atempo=2.0")
        speed /= 2.0
        times += 1
    while speed < 0.5 and times < max_times:
        filters.append("atempo=0.5")
        speed *= 2.0
        times += 1
    speed = max(0.5, min(1.0, speed))
    filters.append(f"atempo={speed:.1f}")
    return ",".join(filters)


def get_snum(vdir, vid):
    with open(f"{vdir}/captions/{vid}_antonym.json", "r") as f:
        snum = json.load(f)["snum"]
    return snum


def get_antonym_meta(vdir, vid):
    antonym_file = f"{vdir}/captions/{vid}_antonym.json"

    original1 = load_phrase_from_json(antonym_file, "original1")
    original2 = load_phrase_from_json(antonym_file, "original2")

    antonym1 = load_phrase_from_json(antonym_file, "antonym1")
    antonym2 = load_phrase_from_json(antonym_file, "antonym2")

    return original1, original2, antonym1, antonym2


def get_caption_meta(vdir, vid):
    snum = get_snum(vdir, vid)
    original1, original2, antonym1, antonym2 = get_antonym_meta(vdir, vid)

    with open(f"{vdir}/captions/{vid}.json", "r") as f:
        real_caption = json.load(f)
    real1_info = find_phrase_time_range(real_caption, original1)
    print(f"real1_info: {real1_info}")

    with open(f"{vdir}/captions/{vid}_gen1.json", "r") as f:
        gen_1_caption = json.load(f)
    antonym1 = " ".join(seg["text"].strip() for seg in gen_1_caption.get("segments", []))
    gen1_info = find_phrase_time_range(gen_1_caption, antonym1)
    print(f"gen1_info: {gen1_info}")

    if snum == 2:
        real2_info = find_phrase_time_range(real_caption, original2)
        print(f"real2_info: {real2_info}")

        with open(f"{vdir}/captions/{vid}_gen2.json", "r") as f:
            gen_2_caption = json.load(f)
        antonym2 = " ".join(seg["text"].strip() for seg in gen_2_caption.get("segments", []))
        gen2_info = find_phrase_time_range(gen_2_caption, antonym2)
        print(f"gen2_info: {gen2_info}")
    else:
        real2_info = None
        gen2_info = None

    return real1_info, gen1_info, real2_info, gen2_info


for idx, video_path in enumerate(tqdm(video_list, desc="Revising")):
    vdir, vid = get_ref(video_path)

    try:
        snum = get_snum(vdir, vid)
        extract_txt(f"{vdir}/audios/{vid}_gen1.wav", f"{vdir}/captions/{vid}_gen1.json")
        if snum == 2:
            extract_txt(f"{vdir}/audios/{vid}_gen2.wav", f"{vdir}/captions/{vid}_gen2.json")

        real1_info, gen1_info, real2_info, gen2_info = get_caption_meta(vdir, vid)

        command1 = f"""ffmpeg -i "{vdir}/audios/{vid}.wav" -af volumedetect -f null /dev/null 2>&1 | grep 'mean_volume' | awk '{{print $5}}'"""
        command2 = f"""ffmpeg -i "{vdir}/audios/{vid}_gen1.wav" -af volumedetect -f null /dev/null 2>&1 | grep 'mean_volume' | awk '{{print $5}}'"""
        command3 = f"""ffmpeg -i "{vdir}/audios/{vid}_gen2.wav" -af volumedetect -f null /dev/null 2>&1 | grep 'mean_volume' | awk '{{print $5}}'"""
        volume_diff1 = float(
            subprocess.run(command1, shell=True, capture_output=True, text=True, check=True).stdout
        ) - float(
            subprocess.run(command2, shell=True, capture_output=True, text=True, check=True).stdout
        )
        volume_diff1 = round(volume_diff1, 2)
        print(f"volume_diff1: {volume_diff1}")

        if snum == 2:
            volume_diff2 = float(
                subprocess.run(command1, shell=True, capture_output=True, text=True, check=True).stdout
            ) - float(
                subprocess.run(command3, shell=True, capture_output=True, text=True, check=True).stdout
            )
            print(f"volume_diff2: {volume_diff2}")

        atempo_diff1 = split_atempo(real1_info[-1] / gen1_info[-1])
        print(f"atempo_diff1: {atempo_diff1}")

        if snum == 2:
            atempo_diff2 = split_atempo(real2_info[-1] / gen2_info[-1])
            print(f"atempo_diff2: {atempo_diff2}")

        command4 = f'''ffmpeg -v error -y -i "{vdir}/audios/{vid}_gen1.wav" -af "{atempo_diff1},volume={volume_diff1}dB,aresample=16000" -ac 1 -c:a pcm_s16le "{vdir}/audios/{vid}_fake1.wav"'''
        subprocess.run(command4, shell=True, text=True, check=True)

        if snum == 2:
            command5 = f'''ffmpeg -v error -y -i "{vdir}/audios/{vid}_gen2.wav" -af "{atempo_diff2},volume={volume_diff2}dB,aresample=16000" -ac 1 -c:a pcm_s16le "{vdir}/audios/{vid}_fake2.wav"'''
            subprocess.run(command5, shell=True, text=True, check=True)

        os.makedirs(f"{vdir}/frames", exist_ok=True)

        command6 = f'''ffmpeg -v error -y -ss {real1_info[0]} -i "{vdir}/{vid}.mp4" -frames:v 1 -update 1 "{vdir}/frames/real1.png"'''
        command7 = f'''ffmpeg -v error -y -ss {real1_info[1]} -i "{vdir}/{vid}.mp4" -frames:v 1 -update 1 "{vdir}/frames/real2.png"'''
        subprocess.run(command6, shell=True, text=True, check=True)
        subprocess.run(command7, shell=True, text=True, check=True)

        if snum == 2:
            command6 = f'''ffmpeg -v error -y -ss {real2_info[0]} -i "{vdir}/{vid}.mp4" -frames:v 1 -update 1 "{vdir}/frames/real3.png"'''
            command7 = f'''ffmpeg -v error -y -ss {real2_info[1]} -i "{vdir}/{vid}.mp4" -frames:v 1 -update 1 "{vdir}/frames/real4.png"'''
            subprocess.run(command6, shell=True, text=True, check=True)
            subprocess.run(command7, shell=True, text=True, check=True)

        if os.path.exists(f"{vdir}/audios/{vid}_fg.wav"):
            for sid in range(1, snum + 1):
                fg, sr = torchaudio.load(f"{vdir}/audios/{vid}_fake{sid}.wav")
                bg, _ = torchaudio.load(f"{vdir}/audios/{vid}_bg.wav")
                print(snum, fg.shape[1], bg.shape[1], sr)

                mix = fg + bg[:, : fg.shape[1]]

                torchaudio.save(f"{vdir}/audios/{vid}_fake{sid}+bg.wav", mix, sr)

    except Exception as e:
        with open(f"{log_dir}/revise_error.log", "a") as log_f:
            log_f.write(
                f"[ERROR] vdir={vdir}, vid={vid}, idx={idx}\n"
                f"error={str(e)}\n\n"
            )
        continue

####################################################################################################

video_env = os.environ.copy()
if args.video_cuda_visible_devices is not None:
    video_env["CUDA_VISIBLE_DEVICES"] = args.video_cuda_visible_devices
generate_video = [
    args.video_python,
    "reverse/generate_video.py",
    "--json",
    str(root_dir / "video_list.json"),
    "--gpu",
    str(args.video_gpu),
]
if args.video_cuda_visible_devices is not None:
    generate_video.extend(["--cuda_visible_devices", args.video_cuda_visible_devices])
subprocess.run(generate_video, text=True, check=True, env=video_env)

for idx, video_path in enumerate(tqdm(video_list, desc="Rife")):
    vdir, vid = get_ref(video_path)

    try:
        snum = get_snum(vdir, vid)
        for sid in range(1, snum + 1):
            command8 = f'''ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "{vdir}/{vid}_fake{sid}.mp4"'''

            total_frames = int(subprocess.run(command8, shell=True, capture_output=True, text=True, check=True).stdout)

            command9 = f'''ffmpeg -v error -y -i "{vdir}/{vid}_fake{sid}.mp4" -vf "select='eq(n,0)'" -frames:v 1 -update 1 "{vdir}/frames/fake{2 * sid -1}.png"'''
            command10 = f'''ffmpeg -v error -y -i "{vdir}/{vid}_fake{sid}.mp4" -vf "select='eq(n,{total_frames}-1)'" -frames:v 1 -update 1 "{vdir}/frames/fake{2 * sid}.png"'''

            subprocess.run(command9, shell=True, text=True, check=True)
            subprocess.run(command10, shell=True, text=True, check=True)

        for sid in range(1, snum + 1):
            command11 = f'''{args.rife_bin} -m {args.rife_model} -0 "{vdir}/frames/real{2 * sid -1}.png" -1 "{vdir}/frames/fake{2 * sid -1}.png" -o "{vdir}/frames/mid{2 * sid -1}1.png"'''
            command12 = f'''{args.rife_bin} -m {args.rife_model} -0 "{vdir}/frames/fake{2 * sid}.png" -1 "{vdir}/frames/real{2 * sid}.png" -o "{vdir}/frames/mid{2 * sid}1.png"'''
            command13 = f'''{args.rife_bin} -m {args.rife_model} -0 "{vdir}/frames/mid{2 * sid}1.png" -1 "{vdir}/frames/real{2 * sid}.png" -o "{vdir}/frames/mid{2 * sid}2.png"'''
            command14 = f'''{args.rife_bin} -m {args.rife_model} -0 "{vdir}/frames/mid{2 * sid}2.png" -1 "{vdir}/frames/real{2 * sid}.png" -o "{vdir}/frames/mid{2 * sid}3.png"'''

            subprocess.run(command11, shell=True, text=True, check=True)
            subprocess.run(command12, shell=True, text=True, check=True)
            subprocess.run(command13, shell=True, text=True, check=True)
            subprocess.run(command14, shell=True, text=True, check=True)

    except Exception as e:
        with open(f"{log_dir}/rife_error.log", "a") as log_f:
            log_f.write(
                f"[ERROR] vdir={vdir}, vid={vid}, idx={idx}\n"
                f"error={str(e)}\n\n"
            )
        continue

####################################################################################################

for idx, video_path in enumerate(tqdm(video_list, desc="Concat")):
    vdir, vid = get_ref(video_path)
    clips_to_close = []

    try:
        snum = get_snum(vdir, vid)
        real1_info, gen1_info, real2_info, gen2_info = get_caption_meta(vdir, vid)

        real_path = f"{vdir}/{vid}.mp4"
        fake1_path = f"{vdir}/{vid}_fake1.mp4"
        if snum == 2:
            fake2_path = f"{vdir}/{vid}_fake2.mp4"
        save_path = f"{vdir}/output.mp4"

        # ---------------- Video clips ----------------
        real = VideoFileClip(real_path)
        fake1 = VideoFileClip(fake1_path)
        clips_to_close += [real, fake1]

        if snum == 2:
            fake2 = VideoFileClip(fake2_path)
            clips_to_close.append(fake2)

        # ---------------- Main clips ----------------
        clip1 = real[: real1_info[0]]
        clip2 = fake1
        clips_to_close += [clip1, clip2]

        fake1_start = round(clip1.duration + 1 / 25, 3)
        fake1_end = round(fake1_start + clip2.duration + 3 / 25, 3)

        if snum == 1:
            clip3 = real[real1_info[1] :]
            clips_to_close.append(clip3)
            fake2_start = None
            fake2_end = None
        else:
            clip3 = real[real1_info[1] : real2_info[0]]
            clip4 = fake2
            clip5 = real[real2_info[1] :]
            clips_to_close += [clip3, clip4, clip5]

            fake2_start = round(fake1_end + clip3.duration + 1 / 25, 3)
            fake2_end = round(fake2_start + clip4.duration + 3 / 25, 3)

        # ---------------- Image clips ----------------
        mid11 = ImageClip(f"{vdir}/frames/mid11.png", duration=1 / 25)
        mid21 = ImageClip(f"{vdir}/frames/mid21.png", duration=1 / 25)
        mid22 = ImageClip(f"{vdir}/frames/mid22.png", duration=1 / 25)
        mid23 = ImageClip(f"{vdir}/frames/mid23.png", duration=1 / 25)
        clips_to_close += [mid11, mid21, mid22, mid23]

        if snum == 2:
            mid31 = ImageClip(f"{vdir}/frames/mid31.png", duration=1 / 25)
            mid41 = ImageClip(f"{vdir}/frames/mid41.png", duration=1 / 25)
            mid42 = ImageClip(f"{vdir}/frames/mid42.png", duration=1 / 25)
            mid43 = ImageClip(f"{vdir}/frames/mid43.png", duration=1 / 25)
            clips_to_close += [mid31, mid41, mid42, mid43]

        # ---------------- Concat ----------------
        if snum == 1:
            clips = [clip1, mid11, clip2, mid21, mid22, mid23, clip3]
        else:
            clips = [
                clip1,
                mid11,
                clip2,
                mid21,
                mid22,
                mid23,
                clip3,
                mid31,
                clip4,
                mid41,
                mid42,
                mid43,
                clip5,
            ]

        final = concatenate_videoclips(clips, method="compose")
        clips_to_close.append(final)

        final.write_videofile(
            save_path,
            codec="libx264",
            audio_codec="aac",
            fps=real.fps,
            logger=None,
        )

        # ---------------- Label json ----------------
        split = "train"
        modify_type = "replace"  # replace or real

        with open(f"{vdir}/captions/{vid}_antonym.json", "r") as f:
            audio_text = json.load(f)

        label_info = {
            "file": save_path,
            "original": real_path,
            "split": split,
            "modify_type": modify_type,
            "snum": snum,
            "fake_segments": [[]],
            "fps": final.fps,
            "video_frames": int(final.fps * final.duration),
            "duration": round(final.duration, 3),
            "transcripts": audio_text["modified_text"],
            "fake_info": [],
        }

        if modify_type == "replace":
            if snum == 1:
                label_info["fake_segments"] = [[fake1_start, fake1_end]]
                label_info["fake_info"] = [
                    audio_text["replacement_details"]["antonym_phrase_1"]
                ]
            else:
                label_info["fake_segments"] = [
                    [fake1_start, fake1_end],
                    [fake2_start, fake2_end],
                ]
                label_info["fake_info"] = [
                    audio_text["replacement_details"]["antonym_phrase_1"],
                    audio_text["replacement_details"]["antonym_phrase_2"],
                ]

        with open(f"{vdir}/{vid}.json", "w") as f:
            json.dump(label_info, f, indent=4)

    except Exception as e:
        with open(f"{log_dir}/concat_error.log", "a") as log_f:
            log_f.write(
                f"[ERROR] vdir={vdir}, vid={vid}, idx={idx}\n"
                f"error={str(e)}\n\n"
            )

    finally:
        for c in clips_to_close:
            try:
                c.close()
            except Exception:
                pass

        gc.collect()

        if idx > 0 and idx % 50 == 0:
            time.sleep(0.5)
