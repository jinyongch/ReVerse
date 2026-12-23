# REVERSE Dataset Construction

The pipeline extracts audio and transcripts from source videos, selects
phrases to replace, synthesizes replacement speech and video segments,
interpolates boundary frames, and writes the composed video with temporal
annotations.

See the [data policy](../DATA_POLICY.md) for source datasets and usage
terms. Run the commands below from the repository root.

## Environment

The generation environment uses `torch`, `torchaudio`, `numpy`, `moviepy`,
`whisperx`, `speechbrain`, `librosa`, `openai`, and `tqdm`. Install the
`ffmpeg`, `ffprobe`, and `rife-ncnn-vulkan` system tools.

Install IndexTTS2 and Sonic with their checkpoints separately. The
IndexTTS2 config and model directory default to `checkpoints/config.yaml`
and `checkpoints`. Use `--tts_cfg` and `--tts_model_dir` to override them.

## Input Videos

Place source MP4s under `data/REVERSE/raw`, or supply another directory with
`--root_dir`. Put each source video in its own directory because the
pipeline writes `output.mp4` and shared intermediate filenames alongside
the input.

Set the key for the phrase replacement step.

```bash
export DEEPSEEK_API_KEY=your_deepseek_api_key
```

Set these optional variables to override the corresponding defaults.

```bash
export DEEPSEEK_BASE_URL=https://api.deepseek.com
export SEPFORMER_MODEL_DIR=pretrained/sepformer-wsj02mix
export RIFE_BIN=rife-ncnn-vulkan
```

## Generate Videos

```bash
bash scripts/reverse.sh
```

To pass options directly, run the Python entry point.

```bash
python reverse/run.py \
  --root_dir data/REVERSE/raw \
  --reptype 1s
```

| `--reptype` | Replacement |
| --- | --- |
| `1s` | One short phrase of 3–6 words |
| `1l` | One long phrase of 9–12 words |
| `2` | Two non-adjacent short phrases |

To run IndexTTS2 and Sonic in separate environments, specify their Python
interpreters. The Sonic environment must be able to import `sonic`.

```bash
python reverse/run.py \
  --root_dir data/REVERSE/raw \
  --reptype 2 \
  --tts_python /path/to/indextts/python \
  --video_python /path/to/sonic/python \
  --rife_bin /path/to/rife-ncnn-vulkan
```

## Generated Outputs

For each source video, the pipeline writes `output.mp4` and an annotation
file named after the source video's stem. The annotation records the
generated video path, the original video path, replacement intervals in
seconds, and video metadata.

To use generated videos for model training or testing, organize the videos
by split and aggregate the per-video annotations into one JSON list per
split. The current loader expects the following annotation files.

```text
data/REVERSE/train_metadata.json
data/REVERSE/test_metadata.json
```

Set `split` to `train` or `test` and make `file` relative to the video
directory for that split. Use an empty `fake_segments` list for authentic
videos.

See the [main README](../README.md) for training and testing commands.
