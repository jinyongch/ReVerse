# ReVerse

Official implementation for **Beyond Video-Level Deepfake Detection: Benchmarking Temporal Localization of Video Segment Replacements**.

ReVerse provides **TraceLoc** for temporal localization on the **REVERSE**
video segment replacement benchmark.

![ReVerse overview comparing video-level detection, LAV-DF, and ReVerse temporal localization](assets/reverse.png)

The [dataset construction guide](reverse/README.md) documents the generation
pipeline separately.

## Benchmark Examples

Each synthetic example contains one replaced segment. Times are measured from
the start of the video.

| Sample 1 | Sample 2 | Sample 3 | Sample 4 |
| --- | --- | --- | --- |
| ![Animated preview of ReVerse sample 1](assets/sample-01.gif) | ![Animated preview of ReVerse sample 2](assets/sample-02.gif) | ![Animated preview of ReVerse sample 3](assets/sample-03.gif) | ![Animated preview of ReVerse sample 4](assets/sample-04.gif) |
| Replaced segment 0.656–3.136 s | Replaced segment 0.558–2.398 s | Replaced segment 0.533–2.693 s | Replaced segment 0.735–1.855 s |

## Dataset Statistics

![Distributions of replaced segment duration, replacement ratio, and segment position in ReVerse](assets/dataset.png)

## Dataset Access

Access requests must be submitted by a **PI or faculty member** using an
official institutional email address. Student requests will not be considered
unless the supervising faculty submits the signed DUA from their university
email. Submissions from Gmail, Yahoo, or other consumer email services are
rejected automatically.

Complete and sign the [ReVerse Data Use Agreement (DUA)](assets/ReVerse_Dataset_DUA.pdf).
Submit your request by [email](mailto:25151111357@stu.xidian.edu.cn?subject=ReVerse%20Dataset%20Access%20Request)
with the subject `ReVerse Dataset Access Request`. The signed DUA should be
attached to the email. Approved applicants will receive a download link by email.

## Environment

ReVerse uses Python 3.11 and PyTorch 2.7.

```bash
conda create -n t27 python=3.11 pip
conda activate t27
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

## Training

TraceLoc always uses the Dual-Relation Temporal module (DRT) and the Boundary
Proposal Head (BPH). Select a backbone with `--backbone`: `ViViT`, `CLIP`,
`C3D`, `TimeSformer`, `VJEPA2`, `VideoMAE`, `VideoLLaMA3`, or `QwenVL`.
`QwenVL` uses Qwen3-VL-2B by default. Select a specific Qwen variant with
`Qwen3-VL-2B`, `Qwen2.5-VL-3B`, `Qwen2.5-VL-7B`, or `Qwen2-VL-2B`.
The default backbone is `ViViT`.

```bash
bash scripts/train.sh
```

## Testing

| Checkpoint | `--backbone` | Download |
| --- | --- | --- |
| TraceLoc (ViViT) | `ViViT` | [traceloc_vivit.pth](https://drive.google.com/file/d/1RZFh6R1OSx4oCUBUpcbPhpP5STdhliEG/view?usp=drive_link) |
| TraceLoc (CLIP) | `CLIP` | [traceloc_clip.pth](https://drive.google.com/file/d/1UhtPpwj4OrlIgoDHBuxAEOALx1Qfc2JP/view?usp=drive_link) |
| TraceLoc (C3D) | `C3D` | [traceloc_c3d.pth](https://drive.google.com/file/d/1tVsizzCMgk7eI5q49VEwTi-mYnnzCHbR/view?usp=drive_link) |

Select the matching backbone and pass the downloaded checkpoint to `--resume`.

```bash
bash scripts/test.sh --backbone ViViT --resume /path/to/traceloc_vivit.pth
```

Training and testing use [`utils/metrics.py`](utils/metrics.py) for temporal
localization. The NumPy implementation follows the AV-Deepfake1M 0.0.4
evaluation protocol. Both AP and AR require temporal IoU to be strictly
greater than the threshold.

## License and Data Policy

The original ReVerse code is released under [CC BY-NC 4.0](LICENSE).
Third-party code and dependencies follow their respective licenses.
See the [Data Policy](DATA_POLICY.md) for benchmark availability, source
datasets, and usage terms.

## Acknowledgement

We thank the authors and maintainers of [FakeAVCeleb](https://github.com/DASH-Lab/FakeAVCeleb),
[VoxCeleb2](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/),
[VALOR](https://github.com/CASIA-IVA-Lab/VALOR), and
[LAV-DF](https://github.com/ControlNet/LAV-DF) for making the source data and
research resources available. We also acknowledge
[Sonic](https://github.com/jixiaozhong/Sonic),
[IndexTTS](https://github.com/index-tts/index-tts),
[WhisperX](https://github.com/m-bain/whisperX),
[SpeechBrain](https://github.com/speechbrain/speechbrain),
[RIFE](https://github.com/hzwer/ECCV2022-RIFE), and DeepSeek for the tools and
models used in dataset construction.
