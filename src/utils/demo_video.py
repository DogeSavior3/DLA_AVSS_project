import argparse
import os
import subprocess
import sys
from base64 import b64encode
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

from src.utils.io_utils import ROOT_PATH

DEMO_DIR = ROOT_PATH / "data/demo"
FPS = 25


def _mix_paths(data_dir):
    return sorted(
        path for path in (data_dir / "audio" / "mix").iterdir()
        if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".mp3"}
    )


def _speaker_ids(mix):
    speakers = mix.stem.split("_")
    if len(speakers) != 2 or not all(speakers):
        raise ValueError(f"Expected two speaker IDs in {mix.name}.")
    return speakers


def _select_mix(data_dir, mix_name):
    mixes = [
        path for path in _mix_paths(data_dir)
        if mix_name is None or path.name == mix_name
    ]
    if len(mixes) != 1:
        raise ValueError("Select exactly one mixture by passing mix_name.")
    return mixes[0]


def prepare_demo(data_dir=DEMO_DIR):
    data_dir = Path(data_dir).resolve()
    mouths = data_dir / "mouths"
    speakers = {speaker for mix in _mix_paths(data_dir) for speaker in _speaker_ids(mix)}
    videos = [
        data_dir / "videos" / f"{speaker}.mp4"
        for speaker in sorted(speakers)
        if not (mouths / f"{speaker}.npz").is_file()
    ]
    if videos:
        prepare_mouths(videos, mouths)


def prepare_mouths(video_paths, output_dir):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.utils.demo_video",
            "--output-dir",
            str(Path(output_dir).resolve()),
            *(str(Path(video).resolve()) for video in video_paths),
        ],
        cwd=ROOT_PATH,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode:
        print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()


def show_demo(data_dir=DEMO_DIR, *, processed=False, mix_name=None):
    from IPython.display import Audio, HTML, display

    from src.utils.io_video import load_video

    data_dir = Path(data_dir)
    mix = _select_mix(data_dir, mix_name)
    panels = []
    with TemporaryDirectory() as tmp:
        for number, name in enumerate(_speaker_ids(mix), start=1):
            path = data_dir / "videos" / f"{name}.mp4"
            if processed or not path.is_file():
                frames = load_video(str(data_dir / "mouths" / f"{name}.npz")).numpy()
                path = Path(tmp) / f"{name}.mp4"
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-f",
                        "rawvideo",
                        "-pixel_format",
                        "gray",
                        "-video_size",
                        f"{frames.shape[2]}x{frames.shape[1]}",
                        "-framerate",
                        str(FPS),
                        "-i",
                        "pipe:0",
                        "-vf",
                        "scale=288:288",
                        "-an",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(path),
                    ],
                    input=frames.tobytes(),
                    check=True,
                )
            encoded = b64encode(path.read_bytes()).decode("ascii")
            panels.append(
                f'<div style="flex:1 1 220px;max-width:480px">'
                f"<strong>Clip {number}</strong>"
                '<video controls playsinline style="display:block;width:100%" '
                f'src="data:video/mp4;base64,{encoded}"></video></div>'
            )

    display(
        HTML(
            '<div style="display:flex;flex-wrap:wrap;gap:16px">'
            + "".join(panels)
            + "</div>"
        )
    )
    display(Audio(filename=str(mix), normalize=False))


def show_separated(data_dir=DEMO_DIR, *, output_dir=None, mix_name=None, swap_outputs=False):
    from IPython.display import Markdown, Video, display

    data_dir = Path(data_dir)
    mix = _select_mix(data_dir, mix_name)
    output_dir = data_dir / "separated" if output_dir is None else Path(output_dir)
    sources = (2, 1) if swap_outputs else (1, 2)
    with TemporaryDirectory() as tmp:
        for i, (speaker, source) in enumerate(zip(_speaker_ids(mix), sources), start=1):
            video = data_dir / "videos" / f"{speaker}.mp4"
            audio = output_dir / f"s{source}" / f"{mix.stem}.wav"
            preview = Path(tmp) / f"output{i}.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(video),
                    "-i",
                    str(audio),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(preview),
                ],
                check=True,
            )
            display(
                Markdown(f"**Separated output {i}**"),
                Video(str(preview), embed=True, width=480),
            )


def setup_upstream(auto_avsr):
    lipreading = ROOT_PATH / "third_party/lipreading/preprocessing"
    if not (lipreading / "dataloader.py").is_file():
        subprocess.run(
            ["git", "submodule", "update", "--init", "third_party/lipreading"],
            cwd=ROOT_PATH,
            check=True,
        )

    retinaface = auto_avsr.parent / "face_detection"
    fan = auto_avsr.parent / "face_alignment"
    repositories = {
        auto_avsr: "https://github.com/mpc001/auto_avsr.git",
        retinaface: "https://github.com/hhj1897/face_detection.git",
        fan: "https://github.com/hhj1897/face_alignment.git",
    }
    auto_avsr.parent.mkdir(parents=True, exist_ok=True)
    for checkout, url in repositories.items():
        if not checkout.exists():
            subprocess.run(
                ["git", "clone", "--depth", "1", url, str(checkout)],
                env={**os.environ, "GIT_LFS_SKIP_SMUDGE": "1"},
                check=True,
            )

    weights = retinaface / "ibug/face_detection/retina_face/weights/Resnet50_Final.pth"
    if not weights.is_file() or weights.stat().st_size < 1024:
        subprocess.run(
            ["git", "lfs", "pull", "--include=*Resnet50_Final.pth", "--exclude="],
            cwd=retinaface,
            check=True,
        )

    sys.path[:0] = [str(path) for path in (lipreading, auto_avsr, retinaface, fan)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--auto-avsr-root", type=Path, default=ROOT_PATH / "data/demo_tools/auto_avsr"
    )
    parser.add_argument("--device", help="PyTorch device for landmark detection")
    args = parser.parse_args()

    for video in args.videos:
        if not video.is_file():
            parser.error(f"Video not found: {video}")
    if len({video.stem for video in args.videos}) != len(args.videos):
        parser.error("Input videos must have distinct names for the output NPZ files.")

    import cv2
    import numpy as np
    import torch

    setup_upstream(args.auto_avsr_root.resolve())
    from dataloader import AVSRDataLoader
    from preparation.detectors.retinaface.detector import LandmarksDetector
    from utils import load_video as iter_video_frames

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    detect_landmarks = LandmarksDetector(device=device)
    crop_mouth = AVSRDataLoader(convert_gray=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for video in args.videos:
        with TemporaryDirectory() as tmp:
            normalized = Path(tmp) / "video_25fps.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-i",
                    str(video.resolve()),
                    "-map",
                    "0:v:0",
                    "-vf",
                    f"fps={FPS}",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(normalized),
                ],
                check=True,
            )
            rgb_frames = (
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                for frame in iter_video_frames(str(normalized))
            )
            landmarks = detect_landmarks(rgb_frames)
            if not any(points is not None for points in landmarks):
                raise ValueError(f"{video.name}: no face detected in any frame.")

            frames = crop_mouth.load_video(str(normalized), landmarks)
            if frames is None:
                raise ValueError(
                    f"{video.name}: the clip is too short for lipreading preprocessing."
                )

        target = args.output_dir / f"{video.stem}.npz"
        with NamedTemporaryFile(
            dir=args.output_dir, suffix=".npz", delete=False
        ) as tmp:
            temp_output = Path(tmp.name)
        try:
            np.savez_compressed(temp_output, data=frames)
            temp_output.replace(target)
        finally:
            temp_output.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
