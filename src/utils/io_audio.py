import subprocess
import tempfile

import soundfile as sf
import torch


def load_audio(path: str):
    try:
        info = sf.info(path)
    except sf.LibsndfileError:
        info = None

    if info is not None and info.samplerate == 16000 and info.channels == 1:
        audio, sr = sf.read(path, dtype="float32")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = f"{tmp}/audio.wav"

            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    path,
                    "-ar",
                    "16000",
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    wav_path,
                ],
                check=True,
            )

            audio, sr = sf.read(wav_path, dtype="float32")

    waveform = torch.from_numpy(audio.T.copy())
    return waveform, sr
