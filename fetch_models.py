"""Download every model once into ./models. After this the app runs offline."""
import shutil, tarfile, urllib.request
from pathlib import Path

M = Path(__file__).parent / "models"
SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
HF = "https://huggingface.co/"
HIMA = "7f7fd3034a7fed7fdd1c752e3d83251ce0a7dd7b"  # this model runs its own Python code, and this is the revision that was read


def get(url, dst):
    dst = M / dst
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    print("fetching", url, flush=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "model-fetch/1.0"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    tmp.replace(dst)
    return dst


def untar(url, name):
    if (M / name).exists():
        return
    t = get(url, name + ".tar.bz2")
    with tarfile.open(t) as z:
        z.extractall(M, filter="data")
    t.unlink()


def main():
    for f in ("config.json", "model.bin", "preprocessor_config.json", "tokenizer.json", "vocabulary.json"):
        get(HF + "Systran/faster-whisper-large-v3/resolve/main/" + f, "whisper-large-v3/" + f)
    for f in ("LICENSE", "NOTICE", "config.json", "configuration_hima_asr.py", "modeling_hima_asr.py", "model.safetensors",
              "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json"):
        get(f"{HF}Prahaladha/hima-asr/resolve/{HIMA}/{f}", "hima/" + f)
    for f in ("LICENSE", "config.json", "langs.json", "model.bin", "source_vocabulary.json", "target_vocabulary.json"):
        get(HF + "flowmind-app/indicxlit-ct2/resolve/main/" + f, "indicxlit/" + f)
    untar(SHERPA + "speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2", "sherpa-onnx-pyannote-segmentation-3-0")
    get(SHERPA + "speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx", "speaker.onnx")
    untar(SHERPA + "audio-tagging-models/sherpa-onnx-ced-small-audio-tagging-2024-04-19.tar.bz2", "sherpa-onnx-ced-small-audio-tagging-2024-04-19")
    zoo = HF + "opencv/"
    get(zoo + "face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx", "yunet.onnx")
    get(zoo + "face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx", "sface.onnx")
    asd = "https://raw.githubusercontent.com/Junhua-Liao/LR-ASD/main/"
    for f in ("LICENSE", "ASD.py", "loss.py", "model/Classifier.py", "model/Encoder.py", "model/Model.py", "weight/finetuning_TalkSet.model"):
        get(asd + f, "lrasd/" + f)
    for f in ("Qwen3.5-9B-Q4_K_M.gguf", "mmproj-F16.gguf"):  # needs about 8 GB of GPU memory; Qwen3.5-4B also works
        get(HF + "unsloth/Qwen3.5-9B-GGUF/resolve/main/" + f, "vlm/" + f)
    print("models ready")


if __name__ == "__main__":
    main()
