"""Local vision-language model through llama.cpp's server. Any GGUF with an mmproj file works: set VLM_MODEL / VLM_MMPROJ."""
import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .core import MODELS

SLOTS = 4


def find_server():
    c = [os.environ.get("LLAMA_SERVER"), shutil.which("llama-server"),
         *Path.home().glob(".unsloth/llama.cpp/build/bin/**/llama-server*"), *MODELS.glob("llama.cpp/**/llama-server*")]
    for p in c:
        if p and Path(p).is_file() and Path(p).stem == "llama-server" and Path(p).suffix in ("", ".exe"):
            return str(p)
    raise RuntimeError("llama-server not found. Install llama.cpp or set LLAMA_SERVER to its path.")


def find_model():
    if os.environ.get("VLM_MODEL"):
        return os.environ["VLM_MODEL"], os.environ["VLM_MMPROJ"]
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    dirs = [d for d in MODELS.glob("vlm*") if d.is_dir()]
    for want in ("Qwen3.5-9B", "Qwen3.5-4B", "Qwen3-VL"):
        dirs += hub.glob(f"models--*{want}*/snapshots/*")
    for d in dirs:
        proj = sorted(d.glob("mmproj*.gguf"))
        main = [f for f in sorted(d.glob("*.gguf")) if "mmproj" not in f.name.lower()]
        if proj and main:
            return str(main[0]), str(proj[0])
    raise RuntimeError("No vision model found. Put a GGUF and its mmproj file in models/vlm, or set VLM_MODEL and VLM_MMPROJ.")


def gpu_env():
    """llama.cpp's CUDA build silently falls back to the CPU (20x slower) when CUDA's BLAS is not on the path."""
    libs = [str(p.parent) for r in map(Path, sys.path) for p in r.glob("nvidia/cu*/bin/**/cublas64_*.dll")]
    return {**os.environ, "PATH": os.pathsep.join([*libs, os.environ.get("PATH", "")])}


class LLM:
    def __init__(self, ctx, slots=SLOTS, ctx_per_slot=8192):
        model, proj = find_model()
        self.name = Path(model).stem
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.log = open(ctx.path("llama.log"), "ab")
        self.p = subprocess.Popen([find_server(), "-m", model, "--mmproj", proj, "--host", "127.0.0.1", "--port", str(port),
                                   "-ngl", "99", "-c", str(slots * ctx_per_slot), "-np", str(slots), "--jinja"],
                                  stdout=self.log, stderr=subprocess.STDOUT, env=gpu_env())
        t = time.time()
        while True:
            if self.p.poll() is not None:
                raise RuntimeError(f"llama-server stopped while loading. See {ctx.path('llama.log')}")
            try:
                if urllib.request.urlopen(self.url + "/health", timeout=2).status == 200:
                    break
            except OSError:
                pass
            if time.time() - t > 300:
                self.close()
                raise RuntimeError("llama-server did not become ready within 5 minutes")
            time.sleep(.5)

    def ask(self, prompt, schema, images=(), max_tokens=700, temperature=0.0):
        """JSON answer constrained to `schema`. images: BGR arrays, shown before the prompt.
        A list as prompt mixes texts and pictures in the order given."""
        import cv2
        content = []
        for im in prompt if isinstance(prompt, list) else [*images, prompt]:
            if isinstance(im, str):
                content.append({"type": "text", "text": im})
                continue
            b = base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1]).decode()
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b}})
        body = {"messages": [{"role": "user", "content": content}], "temperature": temperature, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {"name": "out", "strict": True, "schema": schema}}}
        for attempt in range(3):
            req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
            try:
                r = json.load(urllib.request.urlopen(req, timeout=600))
                return json.loads(r["choices"][0]["message"]["content"])
            except ValueError:  # ran out of tokens inside the JSON, usually a repetition loop
                body["temperature"], body["repeat_penalty"] = .4, 1.15
            except OSError:
                if self.p.poll() is not None:
                    raise RuntimeError("llama-server stopped unexpectedly; see llama.log")
                time.sleep(2)
        return None

    def close(self):
        self.p.kill()
        self.p.wait()
        self.log.close()

    __enter__ = lambda self: self

    def __exit__(self, *a):
        self.close()


def obj(**props):
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


STR = {"type": "string"}
enum = lambda *v: {"type": "string", "enum": list(v)}
arr = lambda x, n=None: {"type": "array", "items": x, **({"maxItems": n} if n else {})}
