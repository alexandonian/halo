"""One Halo SFT run on Modal: `halo launch sft` in Halo's public image, on one GPU, reading its inputs from and writing
its checkpoints to a private Modal Volume. Set the four variables below through the environment and run with `modal run` (see README). No secret is passed: the base model is public."""
import os
import subprocess
import time

import modal

VOLUME = os.environ["HALO_MODAL_VOLUME"]
IMAGE = os.environ["HALO_MODAL_IMAGE"]
GPU = os.environ["HALO_MODAL_GPU"]
TIMEOUT_S = int(os.environ["HALO_MODAL_TIMEOUT_S"])

app = modal.App("halo-sft-" + VOLUME)
volume = modal.Volume.from_name(VOLUME)
# Modal imports this file again inside the container, so the four settings ride in the image's environment too.
image = modal.Image.from_registry(IMAGE).env({
    "HF_HOME": "/tmp/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HALO_MODAL_VOLUME": VOLUME, "HALO_MODAL_IMAGE": IMAGE, "HALO_MODAL_GPU": GPU, "HALO_MODAL_TIMEOUT_S": str(TIMEOUT_S)})


@app.function(image=image, gpu=GPU, timeout=TIMEOUT_S, volumes={"/vol": volume}, retries=0)
def train():
    start = time.time()
    result = subprocess.run(["halo", "launch", "sft", "/vol/in/sft.yaml"])
    volume.commit()
    print(f"halo exit {result.returncode} after {time.time() - start:.0f} s", flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


@app.local_entrypoint()
def main():
    train.remote()
