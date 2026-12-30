"""Cache framewise frozen V-JEPA 2 features on the VOT RGB crops."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import VJEPA2Model

from train_level0 import CONTEXT, FRAMES


MODEL = "facebook/vjepa2-vitl-fpc64-256"
REVISION = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"


def frame_encoder():
    model = VJEPA2Model.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).eval().cuda()
    encoder = model.encoder
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    grid = model.config.crop_size // model.config.patch_size
    print("Frozen encoder parameters:", sum(parameter.numel() for parameter in encoder.parameters()), flush=True)

    def encode(frames):
        images = (frames.cuda().float() / 255 - mean) / std
        # A single frame becomes one tubelet by internal duplication; no other frame enters the encoder.
        tokens = encoder(pixel_values_videos=images[:, None]).last_hidden_state
        spatial = tokens.transpose(1, 2).unflatten(-1, (grid, grid))
        return F.adaptive_avg_pool2d(spatial, (4, 4)).flatten(1)

    return encode, model.config.crop_size


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rgb", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=64, help="Frames per GPU batch")
    parser.add_argument("--split", action="append", choices=("train", "probe", "validation", "test"))
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("batch must be positive")
    encode, crop_size = frame_encoder()
    args.output.mkdir(parents=True, exist_ok=False)
    for index, split in enumerate(args.split or ("train", "probe", "test")):
        data = torch.load(args.rgb / f"{split}.pt", weights_only=True, mmap=True)
        images = data.pop("images")
        if images.shape[1:] != (FRAMES, 3, crop_size, crop_size):
            raise ValueError(f"Unexpected RGB clip shape: {tuple(images.shape)}")
        if index == 0:
            torch.testing.assert_close(encode(images[0])[:CONTEXT], encode(images[0, :CONTEXT]),
                                       atol=0.02, rtol=0.02)
            print("Context features match when future frames are omitted", flush=True)
        chunks = []
        for batch in images.flatten(0, 1).split(args.batch):
            chunks.append(encode(batch).cpu().to(torch.float16))
        features = torch.cat(chunks).unflatten(0, (len(images), FRAMES))
        assert features.isfinite().all()
        torch.save(data | {"features": features, "backbone": MODEL, "revision": REVISION},
                   args.output / f"{split}.pt")
        print(split, tuple(features.shape), flush=True)


if __name__ == "__main__":
    main()
