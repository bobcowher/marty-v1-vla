"""Model shapes and batch invariance on real shards. Usage: python scripts/smoke_test.py [dataset]"""
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from PIL import Image, ImageDraw
from config import SMOLVLM2_CONFIG_500M
from agent import Agent
from marty_v1_data.dataset import N_ACTIONS, N_JOINTS

agent = Agent(data_path=sys.argv[1] if len(sys.argv) > 1 else "dataset")
vlm = agent.vlm

n_params = sum(p.numel() for p in vlm.model.parameters())
print(f"Loaded {SMOLVLM2_CONFIG_500M['model_id']} ({n_params/1e6:.0f}M params) on {vlm.device}")

# Batch test: two real dataset frames plus two synthetic ones, all uint8 HWC
# like process_observation hands out. Prompt lengths differ so padding is
# actually exercised.
states, _, _, tasks = agent.dataset.sample_batch(2)
images, joint_pos = agent.process_observation(states)

h, w = agent.image_size
red = Image.new("RGB", (w, h), "white")
ImageDraw.Draw(red).rectangle([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill="red")
green = Image.new("RGB", (w, h), "white")
ImageDraw.Draw(green).ellipse([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill="green")
images += [np.array(red), np.array(green)]
tasks  += ["What color is the square in this image?", "Circle?"]
joint_pos = torch.cat([joint_pos, torch.zeros(2, N_JOINTS, device=joint_pos.device)])

batched, _ = vlm.predict(images, tasks, joint_pos)
print(batched)

# 1. One chunk of chunk_size x 6 actions per sample.
expected = (len(images), agent.chunk_size, N_ACTIONS)
assert batched.shape == expected, f"expected {expected}, got {tuple(batched.shape)}"

# 2. Clamped into the normalized action range.
assert batched.min() >= -1 and batched.max() <= 1, "predict output escaped [-1, 1]"

# 3. Batch invariance: each sample alone must match its row in the batch. Right
#    padding, or reading the wrong position, shows up here as a large diff on
#    the shorter prompts. bf16 noise alone stays well under the tolerance.
for i, (img, task) in enumerate(zip(images, tasks)):
    alone, _ = vlm.predict([img], [task], joint_pos[i:i + 1])
    diff = (alone[0].float() - batched[i].float()).abs().max().item()
    print(f"sample {i}: max |alone - batched| = {diff:.4f}  ({task!r})")
    assert diff < 0.05, f"sample {i} changes when batched"

print("Batch test passed")
