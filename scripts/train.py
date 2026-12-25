import os
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent

# grad_accum 2: on Franka the done pass's gradient took batch 64 to 24.8 GiB, over the 3090's 24 GB.
# The processor feeds the model 512x512 either way, so marty's frames should cost the same.
# Settings live here, not in environment variables, so a commit names a result: test a new
# value on its own branch.
#   keep_idle:  share (0 to 1) of the idle steps to train on.
#   chunk_size: future actions per prediction, in 20 Hz steps.
#   augment:    shift and colour-jitter every training frame (marty-v1-data's sample_batch).
#   mirror:     swap left and right in half the training samples (marty-v1-data's sample_batch).
#   joint_dropout: share of training samples whose prompt leaves out the joint readings.
#   vision_lora: LoRA on the vision encoder and connector as well as the language model.
#   task_power:  mixed-task sampling temperature (usable steps ** task_power; 0.5 = sqrt weighting).
agent = Agent(grad_accum_steps=2, keep_idle=1.0, chunk_size=16, augment=True, mirror=True, joint_dropout=0.25,
              vision_lora=True, task_power=0.5,
              val_path="/data/datasets/marty-v1-validation")  # on lab: 5% of the demos, never trained on

# EPOCHS overrides the length for a Beekeeper smoke run only, e.g. EPOCHS=300; a real run leaves it unset.
agent.train(epochs=int(os.environ.get("EPOCHS", 8000)), batch_size=64)
