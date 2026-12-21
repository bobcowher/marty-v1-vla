import os
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent

# Batch 32 in one pass: the same 32-sample microbatch as batch 64 in two halves, so the done loss is weighted
# the same way. 12000 steps see 384k samples, 75% of the 512k that batch 64 saw in 8000.
# Settings live here, not in environment variables, so a commit names a result: test a new
# value on its own branch.
#   keep_idle:  share (0 to 1) of the idle steps to train on.
#   chunk_size: future actions per prediction, in 20 Hz steps.
#   augment:    shift and colour-jitter every training frame (marty-v1-data's sample_batch).
#   mirror:     swap left and right in half the training samples (marty-v1-data's sample_batch).
#   joint_dropout: share of training samples whose prompt leaves out the joint readings.
#   adam_beta1: Adam's momentum; 0.9 blends about 10 batches into each update, 0.5 about 2.
#   group_by_task: each batch from one task, tasks picked in proportion to their steps (marty-v1-data's sample_batch).
agent = Agent(grad_accum_steps=1, keep_idle=1.0, chunk_size=16, augment=True, mirror=True, joint_dropout=0.25, group_by_task=True, adam_beta1=0.5,
              val_path="/data/datasets/marty-v1-validation",  # on lab: 5% of the demos, never trained on
              max_buffer_size=200000)

# EPOCHS overrides the length for a Beekeeper smoke run only, e.g. EPOCHS=300; a real run leaves it unset.
agent.train(epochs=int(os.environ.get("EPOCHS", 12000)), batch_size=32)
