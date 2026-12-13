import os
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent

# grad_accum 2: on Franka the done pass's gradient took batch 64 to 24.8 GiB, over the 3090's 24 GB.
# The processor feeds the model 512x512 either way, so marty's frames should cost the same.
# KEEP_IDLE (0 to 1) is the share of idle steps to train on, e.g. KEEP_IDLE=0.2.
# CHUNK_SIZE is how many future actions each prediction covers (20 Hz steps), e.g. CHUNK_SIZE=32.
# AUGMENT=1 shifts and colour-jitters every training frame (augment.py).
agent = Agent(grad_accum_steps=2, keep_idle=float(os.environ.get("KEEP_IDLE", 0.0)),
              chunk_size=int(os.environ.get("CHUNK_SIZE", 8)),
              augment=os.environ.get("AUGMENT", "0") == "1")

# EPOCHS overrides the length, e.g. EPOCHS=300 for a Beekeeper smoke run.
agent.train(epochs=int(os.environ.get("EPOCHS", 2000)), batch_size=64)
