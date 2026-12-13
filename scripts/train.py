import os
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent

# grad_accum 2: on Franka the done pass's gradient took batch 64 to 24.8 GiB, over the 3090's 24 GB.
# The processor feeds the model 512x512 either way, so marty's frames should cost the same.
# IDLE_FRACTION (0 to 1) is the share of idle steps to train on, e.g. IDLE_FRACTION=0.2.
# AUGMENT=1 shifts and colour-jitters every training frame (augment.py).
agent = Agent(grad_accum_steps=2, idle_fraction=float(os.environ.get("IDLE_FRACTION", 0.0)),
              augment=os.environ.get("AUGMENT", "0") == "1")

# EPOCHS overrides the length, e.g. EPOCHS=300 for a Beekeeper smoke run.
agent.train(epochs=int(os.environ.get("EPOCHS", 2000)), batch_size=64)
