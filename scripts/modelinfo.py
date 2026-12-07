import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import Agent
from tasks import task_from_argv
from torchinfo import summary

# Trained on 512 frames; the 448 checkpoint needs the first-training-run branch.
# CHECKPOINT = "checkpoints/smolvlm2-512-step4900.pth"
CHECKPOINT = "checkpoints/franka-kitchen-vla2-2.pth"

task = "microwave"

agent = Agent(eval=True)
agent.vlm.load_the_model(CHECKPOINT)

summary(agent.vlm.model, depth=1)

for param in agent.vlm.model.model.text_model.layers[:4].parameters():
    param.requires_grad = True

summary(agent.vlm.model, depth=1)
