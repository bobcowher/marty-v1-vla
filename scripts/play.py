"""Give the policy commands in a row on the real arm. Usage: python scripts/play.py [--checkpoint PATH] [--host marty.local] [--execute-steps N]

The arm homes at the start and after every command. Between commands nothing is sent,
so marty holds still (an action lasts 100 ms), and touching marty's own pad always wins.
"""
import argparse
import socket
import sys
from pathlib import Path

# Make the project root importable when run as scripts/<name>.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from marty_gym import make_env
from marty_v1_data import N_ACTIONS

from agent import Agent

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="checkpoints/smolvlm2.pth")
parser.add_argument("--host", default="marty.local")
# Defaults to the whole chunk: running all 8 of an 8-step chunk (0.4 s at 20 Hz) stopped the arm
# dithering between directions that 4 steps (0.2 s) per replan showed.
parser.add_argument("--execute-steps", type=int)
args = parser.parse_args()

# The checkpoint doesn't record its chunk size, but the action head outputs N_ACTIONS per chunk step.
chunk_size = torch.load(args.checkpoint, map_location="cpu")["trainable"]["lm_head.output.bias"].numel() // N_ACTIONS
execute_steps = args.execute_steps or chunk_size
print(f"chunk_size={chunk_size}, execute_steps={execute_steps}", flush=True)

agent = Agent(eval=True, chunk_size=chunk_size,  # eval: no data is loaded
              execute_steps=execute_steps)
agent.vlm.load_the_model(args.checkpoint)

env = make_env("live", host=args.host, client_name=f"vla@{socket.gethostname()}")
try:
    print("Homing...", flush=True)
    obs, _ = env.reset()

    prompt = None
    while True:
        typed = input("\nCommand (Enter repeats the last one, h homes, q quits): ").strip()
        if typed == "q":
            break
        if typed == "h":
            obs, _ = env.reset()
            continue
        prompt = typed or prompt
        if prompt is None:
            continue
        obs, fired = agent.run_command(env, obs, prompt)
        print(f"done {'fired' if fired else f'never fired in {agent.max_episode_steps} steps'}, went home.")
except (KeyboardInterrupt, EOFError):
    pass
finally:
    env.close()
