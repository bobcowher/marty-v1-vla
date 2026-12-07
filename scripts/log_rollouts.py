"""Record per-step actions and joints for rollouts of one checkpoint, then compare successes and failures."""
import argparse
import os
import sys

os.environ["MUJOCO_GL"] = "egl"
sys.path.insert(0, os.getcwd())

import numpy as np

from agent import Agent, with_joint_state
from tasks import TASKS

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default="checkpoints/franka-kitchen-vla2-7-smolvlm2-step4000.pth")
parser.add_argument("--task", default="hinge cabinet")
parser.add_argument("--rollouts", type=int, default=30)
parser.add_argument("--out", default="eval_results/trace_7_4000_hinge.npz")
args = parser.parse_args()

agent = Agent(eval=True)
agent.vlm.load_the_model(args.checkpoint)
agent.vlm.model.eval()

traces = {}
outcomes = []
for i in range(args.rollouts):
    env = agent._make_env(args.task, "rgb_array")
    obs, _ = env.reset()
    done = trunc = False
    actions, joints, total = [], [], 0.0
    while not (done or trunc):
        images, joint_pos, _ = agent.process_observation(obs)
        action = agent.vlm.get_action(images, with_joint_state([TASKS[args.task]], joint_pos)).float().cpu().numpy().squeeze()
        actions.append(action)
        joints.append(joint_pos.cpu().numpy().squeeze())
        obs, reward, done, trunc, _ = env.step(action)
        total += reward
    env.close()
    outcomes.append(total > 0)
    traces[f"actions_{i}"], traces[f"joints_{i}"] = np.array(actions), np.array(joints)
    print(f"{i} {'success' if total > 0 else 'fail'} steps={len(actions)}", flush=True)
    np.savez_compressed(args.out, success=np.array(outcomes), **traces)
