"""Evaluate one checkpoint under a prompt set; rollout i uses phrases[i % len]. Runs from main: prompt code is the only diff vs prompt-paraphrases."""
import argparse
import json
import os
import sys
import time

os.environ["MUJOCO_GL"] = "egl"
sys.path.insert(0, os.getcwd())

import torch

from agent import Agent, EVAL_TASKS
from tasks import TASKS

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--set", required=True, help="orig, or a JSON file of task -> phrases")
parser.add_argument("--rollouts", type=int, default=20)
parser.add_argument("--out", required=True)
args = parser.parse_args()


def phrase_set(name):
    if name == "orig":
        return {t: [TASKS[t]] for t in EVAL_TASKS}
    with open(name) as f:
        return json.load(f)


phrases = phrase_set(args.set)
set_name = os.path.splitext(os.path.basename(args.set))[0]

# Resume: count finished rollouts per task for this label+set.
done = {}
if os.path.exists(args.out):
    with open(args.out) as f:
        for line in f:
            row = json.loads(line)
            if row["label"] == args.label and row["set"] == set_name:
                done[row["task"]] = done.get(row["task"], 0) + 1

agent = Agent(eval=True)
agent.vlm.load_the_model(args.checkpoint)
agent.vlm.model.eval()

for task in EVAL_TASKS:
    for i in range(done.get(task, 0), args.rollouts):
        prompt = phrases[task][i % len(phrases[task])]
        start = time.time()
        env = agent._make_env(task, "rgb_array")
        obs, _ = env.reset()
        chunked = hasattr(agent, "get_action")  # action-chunking branches plan several steps per model call
        if chunked:
            agent.reset_policy()
        done_flag = trunc = False
        total_reward = 0.0
        with torch.no_grad():
            while not (done_flag or trunc):
                images, joint_pos, _ = agent.process_observation(obs)
                if chunked:
                    action = agent.get_action(images, prompt, joint_pos)
                else:
                    from agent import with_joint_state  # pre-chunking branches only
                    action = agent.vlm.get_action(images, with_joint_state([prompt], joint_pos)).cpu().numpy().squeeze()
                obs, reward, done_flag, trunc, _ = env.step(action)
                total_reward += reward
        env.close()
        with open(args.out, "a") as f:
            f.write(json.dumps({"label": args.label, "set": set_name, "task": task, "prompt": prompt,
                                "success": bool(total_reward > 0),
                                "seconds": round(time.time() - start, 1)}) + "\n")
