import numpy as np
import torch
import torch.nn.functional as F
import math
import datetime
import subprocess
from torch.optim.adam import Adam

from torch.utils.tensorboard import SummaryWriter

from marty_v1_data import frames
from marty_v1_data import N_ACTIONS, N_JOINTS, Dataset
from vlm import VisionLanguageModel

from config import SMOLVLM2_CONFIG_500M

# Actions and joints are [base, shoulder, elbow, tilt, spinner, gripper]: five arm joints, then the gripper.
N_ARM = 5


def git(*args):
    """A git command's stdout, or "" if git fails."""
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def git_label():
    """branch_shorthash for run names; the hash pins the exact code even if the branch name is off."""
    return f"{git('branch', '--show-current') or 'detached'}_{git('rev-parse', '--short', 'HEAD') or 'nogit'}"


# Chunks near a demo's end run past it; mask zeroes those steps so the arm isn't taught to keep moving after the demo stops.
def masked_mse(pred, target, mask):
    per_step = ((pred - target) ** 2).mean(dim=-1)
    return (per_step * mask).sum() / mask.sum()


def label_still_end_done(dataset):
    """Label done every step after a demo's last motion. Done is a button press, a median 0.3 s after the arm
    stops, so the steps in between look done but were recorded as not done. Their actions still train the policy."""
    start = 0
    for end in np.unique(dataset.episode_end_memory[:dataset.mem_ctr]):
        done = dataset.terminal_memory[start:end]  # a view: writing to it relabels the dataset
        # An excluded step (fumble mark, link drop) counts as motion: its action can't show the arm was still.
        moving = dataset.action_memory[start:end].any(axis=1) | ~dataset.action_ok_memory[start:end]
        before_press = np.flatnonzero(moving & ~done)
        if done.any() and len(before_press):
            done[before_press[-1] + 1:] = True
        start = end


class Agent:

    def __init__(self, eval=False, data_path="dataset",
                 val_path=None,
                 learning_rate=0.0001,
                 gripper_weight=0.125,
                 chunk_size=8,
                 execute_steps=4,
                 warmup_steps=200,
                 min_lr_fraction=0.1,
                 done_threshold=0.5,
                 done_patience=2,
                 done_learning_rate=3e-4,
                 lora_rank=16,
                 max_buffer_size=100000,
                 grad_accum_steps=1,
                 done_grad_scale=0.1,
                 joint_offset_deg=3.0,
                 image_size=(180, 320),
                 max_episode_steps=1200,
                 keep_idle=0.0,
                 augment=False,
                 mirror=False,
                 joint_dropout=0.0,
                 still_end_is_done=False):
        # 0.26 (L1-equalized) left gripper error unchanged and drove the arm off target in run 4; revisit once the model sees joint state.
        self.gripper_weight = gripper_weight
        # Action chunking, as in ACT and diffusion policy: predict the next chunk_size actions, run the first execute_steps, then look again.
        self.chunk_size = chunk_size
        self.execute_steps = execute_steps
        # Linear warmup over warmup_steps, then cosine decay to min_lr_fraction of the peak LR by the last epoch.
        self.warmup_steps = warmup_steps
        self.min_lr_fraction = min_lr_fraction
        self.learning_rate = learning_rate
        # Stop once done_prob reaches done_threshold on done_patience replans in a row.
        self.done_threshold = done_threshold
        self.done_patience = done_patience
        self.lora_rank = lora_rank  # adapter rank on every attention and MLP projection
        # Shift and colour-jitter every training frame (marty-v1-data's sample_batch); live frames are never touched.
        self.augment = augment
        # Swap left and right in half the training samples: frame, base and spinner together (sample_batch's mirror).
        self.mirror = mirror
        # Share of training samples whose prompt leaves out the joint readings, so the policy has to aim from the
        # image. Validation and the live arm always get them.
        self.joint_dropout = joint_dropout

        self.grad_accum_steps = grad_accum_steps  # batch_size is split into this many backward passes per optimizer step
        # 60 s at 20 Hz. A guess until there are demos: set it just above the longest one.
        self.max_episode_steps = max_episode_steps
        # (height, width), a whole-number reduction of marty's 360x640 (frames.SUPPORTED_SIZES). The processor
        # squares it to 512x512 either way, as SmolVLM does its own global image; (180, 320) keeps 100k steps
        # at ~17 GB of RAM, where full resolution would need ~69 GB.
        self.image_size = tuple(image_size)

        num_actions = N_ACTIONS
        # Calibration error when a joint is re-zeroed, added to each training batch's joint readings; the Franka
        # policy held up to about ±5 deg with ±3 deg here. The gripper reads its own homed stops, so it gets none.
        self.joint_offset = np.r_[np.full(N_ARM, joint_offset_deg), np.zeros(N_JOINTS - N_ARM)]
        self.dataset = Dataset(data_path)

        if not eval:
            # Share of the idle (all-zero action) steps to train on: 0 drops them all, 1 keeps every one.
            self.dataset.load(max_buffer_size, self.image_size, keep_idle=keep_idle)
            if still_end_is_done:
                label_still_end_done(self.dataset)

        # Demos kept out of training, for the validation losses; None trains without them.
        self.val_batches = []
        if val_path and not eval:
            self.val_dataset = Dataset(val_path)
            self.val_dataset.load(max_buffer_size, self.image_size, keep_idle=keep_idle)
            # Same labels as training, so validation_loss/done can't be compared with a run that has this off.
            if still_end_is_done:
                label_still_end_done(self.val_dataset)
            # Drawn once, with a fixed seed: every check, in every run, scores the same 512 steps.
            # No augment, joint offset or rephrasing, so a change in the loss is a change in the policy.
            rng_state = np.random.get_state()
            np.random.seed(0)
            self.val_batches = [self.val_dataset.sample_batch(32, chunk_size, vary_phrases=False) for _ in range(16)]
            np.random.set_state(rng_state)

        self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

        
        self.vlm = VisionLanguageModel(vlm_config=SMOLVLM2_CONFIG_500M,
                                       num_actions=num_actions,
                                       chunk_size=self.chunk_size,
                                       lora_rank=lora_rank,
                                       done_grad_scale=done_grad_scale)
        self.reset_policy()

        # Group 0 is the policy, which follows the LR schedule; group 1 is the done head at a constant rate.
        self.optimizer = Adam([{"params": [p for n, p in self.vlm.model.named_parameters()
                                           if p.requires_grad and not n.startswith("done_head.")]},
                               {"params": self.vlm.model.done_head.parameters(), "lr": done_learning_rate}],
                              self.learning_rate)

    def process_observation(self,obs):
        images    = obs['camera_scene']
        joint_pos = torch.tensor(obs['joint_pos'], dtype=torch.float32).to(self.device)

        # MartyEnv gives full 360x640 frames; reduce them through the call load_data made on the shards,
        # so the policy sees exactly what it trained on. Batches from the dataset are already reduced.
        if images.shape[-3:-1] != self.image_size:
            images = frames.resize(images, self.image_size)

        # Images stay uint8 HWC numpy for the processor, which moves them to
        # the GPU itself. A single frame from the env gets a batch dim here.
        if images.ndim == 3:
            images    = images[None]
            joint_pos = joint_pos.unsqueeze(0)

        return list(images), joint_pos



    def train(self, epochs, batch_size):
        summary_writer_name = f'runs/{git_label()}_{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}'
        summary_writer_name = summary_writer_name + f"_bs={batch_size}"
        summary_writer = SummaryWriter(summary_writer_name)

        print(f"{self.dataset.terminal_memory[:self.dataset.mem_ctr].sum()} done frames of {self.dataset.mem_ctr}", flush=True)

        for epoch in range(epochs):
            lr = self.learning_rate * self._lr_factor(epoch, epochs)
            self.optimizer.param_groups[0]["lr"] = lr

            self.optimizer.zero_grad()
            losses = np.zeros(4)
            for _ in range(self.grad_accum_steps):
                losses += self._get_microbatch_loss(batch_size // self.grad_accum_steps)
            self.optimizer.step()
            loss, arm_loss, gripper_loss, done_loss = losses / self.grad_accum_steps

            if(epoch % 10 == 0):
                summary_writer.add_scalar("loss/action", loss, epoch)  # what the policy minimizes: arm + gripper_weight * gripper
                summary_writer.add_scalar("loss/arm_joints", arm_loss, epoch)
                summary_writer.add_scalar("loss/gripper", gripper_loss, epoch)
                summary_writer.add_scalar("loss/done", done_loss, epoch)
                summary_writer.add_scalar("optim/lr", lr, epoch)

            if(epoch % 100 == 0):
                print(f"Epoch: {epoch} Loss: {loss} Done loss: {done_loss:.4f}", flush=True)
                if self.val_batches:
                    val_loss, val_arm_loss, val_gripper_loss, val_done_loss = self.validation_loss()
                    summary_writer.add_scalar("validation_loss/action", val_loss, epoch)
                    summary_writer.add_scalar("validation_loss/arm_joints", val_arm_loss, epoch)
                    summary_writer.add_scalar("validation_loss/gripper", val_gripper_loss, epoch)
                    summary_writer.add_scalar("validation_loss/done", val_done_loss, epoch)
                    print(f"Epoch: {epoch} Validation loss: {val_loss} Done loss: {val_done_loss:.4f}", flush=True)
                self.vlm.save_the_model()

            # Kept per 1000 steps so a good point in training can't be overwritten by later saves. There is
            # no sim to roll out in yet, so picking among them means running them on the arm.
            if(epoch and epoch % 1000 == 0):
                self.vlm.save_the_model(f"checkpoints/smolvlm2-step{epoch}.pth")

        self.vlm.save_the_model()
        self.vlm.save_the_model(f"checkpoints/smolvlm2-step{epochs}.pth")

    def _get_microbatch_loss(self, batch_size):
        """Forward and backward on one sampled batch, scaled for accumulation; returns (loss, arm, gripper, done) as floats."""
        batch = self.dataset.sample_batch(batch_size, self.chunk_size, augment=self.augment,
                                          joint_offset=self.joint_offset, mirror=self.mirror)
        loss, arm_loss, gripper_loss, done_loss = self._batch_losses(batch, self.dataset, self.joint_dropout)

        # Done's loss reaches the LoRA at done_grad_scale, and only through the joint-free pass.
        ((loss + done_loss) / self.grad_accum_steps).backward()
        return loss.item(), arm_loss.item(), gripper_loss.item(), done_loss.item()

    @torch.no_grad()
    def validation_loss(self):
        """The training losses (loss, arm, gripper, done) on the held-out demos, as floats."""
        self.vlm.model.eval()
        losses = np.mean([[l.item() for l in self._batch_losses(batch, self.val_dataset)] for batch in self.val_batches], axis=0)
        self.vlm.model.train()
        return tuple(losses)

    def _batch_losses(self, batch, dataset, joint_dropout=0.0):
        """(loss, arm, gripper, done) as tensors for one of dataset's batches; shared by training and validation."""
        states, actions, action_mask, tasks = batch
        images, joint_pos = self.process_observation(states)
        actions = torch.tensor(actions).to(self.device).float()          # (batch, chunk, 6)
        action_mask = torch.tensor(action_mask).to(self.device).float()  # (batch, chunk)

        pred_actions, done_logits = self.vlm.forward(images, tasks, joint_pos, joint_dropout)
        arm_loss     = masked_mse(pred_actions[..., :N_ARM], actions[..., :N_ARM], action_mask)
        gripper_loss = masked_mse(pred_actions[..., N_ARM:], actions[..., N_ARM:], action_mask)
        loss = arm_loss + self.gripper_weight * gripper_loss
        return loss, arm_loss, gripper_loss, self._done_loss(done_logits, dataset.terminal_memory[states["row"]])

    def _lr_factor(self, epoch, epochs):
        """Linear warmup over warmup_steps, then cosine decay to min_lr_fraction by the last epoch."""
        if epoch < self.warmup_steps:
            return (epoch + 1) / self.warmup_steps
        progress = (epoch - self.warmup_steps) / max(1, epochs - self.warmup_steps)
        return self.min_lr_fraction + (1 - self.min_lr_fraction) * 0.5 * (1 + math.cos(math.pi * progress))

    def _done_loss(self, logits, is_done):
        """BCE on the demo's done label, with done frames weighted to count as much as all the others together."""
        targets = torch.tensor(is_done, dtype=logits.dtype, device=logits.device)
        positives = targets.sum()
        # About 4% of batches have no done frame; clamp keeps pos_weight finite there.
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=(len(targets) - positives) / positives.clamp(min=1))

    def reset_policy(self):
        """Forget any queued actions; call at the start of every episode."""
        self.action_queue = []
        self.done_streak = 0

    def get_action(self, obs, prompt):
        """Next action for one env. The model only runs when the queue is empty, i.e. every execute_steps steps."""
        if not self.action_queue:
            images, joint_pos = self.process_observation(obs)
            chunks, done_prob = self.vlm.predict(images, [prompt], joint_pos)
            self.action_queue = list(chunks[0][:self.execute_steps].cpu().numpy())
            self.done_streak = self.done_streak + 1 if done_prob.item() >= self.done_threshold else 0
            
        action = self.action_queue.pop(0)

        if action[-1:] < -0.3:
            action[-1:] = -1
        elif action[-1:] > 0.3:
            action[-1] = 1
        else:
            action[-1] = 0
        
        return action

    def stopping(self):
        """The done rule: done_prob at or above done_threshold on done_patience replans in a row."""
        return self.done_streak >= self.done_patience

    def rollout(self, env, obs, prompt):
        """Runs the policy from obs until the done rule fires or max_episode_steps pass.

        The live arm knows nothing about tasks, so there is no success to report: the
        person watching judges that. Returns (obs, step the policy stopped at or None)."""
        self.reset_policy()
        self.vlm.model.eval()
        stop_at = None
        for t in range(self.max_episode_steps):
            action = self.get_action(obs, prompt)
            if self.stopping():
                stop_at = t
                break
            obs, _, _, _, _ = env.step(action)
        self.vlm.model.train()
        return obs, stop_at

    def run_command(self, env, obs, prompt):
        """Act until the done rule fires or time runs out, then go home.

        MartyEnv.reset() homes the arm (marty runs the move) and blocks until it is home.
        Returns (obs after homing, whether done fired)."""
        _, stop_at = self.rollout(env, obs, prompt)
        obs, _ = env.reset()
        return obs, stop_at is not None
