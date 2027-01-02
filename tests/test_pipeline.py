"""The VLA end to end on synthetic marty shards and a fake MartyEnv: no robot, no network.

Loads SmolVLM2 (from the HF cache), so it wants a GPU. Run: pytest tests/
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marty_v1_data import N_ACTIONS, N_JOINTS, Dataset

from agent import Agent

STEPS = 30
DONE_STEPS = 5


def jpeg(rng):
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)).save(buf, "JPEG")
    return buf.getvalue()


def live_obs(rng):
    """What MartyEnv.observe() returns: full-size frame, degrees and gripper 0..1."""
    joints = np.r_[rng.uniform(-40, 40, 5), rng.uniform(0, 1)].astype(np.float32)
    return {"camera_scene": rng.integers(0, 256, (360, 640, 3), dtype=np.uint8),
            "joint_pos": joints, "joint_vel": np.zeros(6, np.float32)}


def write_shard(root, task, rng):
    shard = Dataset(str(root)).new_shard(task, STEPS, control_hz=20, gripper_present=True, calibration={},
                                         marty_commit="test", data_commit="test")
    for i in range(STEPS):
        action = np.zeros(6) if i in (3, 4) else rng.uniform(-1, 1, 6)  # two idle steps the reader drops
        info = {"jpeg": jpeg(rng), "link_ok": True, "applied_action": None, "state_t": i / 20,
                "frame_t": i / 20, "client_t": i / 20, "frame_age_ms": 0.0, "obs_age_ms": 0.0}
        shard.store(live_obs(rng), action, info, done=i >= STEPS - DONE_STEPS, exclude_action=False)
    shard.save()


class FakeEnv:
    """MartyEnv's step/reset contract, recording what it was sent."""

    def __init__(self, rng):
        self.rng = rng
        self.actions = []
        self.resets = 0

    def step(self, action):
        assert np.asarray(action).shape == (6,)
        self.actions.append(action)
        return live_obs(self.rng), 0.0, False, False, {}

    def reset(self):
        self.resets += 1
        return live_obs(self.rng), {}


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    root = tmp_path_factory.mktemp("dataset")
    rng = np.random.default_rng(0)
    write_shard(root, "pick up the red cup", rng)
    write_shard(root, "push the block left", rng)
    return str(root)


@pytest.fixture(scope="module")
def agent(shards):
    return Agent(data_path=shards)


def test_loads_shards_without_idle_steps(agent):
    assert agent.dataset.mem_ctr == 2 * (STEPS - 2)
    assert agent.dataset.camera_scene_memory.shape[1:] == (180, 320, 3)
    assert agent.dataset.terminal_memory[:agent.dataset.mem_ctr].sum() == 2 * DONE_STEPS


def test_keep_idle_keeps_idle_steps(shards):
    assert Agent(data_path=shards, keep_idle=1.0).dataset.mem_ctr == 2 * STEPS
    assert Agent(data_path=shards, keep_idle=0.5).dataset.mem_ctr == 2 * (STEPS - 1)


def test_training_batches_get_augment_mirror_and_joint_offset(agent, monkeypatch):
    """Both are the data library's per-batch options; Agent passes them to each training batch."""
    seen = []
    sample_batch = agent.dataset.sample_batch
    monkeypatch.setattr(agent.dataset, "sample_batch", lambda *a, **kw: seen.append(kw) or sample_batch(*a, **kw))
    monkeypatch.setattr(agent, "augment", True)
    monkeypatch.setattr(agent, "mirror", True)
    agent._get_microbatch_loss(2)
    agent.optimizer.zero_grad()
    assert len(seen) == 1 and seen[0]["augment"] is True and seen[0]["mirror"] is True
    assert list(seen[0]["joint_offset"]) == [3.0] * 5 + [0.0]   # ±3 deg on the arm joints, none on the gripper


def test_joint_dropout_only_reaches_training_prompts(shards, monkeypatch):
    """At 1.0 no training prompt has joints; validation and the live arm still get them all."""
    agent = Agent(data_path=shards, val_path=shards, joint_dropout=1.0)
    seen = []
    backbone = agent.vlm._backbone
    monkeypatch.setattr(agent.vlm, "_backbone", lambda images, prompts: seen.append(prompts) or backbone(images, prompts))
    agent._get_microbatch_loss(4)
    assert not any("Joints:" in p for p in seen[0])
    seen.clear()
    agent.validation_loss()
    assert all("Joints:" in p for p in seen[0])
    seen.clear()
    agent.get_action(live_obs(np.random.default_rng(6)), "pick up the red cup")
    assert "Joints:" in seen[0][0]


def test_joint_dropout_drops_a_share_of_each_batch(agent, monkeypatch):
    seen = []
    backbone = agent.vlm._backbone
    monkeypatch.setattr(agent.vlm, "_backbone", lambda images, prompts: seen.append(prompts) or backbone(images, prompts))
    monkeypatch.setattr(agent, "joint_dropout", 0.25)
    torch.manual_seed(0)
    for _ in range(8):
        agent._get_microbatch_loss(8)
    agent.optimizer.zero_grad()
    dropped = sum("Joints:" not in p for prompts in seen[::2] for p in prompts)  # every other pass is done's
    assert 6 <= dropped <= 26  # 16 of 64 expected


def test_microbatch_trains_policy_and_done_head(agent):
    agent.optimizer.zero_grad()
    losses = agent._get_microbatch_loss(4)
    assert np.all(np.isfinite(losses))
    lora = [p for n, p in agent.vlm.model.named_parameters() if n.endswith("up.weight") and p.requires_grad]
    assert lora and any(p.grad is not None and p.grad.abs().sum() > 0 for p in lora)
    assert agent.vlm.model.done_head.output.weight.grad.abs().sum() > 0
    agent.optimizer.zero_grad()


def test_vision_lora_trains_the_vision_encoder_and_connector(shards):
    agent = Agent(data_path=shards)
    agent._get_microbatch_loss(4)
    in_optimizer = {id(p) for p in agent.optimizer.param_groups[0]["params"]}
    ups = {n: p for n, p in agent.vlm.model.named_parameters()
           if n.endswith("up.weight") and n.startswith(("model.vision_model.", "model.connector."))}
    assert len(ups) == 12 * 6 + 1  # 12 layers of 4 attention and 2 MLP projections, and the connector's one
    for n, p in ups.items():
        assert p.grad is not None and p.grad.abs().sum() > 0 and id(p) in in_optimizer, n


def test_checkpoint_round_trip_restores_the_policy(shards, tmp_path):
    trained, path = Agent(data_path=shards), str(tmp_path / "trained.pth")
    with torch.no_grad():
        for n, p in trained.vlm.model.named_parameters():
            if n.endswith("up.weight"):
                p.normal_(std=0.01)
    images, joint_pos = trained.process_observation(live_obs(np.random.default_rng(8)))
    expected = trained.vlm.predict(images, ["pick up the red cup"], joint_pos)[0]
    trained.vlm.save_the_model(path)

    server = Agent(eval=True)
    assert not torch.allclose(server.vlm.predict(images, ["pick up the red cup"], joint_pos)[0], expected, atol=1e-3)
    server.vlm.load_the_model(path)
    torch.testing.assert_close(server.vlm.predict(images, ["pick up the red cup"], joint_pos)[0], expected)


def test_training_records_its_dataset(shards, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    agent = Agent(data_path=shards)
    agent.train(epochs=1, batch_size=2)
    assert "2 demos, 2 tasks" in capsys.readouterr().out
    trained_on, agent.vlm.trained_on = agent.vlm.trained_on, None
    assert {t["task"]: t["demos"] for t in trained_on} == {"pick_up_the_red_cup": 1, "push_the_block_left": 1}
    agent.vlm.load_the_model()
    assert agent.vlm.trained_on == trained_on


def test_checkpoint_without_vision_lora_is_rejected(agent, tmp_path):
    """Runs before 34 never trained these adapters; loading one must fail, not run with them at random."""
    path = str(tmp_path / "old.pth")
    agent.vlm.save_the_model(path)
    checkpoint = torch.load(path)
    checkpoint["trainable"] = {n: p for n, p in checkpoint["trainable"].items()
                               if not n.startswith(("model.vision_model.", "model.connector."))}
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="lacks trained parameters"):
        agent.vlm.load_the_model(path)


def test_validation_scores_held_out_demos_without_training(shards):
    """Same four losses as training, the same steps every time, and no gradient or change to the policy."""
    agent = Agent(data_path=shards, val_path=shards)
    trained = {n: p.detach().clone() for n, p in agent.vlm.model.named_parameters() if p.requires_grad}
    first = agent.validation_loss()
    assert len(first) == 4 and np.all(np.isfinite(first))
    np.testing.assert_allclose(agent.validation_loss(), first, rtol=1e-3)
    assert agent.vlm.model.training
    for n, p in agent.vlm.model.named_parameters():
        if p.requires_grad:
            assert p.grad is None and torch.equal(p, trained[n]), n


def test_validation_steps_are_the_same_in_every_run(shards):
    rows = [[b[0]["row"].tolist() for b in Agent(data_path=shards, val_path=shards).val_batches] for _ in range(2)]
    assert rows[0] == rows[1]


def test_live_frame_gets_one_action_per_step(agent):
    rng = np.random.default_rng(1)
    agent.reset_policy()
    action = agent.get_action(live_obs(rng), "pick up the red cup")
    assert action.shape == (N_ACTIONS,) and np.all(np.abs(action) <= 1)
    assert len(agent.action_queue) == agent.execute_steps - 1


def test_tiny_arm_commands_are_sent_as_zero(agent):
    """marty creeps on any nonzero command, so near-zero arm outputs become exactly 0 and real ones pass unchanged."""
    agent.action_queue = [np.array([0.029, -0.029, 0.031, -0.5, 0.002, 0.9], np.float32)]
    action = agent.get_action(live_obs(np.random.default_rng(8)), "pick up the red cup")
    agent.reset_policy()
    np.testing.assert_allclose(action, [0, 0, 0.031, -0.5, 0, 1], rtol=1e-6)


def test_live_frame_matches_training_reduction(agent):
    """A 360x640 frame from the env must reach the model exactly as load_data reduced the shards."""
    from marty_v1_data import frames
    frame = np.random.default_rng(2).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    images, joint_pos = agent.process_observation({"camera_scene": frame, "joint_pos": np.zeros(N_JOINTS)})
    np.testing.assert_array_equal(images[0], frames.resize(frame, (180, 320)))
    assert joint_pos.shape == (1, N_JOINTS)


def test_run_command_stops_at_the_step_limit_then_homes(agent, monkeypatch):
    monkeypatch.setattr(agent, "max_episode_steps", 6)
    monkeypatch.setattr(agent, "done_threshold", 2.0)  # unreachable, so the done rule never fires
    env = FakeEnv(np.random.default_rng(3))
    _, fired = agent.run_command(env, live_obs(env.rng), "push the block left")
    assert not fired and len(env.actions) == 6 and env.resets == 1
    assert agent.vlm.model.training  # rollout hands the model back in train mode


def test_run_command_stops_when_done_fires(agent, monkeypatch):
    monkeypatch.setattr(agent, "done_threshold", 0.0)  # every replan says done
    env = FakeEnv(np.random.default_rng(4))
    _, fired = agent.run_command(env, live_obs(env.rng), "push the block left")
    # done_patience replans in a row, execute_steps apart; the action at the stop isn't sent.
    assert fired and len(env.actions) == (agent.done_patience - 1) * agent.execute_steps and env.resets == 1


def test_nan_joint_reading_raises(agent):
    obs = live_obs(np.random.default_rng(5))
    obs["joint_pos"][0] = np.nan
    agent.reset_policy()
    with pytest.raises(ValueError, match="NaN"):
        agent.get_action(obs, "pick up the red cup")
