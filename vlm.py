import math
import os
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
import torch.nn as nn
from torchinfo import summary


# Marty's soft limits in degrees (marty-v1 core/robot.py JOINT_RANGES), then the gripper's 0 (open) to 1 (closed).
# Each joint is binned to its own range. Narrow these to the data's spread once there are demos.
JOINT_MIN = torch.tensor([-90.0, -52.3,  -5.8, -90.0, -90.0, 0.0])
JOINT_MAX = torch.tensor([ 90.0, 102.7, 137.4,  90.0,  90.0, 1.0])
# Saved with every checkpoint; one trained with done on the joint-text pass would load silently and misbehave.
DONE_INPUT = "image_and_prompt"
# The linear layers LoRA wraps: every attention and MLP projection of each part.
TEXT_LORA = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
VISION_LORA = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")
CONNECTOR_LORA = ("proj",)


def scale_grad(x, scale):
    """Identity forward; backward passes scale times the gradient."""
    return x.detach() + scale * (x - x.detach())


class VisionLanguageModel:

    def __init__(self, vlm_config, num_actions, chunk_size=1, done_hidden_dim=756, control_hidden_dim=756, lora_rank=16, lora_alpha=32, done_grad_scale=0.1, vision_lora=False):

        torch.manual_seed(123)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = vlm_config
        self.num_actions = num_actions
        self.chunk_size = chunk_size
        # Share of done's gradient that reaches the LoRA; 0.0 starved microwave of door-angle features (run 149), 0.1 fixed it (151).
        self.done_grad_scale = done_grad_scale
        self.processor = AutoProcessor.from_pretrained(
                self.config["model_id"],
                revision=self.config["revision"]
                )

        self.processor.tokenizer.padding_side = "left"

        self.model = AutoModelForImageTextToText.from_pretrained(
                self.config["model_id"],
                revision=self.config["revision"],
                dtype=getattr(torch, self.config["dtype"])
                )
       

        for param in self.model.parameters():
            param.requires_grad = False

        # After the freeze, so the new adapters are the only trainable weights in the backbone; the rest stays frozen bf16.
        self.lora_rank, self.lora_alpha = lora_rank, lora_alpha
        add_lora(self.model.model.text_model, TEXT_LORA, lora_rank, lora_alpha)

        # One flat output per action in the chunk; forward reshapes it to (chunk, actions).
        self.model.lm_head = RobotControlOutputHead(vla_output_dim=self.config["emb_dim"],
                                                    n_actions=num_actions * chunk_size,
                                                    hidden_dim=control_hidden_dim)
        # The HF forward never calls it; our forward runs it on the last hidden state.
        self.model.done_head = DoneHead(vla_output_dim=self.config["emb_dim"], 
                                        hidden_dim=done_hidden_dim)

        # Last, so the text adapters and heads start from the same random weights with or without it.
        self.vision_lora = False
        if vision_lora:
            self._add_vision_lora()

        self.model.to(self.device)

        self.checkpoint_path = "checkpoints/smolvlm2.pth"

        summary(self.model, depth=2) 


    def _add_vision_lora(self):
        """Adapters on the vision encoder and the connector that hands its features to the text model."""
        add_lora(self.model.model.vision_model, VISION_LORA, self.lora_rank, self.lora_alpha)
        add_lora(self.model.model.connector, CONNECTOR_LORA, self.lora_rank, self.lora_alpha)
        # Recompute the encoder's activations in the backward pass: stored, batch 64 in two halves needs over 28 GiB.
        # Same gradients. It only acts in train mode, and from_pretrained returns the model in eval mode.
        self.model.model.vision_model.gradient_checkpointing_enable({"use_reentrant": False})
        self.model.model.vision_model.train()
        self.vision_lora = True


    def save_the_model(self, checkpoint_path=None):
        if checkpoint_path == None:
            checkpoint_path = self.checkpoint_path

        # The frozen backbone comes back from from_pretrained, so only save what trains.
        trainable = {name: param.detach().cpu()
                     for name, param in self.model.named_parameters()
                     if param.requires_grad}

        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
        torch.save({"revision": self.config["revision"], "done_input": DONE_INPUT, "trainable": trainable}, checkpoint_path)
        print(f"Saved model checkpoint at {checkpoint_path}")


    def load_the_model(self, checkpoint_path=None):
        if checkpoint_path == None:
            checkpoint_path = self.checkpoint_path

        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if checkpoint["revision"] != self.config["revision"]:
            raise ValueError(
                f"{checkpoint_path} was trained on revision {checkpoint['revision']}, "
                f"but this model is {self.config['revision']}")
        if checkpoint.get("done_input") != DONE_INPUT:
            raise ValueError(
                f"{checkpoint_path} trained done on {checkpoint.get('done_input', 'the joint-text pass')}, "
                f"but this model feeds it {DONE_INPUT}")

        # The arm's server swaps checkpoints in one model, so vision adapters follow the checkpoint: added when it
        # has them, zeroed (the pretrained encoder) when it doesn't.
        trainable = dict(checkpoint["trainable"])
        in_vision = ("model.vision_model.", "model.connector.")
        if any(name.startswith(in_vision) for name in trainable):
            if not self.vision_lora:
                self._add_vision_lora()
                self.model.to(self.device)
        elif self.vision_lora:
            trainable.update({name: torch.zeros_like(param) for name, param in self.model.named_parameters()
                              if param.requires_grad and name.startswith(in_vision)})

        # strict=False because the frozen params are missing by design.
        result = self.model.load_state_dict(trainable, strict=False)
        if result.unexpected_keys:
            raise ValueError(
                f"{checkpoint_path} has parameters this model does not: "
                f"{result.unexpected_keys}")
        missing = {name for name, param in self.model.named_parameters() if param.requires_grad} & set(result.missing_keys)
        if missing:
            raise ValueError(f"{checkpoint_path} lacks trained parameters: {sorted(missing)}")
        print(f"Successfully loaded weights from {checkpoint_path}")


    def _add_joint_state(self, prompts, joint_pos):
        """Append joint positions as 0-99 integer bins: ~17 tokens, equal resolution per joint."""
        # MartyEnv reports NaN for a joint it can't read (no encoder zero, gripper not homed); a NaN bin is garbage.
        if torch.isnan(joint_pos).any():
            raise ValueError(f"joint_pos has NaN readings: {joint_pos.tolist()}")
        lo, hi = JOINT_MIN.to(joint_pos.device), JOINT_MAX.to(joint_pos.device)
        bins = ((joint_pos - lo) / (hi - lo) * 99).round().clamp(0, 99).int().tolist()
        return [f"{p}. Joints: {' '.join(map(str, b))}" for p, b in zip(prompts, bins)]


    def forward(self, images, prompts, joint_pos, joint_dropout=0.0):
        """Action chunks from image, prompt and joints; done logits from a second pass without the joints.
        joint_dropout is each sample's chance of losing its joint text, for training only."""
        action_prompts = [bare if drop else full for bare, full, drop in
                          zip(prompts, self._add_joint_state(prompts, joint_pos), torch.rand(len(prompts)) < joint_dropout)]
        outputs = self._backbone(images, action_prompts)
        actions = outputs.logits[:, -1, :].float().view(len(prompts), self.chunk_size, self.num_actions)
        # Done never sees the joint text, so it has to read the scene rather than the arm pose (probe 4, run 151).
        features = self._backbone(images, prompts).hidden_states[-1][:, -1, :]
        done = self.model.done_head(scale_grad(features, self.done_grad_scale)).squeeze(-1)
        return actions, done


    def _backbone(self, images, prompts):
        """One pass of the VLM over image + prompt; returns the HF outputs with hidden states."""
        text_batch = []

        for prompt in prompts:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                    ],
                }]
            # Non-empty processor_kwargs stops SmolVLM leaking video kwargs into a warning.
            text = self.processor.apply_chat_template(
                messages, add_generation_prompt=True,
                processor_kwargs={"do_image_splitting": False})
            text_batch.append(text)
        
        image_batch = [[image] for image in images]

        # do_resize=False skips the upscale to 2048. With splitting off, the processor still squares every
        # frame to max_image_size (512): marty's 16:9 frames are stretched, as SmolVLM stretches its own global image.

        inputs = self.processor(text=text_batch, images=image_batch, return_tensors="pt", padding=True, do_image_splitting=False,
                                do_resize=False)
        inputs = inputs.to(self.device, dtype=self.model.dtype)

        # Runs matmuls in bf16 so the fp32 and bf16 layers can mix; gradients still land on fp32 weights.
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16):
            return self.model(**inputs, output_hidden_states=True)


    @torch.no_grad
    def predict(self, images, prompts, joint_pos):
        """Clamped action chunks and the done probability, for running the policy."""
        actions, done = self.forward(images, prompts, joint_pos)
        return torch.clamp(actions, -1, 1), torch.sigmoid(done)



class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update: W x + (alpha/r) B A x, with B starting at zero."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        # fp32 so Adam's small updates aren't rounded away; autocast bridges them to the bf16 base.
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)  # starts as exactly the pretrained layer

    def forward(self, x):
        return self.base(x) + self.up(self.down(x)) * self.scale


def add_lora(module, names, rank, alpha):
    """Adapters on every linear layer in module with one of these names; everything else in it stays frozen."""
    for parent in list(module.modules()):
        for name in names:
            if isinstance(getattr(parent, name, None), nn.Linear):
                setattr(parent, name, LoRALinear(getattr(parent, name), rank, alpha))


class DoneHead(nn.Module):

    def __init__(self, vla_output_dim, hidden_dim=756):
        super().__init__()
        # Same depth and width as RobotControlOutputHead; it deployed more than the 256-wide head (runs 94/96 vs 80/81).
        self.compression_layer = nn.Linear(vla_output_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.compression_layer(x.float()))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.output(x)


class RobotControlOutputHead(nn.Module):
    
    def __init__(self,
                 vla_output_dim,
                 hidden_dim=756,
                 n_actions=6
                 ):
        super().__init__()

        self.compression_layer = nn.Linear(vla_output_dim, hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.output = nn.Linear(hidden_dim, n_actions)

    def forward(self, x):
        x = F.relu(self.compression_layer(x))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.output(x)
        return x




