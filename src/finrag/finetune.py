import glob
import json
import math
import os
import random
import re
import shutil
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

# What the model writes: everything between this opening and the end-of-turn mark
TURN = re.compile(r"<\|im_start\|>assistant\n<think>\n\n</think>\n\n(.*?<\|im_end\|>)", re.DOTALL)

def load_examples(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def encode(example, tokenizer):
    """Turn one example into token numbers, and mark which tokens the model should learn to write."""
    text = tokenizer.apply_chat_template(example["messages"], tools=example["tools"],
                                         tokenize=False, enable_thinking=False)
    turns = [m.span(1) for m in TURN.finditer(text)]
    assert len(turns) == len(example["learn"]), "found a different number of model turns"
    wanted = [span for span, learn in zip(turns, example["learn"]) if learn]
    coded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    learn = [any(start <= a and b <= end for start, end in wanted) and b > a
             for a, b in coded["offset_mapping"]]
    return {"input_ids": coded["input_ids"], "learn": learn}

def loss_on_model_turns(model, item):
    """How badly does the model predict its own turns? Questions and passages are read, not graded."""
    ids = torch.tensor([item["input_ids"]], device=model.device)
    places = [i for i, learn in enumerate(item["learn"]) if learn]
    before = torch.tensor([i - 1 for i in places], device=model.device)   # token i is predicted at i - 1
    newer_gpu = model.dtype == torch.bfloat16        # the free T4 works in float32 instead
    with torch.autocast(model.device.type, dtype=torch.bfloat16, enabled=newer_gpu):
        logits = model(input_ids=ids, logits_to_keep=before, use_cache=False).logits[0]
    return torch.nn.functional.cross_entropy(logits.float(), ids[0, places])

def merge(base_folder, adapter_folder, out_folder):
    """Add the LoRA changes to the original weights: new = old + B x A x (alpha / r)."""
    os.makedirs(out_folder, exist_ok=True)
    with open(f"{adapter_folder}/adapter_config.json", encoding="utf-8") as f:
        config = json.load(f)
    scale = config["lora_alpha"] / config["r"]
    parts = {}
    with safe_open(f"{adapter_folder}/adapter_model.safetensors", "pt") as f:
        for name in f.keys():
            layer, _, side = name.partition(".lora_")          # side is "A.weight" or "B.weight"
            layer = re.search(r"layers\.\d+\..+", layer).group()
            parts.setdefault(layer, {})[side[0]] = f.get_tensor(name).float()

    changed = set()
    for path in sorted(glob.glob(f"{base_folder}/*")):
        if not path.endswith(".safetensors"):
            if os.path.isfile(path):
                shutil.copy(path, out_folder)
            continue
        with safe_open(path, "pt") as f:
            tensors = {name: f.get_tensor(name) for name in f.keys()}
        for name, weight in tensors.items():
            layer = name.removeprefix("model.language_model.").removesuffix(".weight")
            if name.startswith("model.language_model.") and layer in parts:
                change = parts[layer]["B"] @ parts[layer]["A"] * scale
                tensors[name] = (weight.float() + change).to(weight.dtype)
                changed.add(layer)
        save_file(tensors, f"{out_folder}/{os.path.basename(path)}", metadata={"format": "pt"})
        del tensors
    missing = set(parts) - changed
    assert not missing, f"these changes found no matching weights: {sorted(missing)[:3]}"
    print(f"Merged {len(changed)} layers")

def average_loss(model, items):
    """The loss on examples kept out of training. Lower is better."""
    model.eval()
    with torch.no_grad():
        losses = [loss_on_model_turns(model, item).item() for item in items]
    model.train()
    return sum(losses) / len(losses)

def train(model, items, check_items, save_to, epochs=1, batch=4, learning_rate=2e-4):
    """Nudge the LoRA weights after every few examples. Saves as it goes, and carries on if restarted."""
    weights = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(weights.values(), lr=learning_rate, weight_decay=0.01)
    order = []
    for epoch in range(epochs):
        order += random.Random(epoch).sample(range(len(items)), len(items))
    steps = len(order) // batch
    first = 0
    if os.path.exists(save_to):
        saved = torch.load(save_to, map_location="cpu")
        for name, p in weights.items():
            p.data.copy_(saved["weights"][name])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["step"]
        print(f"Carrying on from step {first} of {steps}")
    else:
        print(f"Loss on unseen examples before training: {average_loss(model, check_items):.3f}", flush=True)

    model.train()
    start, recent = time.time(), []
    for step in range(first, steps):
        warm = min(1, (step + 1) / 5)                                      # start gently
        slow = 0.5 * (1 + math.cos(math.pi * step / steps))                # finish gently
        for group in optimizer.param_groups:
            group["lr"] = learning_rate * warm * max(slow, 0.05)
        for i in order[step * batch:(step + 1) * batch]:
            loss = loss_on_model_turns(model, items[i])
            assert torch.isfinite(loss), "the loss is not a number, stop and tell Claude"
            (loss / batch).backward()
            recent.append(loss.item())
        torch.nn.utils.clip_grad_norm_(weights.values(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        done = step + 1
        if done == first + 2 or done % 5 == 0:
            left = (time.time() - start) / (done - first) * (steps - done) / 60
            print(f"step {done} of {steps} | loss {sum(recent) / len(recent):.3f} | about {left:.0f} minutes left", flush=True)
            recent = []
        if done % 15 == 0 or done == steps:
            torch.save({"step": done, "optimizer": optimizer.state_dict(),
                        "weights": {name: p.detach().cpu() for name, p in weights.items()}}, save_to + ".part")
            os.replace(save_to + ".part", save_to)
    print(f"Loss on unseen examples after training: {average_loss(model, check_items):.3f}")
