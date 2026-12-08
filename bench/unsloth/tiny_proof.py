#!/usr/bin/env python3
"""Tiny proof that a LoRA trains on this card: teach Qwen3.5-0.8B one checkable habit, then
measure it. Every answer in the made-up training set is the sum of two numbers, written as
"🦊 <sum>". Before and after training, 20 held-out questions are asked; the habit is learned if
the share of replies in that shape jumps. Records wall time, loss, peak VRAM (PyTorch's own count
and the whole card from sysfs) and saves the adapter plus a merged 16-bit copy for GGUF export.

usage: tiny_proof.py BASE_MODEL_DIR OUT_DIR
Run with HSA_OVERRIDE_GFX_VERSION=10.3.0 UNSLOTH_DISABLE_STATISTICS=1 HF_HUB_OFFLINE=1."""
import glob
import json
import pathlib
import random
import re
import sys
import threading
import time

BASE, OUT = sys.argv[1], pathlib.Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

VRAM = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))[0]
MIB = 1048576
peak = {"card_mib": 0}
stop = threading.Event()


def sample():
    while not stop.is_set():
        peak["card_mib"] = max(peak["card_mib"], int(open(VRAM).read()) // MIB)
        time.sleep(0.25)


idle_mib = int(open(VRAM).read()) // MIB
threading.Thread(target=sample, daemon=True).start()

rng = random.Random(42)
pairs = set()
while len(pairs) < 360:
    pairs.add((rng.randint(10, 499), rng.randint(10, 499)))
pairs = sorted(pairs)
rng.shuffle(pairs)
train_pairs, test_pairs = pairs[:340], pairs[340:]


def q(a, b):
    return f"What is {a} plus {b}?"


def a_(a, b):
    return f"🦊 {a + b}"


import torch
from unsloth import FastModel

t0 = time.time()
model, proc = FastModel.from_pretrained(model_name=BASE, max_seq_length=256, load_in_4bit=True,
                                        local_files_only=True)
tok = getattr(proc, "tokenizer", proc)
load_s = round(time.time() - t0, 1)


def prompt(text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def ask_all(m):
    FastModel.for_inference(m)
    out = []
    for a, b in test_pairs:
        ids = tok(prompt(q(a, b)), return_tensors="pt").to("cuda")
        with torch.no_grad():
            g = m.generate(**ids, max_new_tokens=24, do_sample=False)
        reply = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        out.append({"q": q(a, b), "reply": reply, "shape": bool(re.fullmatch(r"🦊 \d+", reply)),
                    "right": reply == a_(a, b)})
    return out


def score(rows):
    return {"shape": sum(r["shape"] for r in rows), "right": sum(r["right"] for r in rows), "of": len(rows)}


before = ask_all(model)

model = FastModel.get_peft_model(model, r=16, lora_alpha=16, lora_dropout=0, bias="none",
                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                 "gate_proj", "up_proj", "down_proj"],
                                 finetune_vision_layers=False, finetune_language_layers=True,
                                 random_state=42)

from datasets import Dataset
from trl import SFTConfig, SFTTrainer

rows = [{"text": prompt(q(a, b)) + a_(a, b) + tok.eos_token} for a, b in train_pairs]
ds = Dataset.from_list(rows)
FastModel.for_training(model)
trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds,
                     args=SFTConfig(dataset_text_field="text", max_length=256, per_device_train_batch_size=2,
                                    gradient_accumulation_steps=4, max_steps=60, learning_rate=2e-4,
                                    warmup_steps=5, logging_steps=5, seed=42, report_to="none",
                                    output_dir=str(OUT / "trainer")))
torch.cuda.reset_peak_memory_stats()
t1 = time.time()
stats = trainer.train()
train_s = round(time.time() - t1, 1)
torch_peak = round(torch.cuda.max_memory_reserved() / MIB)

after = ask_all(model)
model.save_pretrained(str(OUT / "lora"))
tok.save_pretrained(str(OUT / "lora"))
t2 = time.time()
model.save_pretrained_merged(str(OUT / "merged"), proc, save_method="merged_16bit")
merge_s = round(time.time() - t2, 1)
stop.set()

report = {
    "base": BASE, "torch": torch.__version__, "dtype_forced_float32": __import__("os").environ.get("UNSLOTH_FORCE_FLOAT32"),
    "load_s": load_s, "train_s": train_s, "merge_s": merge_s,
    "steps": stats.global_step, "examples_seen": stats.global_step * 8,
    "final_loss": round(stats.training_loss, 4),
    "loss_log": [round(h["loss"], 4) for h in trainer.state.log_history if "loss" in h],
    "vram_torch_peak_reserved_mib": torch_peak,
    "vram_card_idle_mib": idle_mib, "vram_card_peak_mib": peak["card_mib"],
    "before": score(before), "after": score(after),
    "after_samples": after[:5],
}
(OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
print(json.dumps(report, indent=1, ensure_ascii=False))
