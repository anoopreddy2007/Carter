"""Offline LoRA Fine-Tuning Workflow for Conversational Chatbot Polish."""
from __future__ import annotations
import json, time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from carter.utils.logging import get_logger

logger = get_logger("finetuning.lora")

@dataclass
class LoRAConfig:
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: ["q_proj", "v_proj"])
    learning_rate: float = 2e-4
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_seq_length: int = 384
    epochs: int = 2
    use_cpu: bool = False

def prepare_instruction_dataset(raw_examples: list[dict[str, str]], output_path: Path | str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    valid_count = 0
    with open(path, "w", encoding="utf-8") as f:
        for ex in raw_examples:
            inst = ex.get("instruction", "").strip()
            resp = ex.get("response", "").strip()
            if inst and resp:
                f.write(json.dumps({"instruction": inst, "response": resp}, ensure_ascii=False) + "\n")
                valid_count += 1
    logger.info("Saved %d valid instruction examples to %s", valid_count, path)
    return path

def run_lora_training(base_model_path: Path | str, dataset_path: Path | str, output_dir: Path | str = "artifacts/adapters/chatbot_v1", config: Optional[LoRAConfig] = None) -> dict[str, Any]:
    cfg = config or LoRAConfig()
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_p = Path(base_model_path)
    data_p = Path(dataset_path)
    if not base_p.exists():
        raise FileNotFoundError(f"Base model not found at: {base_p}")
    if not data_p.exists():
        raise FileNotFoundError(f"Dataset not found at: {data_p}")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig as PeftLoraConfig, TaskType, get_peft_model
    start_time = time.monotonic()
    use_cuda = torch.cuda.is_available() and not cfg.use_cpu
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(str(base_p), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(base_p), torch_dtype=dtype, local_files_only=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    peft_cfg = PeftLoraConfig(task_type=TaskType.CAUSAL_LM, r=cfg.r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout, target_modules=cfg.target_modules)
    model = get_peft_model(model, peft_cfg)
    model.to(device)
    model.train()
    examples = []
    with open(data_p, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            messages = [
                {"role": "system", "content": "You are Carter, a sharp, helpful, and articulate AI assistant. Give clear, accurate, well-structured answers without filler."},
                {"role": "user", "content": row["instruction"]},
                {"role": "assistant", "content": row["response"]},
            ]
            formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            encoded = tokenizer(formatted, truncation=True, max_length=cfg.max_seq_length, return_tensors="pt")
            examples.append(encoded["input_ids"])
    if not examples:
        raise ValueError("Dataset is empty.")
    print(f"Loaded {len(examples)} tokenized training samples on {device.upper()}...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    optimizer.zero_grad()
    total_loss = 0.0
    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        for idx, input_ids in enumerate(examples):
            input_ids = input_ids.to(device)
            outputs = model(input_ids=input_ids, labels=input_ids)
            loss = outputs.loss / cfg.gradient_accumulation_steps
            loss.backward()
            epoch_loss += outputs.loss.item()
            if (idx + 1) % cfg.gradient_accumulation_steps == 0 or (idx + 1) == len(examples):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
            if (idx + 1) % 100 == 0 or (idx + 1) == len(examples):
                running_avg = epoch_loss / (idx + 1)
                print(f"Epoch {epoch + 1}/{cfg.epochs} | Sample {idx + 1}/{len(examples)} | Running Loss: {running_avg:.4f}")
        total_loss = epoch_loss / len(examples)
    adapter_dir = out / "adapter_model"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    duration = time.monotonic() - start_time
    metadata = {"status": "success", "device": device, "base_model": str(base_p), "adapter_path": str(adapter_dir), "examples_trained": len(examples), "epochs": cfg.epochs, "final_avg_loss": round(total_loss, 4), "duration_seconds": round(duration, 2)}
    with open(out / "adapter_config.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    if use_cuda:
        torch.cuda.empty_cache()
    return metadata
