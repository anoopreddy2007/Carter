"""
Offline OpenAI-compatible loopback inference server (127.0.0.1:8080)
using PyTorch + Transformers + PEFT LoRA (signed binaries, air-gap safe).
"""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_DIR = "models/llm/qwen2.5-1.5b-instruct-hf"
ADAPTER_DIR = Path("artifacts/adapters/chatbot_v1/adapter_model")

print(f"Loading local model from {MODEL_DIR} onto CUDA (float16)...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.float16,
    device_map="cuda",
    local_files_only=True,
)

if ADAPTER_DIR.exists():
    print(f"Attaching LoRA adapter from {ADAPTER_DIR}...")
    model = PeftModel.from_pretrained(model, str(ADAPTER_DIR), local_files_only=True)
    model = model.merge_and_unload()
    print("LoRA adapter merged into inference weights.")

model.eval()
print("Model loaded on RTX 3050. Listening on http://127.0.0.1:8080 ...")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return

        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        messages = body.get("messages", [])
        max_tokens = int(body.get("max_tokens", 512))
        temperature = float(body.get("temperature", 0.35))
        top_p = float(body.get("top_p", 0.9))

        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                repetition_penalty=1.08,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated_ids = out[0][inputs["input_ids"].shape[1]:]
        reply = tokenizer.decode(generated_ids, skip_special_tokens=True)

        resp = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
