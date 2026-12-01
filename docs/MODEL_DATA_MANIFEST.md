# Carter v1.0 — Offline Recovery & Deployment Guide

## 1. Prerequisites
- Windows 11 (x64), Python 3.12, NVIDIA RTX 3050 (4 GB VRAM) or CPU fallback
- Verified offline kit containing wheelhouse/, models/, configs/, carter/, scripts/, and SHA256SUMS.txt

## 2. Clean Offline Restore
1. Verify archive integrity against SHA256SUMS.txt using Get-FileHash -Algorithm SHA256.
2. Create a local virtual environment in a non-OneDrive directory (C:\Carter):
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
3. Install all packages offline using module syntax (avoids Windows Smart App Control wrapper blocks):
   python -m pip install --no-index --find-links=./wheelhouse/ -r requirements.txt
   python -m pip install --no-index --find-links=./wheelhouse/ -r requirements-torch.txt
   python -m pip install --no-index --find-links=./wheelhouse/ -r requirements-train.txt

## 3. Startup & Verification
1. Start the loopback inference server (127.0.0.1:8080):
   python .\scripts\local_llm_server.py
2. Train the custom ML model and verify readiness:
   python -m carter --config configs/carter.yaml train-ml
   python -m carter --config configs/carter.yaml check
"@ | Out-File -Encoding utf8 .\docs\RECOVERY_GUIDE.md

git add docs/RECOVERY_GUIDE.md
git commit -m "docs(ops): add offline kit recovery and clean restore guide"
@"
# Carter v1.0 — Model & Dataset Manifest

- Primary LLM: Qwen2.5-1.5B-Instruct (4-bit GGUF & float16 safetensors, Apache-2.0 license)
- Custom ML Model: IsolationForest anomaly detector trained on synthetic 5-feature telemetry (seed=42)
- LoRA Adapter Config: r=8, alpha=16, target_modules=[q_proj, v_proj], seq_len=512 (stored separately in artifacts/adapters/)
- Educational Scratch Model: Decoder-only NumPy Transformer with CharTokenizer (vocab=75, block_size=64, n_embd=64; educational demo only)

- Conversational LoRA Adapter (chatbot_v1): Trained on 1,000 instruction-response pairs (=8, lpha=16, max_seq_length=384, 2 epochs on RTX 3050 CUDA) and merged at server startup.

