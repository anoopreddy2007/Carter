# Carter v1.0 — Final Evaluation & Air-Gap Acceptance Report

## 1. Target Hardware & Runtime Environment
- Host: ASUS TUF A15, Windows 11, NVIDIA RTX 3050 (4 GB VRAM), 16 GB RAM, Python 3.12.10
- Offline Wheelhouse: Installed via python -m pip --no-index from ./wheelhouse/
- Local LLM Runtime: Qwen2.5-1.5B-Instruct (float16 on CUDA) served strictly on 127.0.0.1:8080 via scripts/local_llm_server.py
- Known Platform Limitation: Windows Smart App Control (WinError 4551) blocks unsigned llama.cpp DLLs/EXEs; mitigated via signed PyTorch + Transformers loopback server.

## 2. Verification & Acceptance Summary
- Unit & Regression Suite: 100/100 tests passed (path safety, SQLite memory, 6 MVP tools, bounded agent loop, readiness checks, ML pipeline, LoRA, scratch transformer, CLI).
- Bounded Autonomy & Security: Enforced 5-step limit, canonical workspace boundaries, confirmation on save_note, hostile prompt-injection isolation, and local JSONL/SQLite audit trail.
- Custom ML Pipeline: Trained offline telemetry IsolationForest model (artifacts/models/isolation_forest.joblib) and verified fresh-process inference via predict_anomaly.
- LoRA Workflow (P1): Verified CUDA device detection and separate adapter manifest storage (artifacts/adapters/adapter_config.json, r=8, alpha=16, seq_len=512).
- Scratch Transformer (P2): Verified CharTokenizer + ScratchTransformer forward/generation pass (initial NLL loss: 4.2762, checkpoint saved to artifacts/scratch_transformer_ckpt.npz; educational small model only).
- Integrity & Backup: SHA-256 checksums recorded in SHA256SUMS.txt.
