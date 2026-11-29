# Carter v1.0 — Known Limitations & Hardware Notes

- Windows Smart App Control (WinError 4551): Blocks unsigned llama.cpp DLLs and binaries; resolved via signed PyTorch + Transformers loopback server on 127.0.0.1:8080.
- VRAM Envelope (4 GB RTX 3050): Context length bounded to 2048 tokens and LoRA sequence length bounded to 512 tokens with batch_size=1.
- Educational Scratch Transformer: Random-init character model is intended strictly for architectural demonstration, not general language generation.
