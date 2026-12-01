
## 4. Conversational LoRA Training & Online REPL
1. Stop local_llm_server.py to free GPU VRAM, then run python .\scripts\train_chatbot_lora.py to train rtifacts/adapters/chatbot_v1/adapter_model.
2. Restart python .\scripts\local_llm_server.py (automatically merges the adapter on CUDA).
3. Launch interactive chat via python -m carter --config configs/carter_online.yaml run (or configs/carter.yaml for air-gapped mode).

