# Carter Offline & Air-Gap Runbook

1. Install dependencies strictly from ./wheelhouse/ using python -m pip --no-index.
2. Start local PyTorch/Transformers loopback inference server on 127.0.0.1:8080.
3. Run python -m carter --config configs/carter.yaml train-ml to generate the anomaly model.
4. Run python -m carter --config configs/carter.yaml check to verify offline readiness.
5. Disconnect external network interfaces and verify persistence across reboot.
