# Copied Topo-Brain Runtime Files

This folder contains only the Topo-Brain files needed by the web inference backend:

- `src/model.py`
- `src/diffusion.py`
- `configs/train_diffusion.yaml`
- `checkpoint/` for the later `105.pt` checkpoint

Place the checkpoint at:

```text
topobrain_core/checkpoint/105.pt
```

or start the backend with `CHECKPOINT_PATH` pointing to another checkpoint.
