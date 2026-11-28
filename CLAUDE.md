# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

This repo is a fork of **LeWorldModel (LeWM)** (Maes et al., arXiv:2603.19312), a JEPA world model trained end-to-end from pixels. It is being reused for an École polytechnique research project, **"Reading the Residual of a World Model"**, which treats the world model's outputs as an anomaly-detection problem:

- **Baseline (surprise score):** the prediction residual `e_t = z_t - ẑ_t`, where `z_t = f_θ(o_t)` is the encoded frame and `ẑ_t` is the predictor's output from the previous context.
- **Objective 1:** design a score `φ_t = φ(z_{t-4}, …, z_t) ∈ ℝ+` that beats `|e|` on the loss `Σ(φ̄_t − A_t)²` (with `φ̄` normalised to [0,1] and `A_t ∈ {0,1}` the injected-anomaly label).
- **Objective 2:** with typed labels `A_t ∈ {0,1,2,3}` (none / teleport / colour change / random rotation …), cluster in a multi-indicator φ-space vs e-space and compare using clustering metrics.
- **Objective 3:** compare φ-space visually against ground-truth environment state.
- Candidate signals from the subject: (1) raw surprise `z_t − ẑ_t`; (2) **path geometry**: does `z_t` continue the path traced by `z_{t-k:t-1}` (no predictor, no action); (3) **static distance** of `z_t` to the training latents (standard OOD baseline, expected to miss teleports).
- Working environment: **PushT**, with a **pretrained, frozen** LeWM. No training is needed for the research. Anomalies are injected mid-episode in the simulator, and physics continues from there.

The upstream code (`train.py`, `eval.py`, `jepa.py`, `module.py`, `utils.py`) is the LeWM release. The research code lives in `src/wm_anomaly/` (installed through a `.pth` file; see `pyproject.toml`): `model.py` (frozen LeWM loading, encoding, residuals; remaps the checkpoint ViT keys to the installed transformers layout), `data.py` (expert h5 + action scaler), `anomalies.py` (teleport / colour / rotation / occluder), `rollout.py` (window generation, expert replay or CEM), `pipeline.py` (cached eval set in `~/.stable_worldmodel/anomaly_eval/`), `scores.py` / `geophys.py` / `evaluation.py` / `viz.py`. Experiments are in `notebooks/baseline.ipynb` and `notebooks/geophys_naive.ipynb`. Note: in the Claude Code sandbox, Python processes cannot write inside the repo folder (only `~/.stable_worldmodel` and the scratchpad), so generated files go there.

## Environment & commands

Windows machine, single GPU (RTX 4060 Laptop). Python 3.10 venv in `.venv/` (installed via `uv pip install stable-worldmodel[train,env]`). Use the venv interpreter directly: `.venv/Scripts/python.exe`.

There are no tests, linter, or build step in this repo.

```bash
# Train (Hydra; config root config/train, default config lewm.yaml)
python train.py data=pusht            # also: data=tworoom | dmc | ogb
python train.py data=pusht trainer.max_epochs=1 wandb.enabled=False   # Hydra overrides

# Planning eval (config root config/eval; pick env via --config-name)
python eval.py --config-name=pusht.yaml policy=<checkpoint>   # policy=random by default
```

- Data and checkpoints live under `$STABLEWM_HOME` (default `~/.stable_worldmodel/`, with `checkpoints/` and `datasets/` subfolders; the PushT expert data is the single file `datasets/pusht_expert_train.h5`). `train.py` also honours `LOCAL_DATASET_DIR` for the dataset cache.
- `eval.py` sets `MUJOCO_GL=egl` at import. That is irrelevant for PushT (pymunk/pygame) but will break MuJoCo envs on Windows.
- `eval.py` hard-codes `.to("cuda")`, and the CEM solver config uses `device: cuda`.

## Architecture

The heavy lifting is in two external libraries installed in `.venv/Lib/site-packages/`:
- `stable_worldmodel` (`swm`): environments (`swm/PushT-v1`, …), `World` (vectorised env + policy loop), datasets, solvers (CEM/Adam), checkpoint save/load.
- `stable_pretraining` (`spt`): Lightning wrapper (`spt.Module`, `spt.Manager`), ViT backbone (`spt.backbone.utils.vit_hf`), data transforms. Importing it registers the `${eval:...}` OmegaConf resolver used in data configs.

Read their source there when you need env or loader internals.

### Model (`jepa.py`, `module.py`)
- `JEPA.encode(info)`: `info["pixels"]` of shape `(B, T, C, H, W)` goes through the ViT-tiny encoder (patch 14, 224px). The CLS token then goes through `projector` (an MLP with **BatchNorm1d**) to give `info["emb"]` of shape `(B, T, 192)`. If `info` has `"action"`, the `Embedder` also produces `info["act_emb"]`.
- `JEPA.predict(emb, act_emb)`: `ARPredictor` is a causal transformer with AdaLN-zero action conditioning, followed by `pred_proj`. **The output at position i predicts the embedding at i+1.** The learned positional embedding has `num_frames = history_size = 3` rows, so the context must be ≤ 3 steps.
- `JEPA.rollout` / `get_cost` / `criterion`: used only for MPC planning (autoregressive imagination plus the last-step MSE to the goal embedding).
- `module.SIGReg`: the Gaussian regulariser used in the training loss. It is not needed at inference.

### Training objective (`train.py::lejepa_forward`)
The model sees windows of `num_steps = history_size + num_preds = 4` frames. The loss is `MSE(predict(emb[:, :3], act_emb[:, :3]), emb[:, 1:4]) + 0.09 · SIGReg(emb)`. This is exactly the residual `e_t` the project uses as its baseline.

### Preprocessing invariants (must be reproduced when computing z_t / ẑ_t on new rollouts)
- Pixels: ImageNet mean/std normalisation, resized to 224 (`utils.get_img_preprocessor` in training, `eval.img_transform` in eval).
- **Frameskip = 5**: one model step = 5 env steps. Actions are the 5 consecutive 2-D env actions concatenated, so `action_encoder.input_dim = 10` for PushT (set dynamically in `train.py`).
- Non-pixel columns (`action`, `proprio`, `state`) are **z-score normalised with dataset statistics**: `utils.get_column_normalizer` in training, `sklearn StandardScaler` in `eval.py`.
- Call `model.eval()` before encoding (BatchNorm in the projector and dropout in the predictor).

### Checkpoints
- `train.py` saves through `SaveCkptCallback` to `$STABLEWM_HOME/checkpoints/<output_model_name>/weights_epoch_N.pt` plus a `config.json` (the Hydra model config).
- `eval.py` loads with `swm.wm.utils.load_pretrained(name)`. `name` is resolved relative to `$STABLEWM_HOME/checkpoints/` and can be:
  - a `.pt` file;
  - a folder holding **exactly one** `.pt` and a `config.json`;
  - a HF repo id such as `quentinll/lewm-pusht`.

  The model is rebuilt with `hydra.utils.instantiate(config)`.
- The README's `_object.ckpt` / `AutoCostModel` / `pusht/lewm` instructions describe the older loading path and are stale with respect to the current `eval.py`.

### Configs
- `config/train/lewm.yaml` holds the global hyperparameters (`embed_dim=192`, `history_size=3`, `num_preds=1`, bf16, AdamW 5e-5). It composes `data/*`, `model/lewm.yaml` (pure `_target_` instantiation of `jepa.JEPA` and `module.*`) and `launcher/local.yaml` (WandB off by default).
- `config/train/data/pusht.yaml` points to `pusht_expert_train.lance` (LanceDB). The other data configs and `eval.py` (`swm.data.HDF5Dataset`, `dataset_name: pusht_expert_train`) still use HDF5.
- `config/eval/<env>.yaml` holds the `World` settings, `plan_config` (horizon 5, `action_block` 5 = frameskip), the solver (`solver/cem.yaml` or `adam.yaml`) and the dataset replay setup. Episodes start from expert-dataset states via the `callables` `_set_state` / `_set_goal_state`.

### PushT hooks relevant to anomaly injection (`stable_worldmodel/envs/pusht/env.py`)
- `_set_state(state)`: `state = [agent_x, agent_y, block_x, block_y, block_angle, (vel_x, vel_y)]`. Calling it mid-episode gives a **teleport** (positions) or a **random rotation** (`block_angle`), after which physics continues.
- `variation_space`: per-entity `color`, `scale`, `shape`, `angle`, `start_position`, plus `background.color`, `goal.color` and `rendering.render_goal`. Changing colours gives the **unfamiliar-frame** anomalies (unseen colour). Occluders would have to be added at render time (`_render_frame`).
