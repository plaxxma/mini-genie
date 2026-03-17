# Mini-Genie: Generative Interactive Environments

PyTorch Lightning implementation of a Genie-style world model pipeline for Procgen environments.

This repository includes:

- Video tokenizer (VQ-based spatiotemporal compression)
- Latent action + dynamics world model (MaskGIT-style rollout)
- Optional world-model agent training
- Inference and dynamics video generation scripts

## Overview

Mini-Genie learns controllable environment dynamics from video and supports multi-stage training:

1. Data generation from Procgen episodes
2. Video tokenizer training
3. Latent action + dynamics (world model) training
4. Optional agent training in learned latent world
5. Inference and qualitative evaluation

Core code lives in the `genie/` package, and each stage is exposed with runnable top-level scripts.

## Key Features

- End-to-end trainable Genie-style pipeline
- LightningCLI-based training scripts for reproducibility
- YAML-driven configs under `config/`
- Built-in test suite for modules in `test/`
- Utility scripts for parallel data generation and training logs

## Reference

Based on:

Genie: Generative Interactive Environments (Bruce et al., 2024)

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- Linux environment recommended for training scripts

### Setup

```bash
git clone https://github.com/plaxxma/mini-genie.git
cd mini-genie

python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e .
pip install -r requirements.txt
```

### Data generation dependencies

For Procgen data sampling:

```bash
chmod +x install_data_deps.sh
./install_data_deps.sh
```

## Project Structure

```text
mini-genie/
├── agent.py                  # Agent training entry (LightningCLI)
├── genie.py                  # World model training entry (LightningCLI)
├── tokenizer.py              # Video tokenizer training entry (LightningCLI)
├── sample.py                 # Procgen video dataset generation
├── inference_main.py         # Inference pipeline (agent vs GT action rollout)
├── test_dynamics.py          # Manual-action dynamics video generation
├── train_with_log.sh         # Tokenizer training with crash diagnostics
├── parallel_generate.sh      # Parallel Procgen data generation (tmux)
├── config/
│   ├── tokenize.yaml         # Tokenizer training config
│   ├── action.yaml           # World model training config
│   ├── agent.yaml            # Agent training config
│   ├── inference.yaml        # Inference config
│   └── test_dynamics.yaml    # Dynamics test config
├── genie/
│   ├── tokenizer.py
│   ├── action.py
│   ├── dynamics.py
│   ├── genie.py
│   ├── inference.py
│   ├── dataset.py
│   └── module/               # Attention, quantization, discriminator, etc.
├── data/                     # Generated Procgen videos
├── log/                      # Lightning logs and checkpoints
└── test/                     # Unit tests
```

## Training and Inference Pipeline

### 1. Generate Procgen data

Example: CoinRun train split (paper-like setting)

```bash
python sample.py \
    --env_name CoinRun \
    --num_envs 10000 \
    --timeout 1000 \
    --root /teamspace/lightning_storage/mini-genie/data \
    --split train \
    --fps 15 \
    --resize 64 \
    --distribution_mode hard \
    --use_random_seeds \
    --seed_range 10000
```

Validation split example:

```bash
python sample.py \
    --env_name CoinRun \
    --num_envs 100 \
    --timeout 1000 \
    --root /teamspace/lightning_storage/mini-genie/data \
    --split val \
    --fps 15 \
    --resize 64 \
    --distribution_mode hard \
    --use_random_seeds \
    --seed_range 10000 \
    --random_seed 999
```

Optional parallel generation with tmux:

```bash
chmod +x parallel_generate.sh
./parallel_generate.sh
```

### 2. Train tokenizer

```bash
python tokenizer.py fit --config config/tokenize.yaml
```

Or override selected config values from CLI:

```bash
python tokenizer.py fit \
    --config config/tokenize.yaml \
    --data.root /teamspace/lightning_storage/mini-genie/data \
    --data.env_name CoinRun
```

### 3. Train world model (latent action + dynamics)

Before training, ensure `model.tokenizer_checkpoint` in `config/action.yaml` points to a valid tokenizer checkpoint.

```bash
python genie.py fit --config config/action.yaml
```

### 4. Train agent (optional)

Before training, update checkpoint paths in `config/agent.yaml`:

- `model.tokenizer_ckpt`
- `model.world_ckpt`

Then run:

```bash
python agent.py fit --config config/agent.yaml
```

### 5. Run inference

Before inference, update `config/inference.yaml` checkpoint paths.

```bash
python inference_main.py --config config/inference.yaml
```

You can also override video/input output path:

```bash
python inference_main.py \
    --config config/inference.yaml \
    --video data/Ninja/val/0000.mp4 \
    --output inference_output.mp4
```

### 6. Test dynamics with manual actions

```bash
python test_dynamics.py --config config/test_dynamics.yaml
```

## Logging and Checkpoints

- TensorBoard logs are written under `log/`
- Checkpoints are saved by Lightning `ModelCheckpoint` callbacks configured in YAML files
- `train_with_log.sh` runs tokenizer training with crash diagnostics in `training_logs/`

Example:

```bash
bash train_with_log.sh
```

## Testing

Run all tests:

```bash
python -m pytest test/
```

Run a specific test file:

```bash
python -m pytest test/test_tokenizer.py
```

## Known Notes

- Most config files include absolute paths; update them for your environment before running.
- Agent training currently expects either:
    - A combined world checkpoint (`world_ckpt`), or
    - Separate latent action and dynamics checkpoints.
- For best performance, use GPU with mixed precision as configured in YAML.

## License

This project is for educational and research purposes. Please also check third-party license terms (PyTorch, Lightning, Procgen, Gym, OpenCV).

## Model Architecture

### Video Tokenizer

The video tokenizer compresses video frames into discrete latent representations using a spatiotemporal autoencoder:

**Encoder:**
- Spatiotemporal downsampling via 3D convolutions (factor: 4x spatial, 1x temporal)
- Multi-head spatial-temporal attention layers for capturing long-range dependencies
- Projects input (B, T, C, H, W) to latent space (B, T, D, H', W')

**Quantization:**
- Lookup-free quantization (LFQ) instead of traditional VQ-VAE
- Binary encoding without explicit codebook lookup
- Entropy and diversity regularization for better code utilization
- Supports multiple codebook groups for richer representations

**Decoder:**
- Inverse spatiotemporal upsampling (depth-to-space operations)
- Reconstructs original resolution: (B, T, D, H', W') → (B, T, C, H, W)
- Mirrors encoder architecture with transposed operations

**Loss Functions:**
```python
L_total = L_recon + λ_adv * L_adv + λ_commit * L_commit + λ_entropy * L_entropy
```
- Reconstruction loss (L1 + perceptual)
- Adversarial loss from multi-scale discriminator
- Commitment loss for quantization stability
- Entropy loss for codebook diversity

### Latent Action Model

Infers discrete latent actions from consecutive frame observations:

**Action Inference:**
- Takes two consecutive latent frames: z_t and z_{t+1}
- Encodes the difference through residual blocks
- Quantizes into discrete action codes via LFQ
- Action space: 2^{d_codebook} possible discrete actions

**Architecture:**
```python
# Encoding pipeline
latent_diff = z_{t+1} - z_t  # Compute latent difference
action_hidden = encoder(latent_diff)  # Process through residual blocks
action_code = quantize(action_hidden)  # LFQ quantization
```

**Training:**
- Self-supervised learning from video sequences
- Reconstructs frame transitions to verify action consistency
- Independent codebook from video tokenizer

### Dynamics Model

Predicts future latent states using MaskGIT-based masked prediction:

**Core Mechanism:**
- Input: Current latent state z_t + action code a_t
- Output: Next latent state z_{t+1}
- Uses bidirectional transformer with masking strategy

**MaskGIT Sampling:**
1. Start with fully masked target tokens
2. Predict all positions in parallel
3. Unmask highest-confidence predictions
4. Repeat for T iterations (typically 8-25 steps)
5. Gradually refine predictions from coarse to fine

**Masking Strategy:**
```python
# During training: random masking
mask_ratio = cosine_schedule(training_step)
masked_tokens = random_mask(z_{t+1}, ratio=mask_ratio)

# During inference: iterative unmasking
for step in range(T):
    probs = model(masked_tokens, z_t, a_t)
    confident_tokens = top_k(probs, k=unmask_count)
    masked_tokens[confident_tokens] = predicted_values
```

**Attention Mechanism:**
- Non-causal (bidirectional) attention over spatial positions
- Causal attention over temporal dimension
- Combines current state, action embeddings, and masked future

**Loss Function:**
```python
L_dynamics = CrossEntropy(predicted_tokens, target_tokens, mask=mask)
```
- Only computes loss on masked positions
- Encourages model to predict based on context

## Technical Implementation Details

### Spatiotemporal Convolution

The core building block uses 3D convolutions for joint spatial-temporal processing:

```python
# Spacetime downsampling
conv3d = nn.Conv3d(
    in_channels=3,
    out_channels=512,
    kernel_size=(3, 3, 3),  # (time, height, width)
    stride=(1, 4, 4),        # Downsample 4x spatially
    padding=(1, 1, 1)
)
```

### Lookup-Free Quantization (LFQ)

Unlike VQ-VAE, LFQ eliminates the codebook lookup operation:

**Quantization Process:**
1. Project continuous features to D-dimensional binary codes
2. Apply sign function: `codes = sign(features)`
3. Convert binary codes to integers for discrete representation
4. No gradient-blocking "stop-gradient" needed

**Advantages:**
- Simpler optimization (no codebook collapse)
- Better gradient flow
- Implicit diversity through entropy regularization
- Scales to larger codebook sizes

### Training Strategy

**Stage 1: Video Tokenizer**
- Train encoder-decoder with reconstruction + adversarial losses
- Use mixed precision for memory efficiency
- Discriminator provides perceptual quality signal
- Typically requires 30-50 epochs on game footage

**Stage 2: Action Model + Dynamics**
- Freeze tokenizer weights (set `requires_grad=False`)
- Train action encoder and dynamics transformer jointly
- Action model learns to infer latent actions from transitions
- Dynamics learns to predict next state given (state, action)

**Stage 3: Agent (Optional)**
- Train policy network in learned world model
- Imagination rollouts using dynamics model
- Reinforcement learning in latent space
- Can be trained without real environment interaction

### Data Processing

**Video Preprocessing:**
```python
# Normalization to [-1, 1]
frames = (frames / 127.5) - 1.0

# Temporal windowing
sequences = sliding_window(frames, window_size=16, stride=1)
```

**Action Encoding:**
- Actions inferred from consecutive frames
- No ground-truth action labels required
- Self-supervised learning from visual observations

### Key Hyperparameters

**Tokenizer:**
- `d_codebook=10`: 1024 discrete codes (2^10)
- `n_embd=512`: Hidden dimension
- `lfq_commit_weight=0.25`: Balances reconstruction vs quantization
- `lfq_entropy_weight=0.1`: Encourages code diversity

**Dynamics:**
- `embed_dim=512`: Transformer hidden size
- `maskgit_steps=25`: Iterative refinement steps
- `temperature=1.0`: Sampling temperature for stochasticity

**Training:**
- Learning rate: 1e-4 with AdamW optimizer
- Batch size: 4-8 depending on GPU memory
- Mixed precision (FP16) for efficiency
- Gradient clipping: 1.0 for stability

## Configuration

Training configurations are located in the `config/` directory:

- `tokenize.yaml`: Video tokenizer hyperparameters
- `action.yaml`: Action model and dynamics hyperparameters
- `agent.yaml`: RL agent hyperparameters

Key configuration options:

```yaml
trainer:
  accelerator: gpu
  devices: 1
  precision: 16-mixed
  max_epochs: 40

model:
  d_codebook: 10          # Codebook size (2^10 = 1024)
  n_codebook: 1           # Number of codebooks
  optimizer:
    class_path: torch.optim.AdamW
    init_args:
      lr: 1e-4
```

## Training Pipeline

The recommended training pipeline:

1. **Generate data** from Procgen environments (train and validation splits)
2. **Train video tokenizer** until reconstruction quality is satisfactory
3. **Train action model** using the frozen tokenizer
4. **Optional**: Train RL agent in the learned world model

Monitor training with TensorBoard:

```bash
tensorboard --logdir log/
```

## Checkpoints

Training checkpoints are saved in the `log/` directory:

```
log/
├── genie-tokenizer/
│   └── version_X/
│       └── checkpoints/
│           └── best-epoch=X-step=X.ckpt
├── genie-action/
│   └── version_X/
│       └── checkpoints/
│           └── best-epoch=X-step=X.ckpt
└── genie-agent/
    └── version_X/
        └── checkpoints/
            └── agent-epoch=X.ckpt
```

## Performance Considerations

- Use mixed precision training (`precision: 16-mixed`) for memory efficiency
- Adjust batch size based on GPU memory
- Use multiple workers for data loading (`num_workers: 4`)
- Enable gradient checkpointing for large models if needed
- Monitor GPU utilization and adjust hyperparameters accordingly

## Troubleshooting

**Out of memory errors:**
- Reduce batch size
- Reduce number of frames per video
- Use smaller model dimensions
- Enable gradient checkpointing

**Poor reconstruction quality:**
- Train tokenizer longer
- Adjust discriminator loss weight
- Increase model capacity
- Check data quality and normalization

**Unstable training:**
- Reduce learning rate
- Adjust gradient clipping
- Check loss weights and regularization
- Ensure proper data normalization

## License

See the [LICENSE](mini-genie/LICENSE) file for details.

## Citation

If you use this code in your research, please cite the original Genie paper:

```bibtex
@article{bruce2024genie,
  title={Genie: Generative Interactive Environments},
  author={Bruce, Jake and Dennis, Michael and Edwards, Ashley and Parker-Holder, Jack and Shi, Yuge and Hughes, Edward and Lai, Matthew and Mavalankar, Aditi and Steigerwald, Richie and Apps, Chris and others},
  journal={arXiv preprint},
  year={2024}
}
```

## Acknowledgments

This implementation builds upon the concepts introduced in the Genie paper and uses PyTorch Lightning for training infrastructure. The codebase is designed for research and educational purposes.
