# DiMAC: Diffusion-based Multi-Agent Coordination

This repository contains the **action generation version** of DiMAC, a diffusion-based approach for multi-agent coordination in offline reinforcement learning settings.

## ⚠️ Important Notice

**This is a partial release for peer review purposes.**

To protect our intellectual contributions during the review process, we are releasing the **action generation version** of our method. The **trajectory generation version**, which represents a core component of our complete framework, is currently withheld.

**Upon acceptance of our paper, we will release the complete codebase**, including:
- Full trajectory generation module
- Additional environments (SMAC)
- Complete datasets
- Pre-trained models

We appreciate your understanding and patience.

## Supported Environments

Currently, only the **Multi-agent Particle Environment (MPE)** is included:
- `simple_tag` - Predator-prey scenario
- `simple_spread` - Cooperative navigation
- `simple_world` - Complex world with obstacles

## Installation

### Create conda environment

```bash
conda create -n dimac python=3.8
conda activate dimac
```

### Install dependencies

```bash
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install numpy scipy scikit-learn pandas matplotlib seaborn
pip install gym==0.12.1 pygame pyglet
pip install pyyaml tqdm einops
```

### Install MPE environment

```bash
cd third_party/multiagent-particle-envs
pip install -e .
cd ../..
```

## Dataset

**Note:** Datasets are not included in this release due to size constraints. Please prepare your own offline datasets or contact us for access.

The expected dataset format should be placed in `diffuser/datasets/data/mpe/`:

```
diffuser/datasets/data/mpe/
├── simple_tag/
│   ├── medium/
│   ├── medium-replay/
│   ├── random/
│   └── expert/
├── simple_spread/
│   └── ...
└── simple_world/
    └── ...
```

## Usage

### Training

Use the configuration files in `exp_specs/mpe/` to train:

```bash
# Train on simple_tag with medium-replay dataset
python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium_replay.yaml -g 0

# Train on simple_tag with medium dataset
python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium.yaml -g 0

# Train on simple_tag with random dataset
python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_random.yaml -g 0
```

### Parallel Training

```bash
mkdir -p logs

# GPU 0
nohup python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium.yaml -g 0 > logs/tag_medium.log 2>&1 &

# GPU 1
nohup python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium_replay.yaml -g 1 > logs/tag_medium_replay.log 2>&1 &

# GPU 2
nohup python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_random.yaml -g 2 > logs/tag_random.log 2>&1 &
```

### Configuration Files

| Environment | Dataset | Config |
|-------------|---------|--------|
| simple_tag | medium | `exp_specs/mpe/tag/cc_mpe_tag_medium.yaml` |
| simple_tag | medium-replay | `exp_specs/mpe/tag/cc_mpe_tag_medium_replay.yaml` |
| simple_tag | random | `exp_specs/mpe/tag/cc_mpe_tag_random.yaml` |
| simple_spread | medium | `exp_specs/mpe/spread/cc_mpe_spread.yaml` |
| simple_world | medium | `exp_specs/mpe/world/cc_mpe_world_medium.yaml` |

## Project Structure

```
DiMAC/
├── diffuser/
│   ├── datasets/       # Dataset loaders
│   ├── environments/   # Environment wrappers
│   ├── models/         # Diffusion models
│   └── utils/          # Training utilities
├── run_scripts/        # Training scripts
├── exp_specs/mpe/      # Config files
│   ├── tag/
│   ├── spread/
│   └── world/
├── third_party/
│   └── multiagent-particle-envs/
└── tests/
```

## License

For academic research only. Commercial use prohibited.

---

**Full implementation will be released upon paper acceptance.**

