# DiMAC

This repository contains the **action generation version** of DiMAC, a diffusion-based approach for multi-agent coordination in offline reinforcement learning settings.

## ⚠️ Important Notice

**This is a partial release for peer review purposes.**

To protect our intellectual contributions during the review process, we are releasing the **action generation version** of our method. The **trajectory generation version**, which represents a core component of our complete framework, is currently withheld.

**Upon acceptance of our paper, we will release the complete codebase**, including:
- Full trajectory generation module
- Additional environments (SMAC, MAMuJoCo)
- Complete datasets
- Pre-trained models

We appreciate your understanding and patience.

## Supported Environments

Currently, only the **Multi-agent Particle Environment (MPE)** is included in this release:
- `simple_tag` - Predator-prey scenario
- `simple_spread` - Cooperative navigation
- `simple_world` - Complex world with obstacles

## Installation

### Prerequisites
- Python 3.8
- CUDA 11.3 (for GPU support)

### Setup

# Clone the repository
git clone https://github.com/xiangantao/DiMAC.git
cd DiMAC

# Create conda environment
conda create -n dimac python=3.8
conda activate dimac

# Install dependencies
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
pip install numpy scipy scikit-learn pandas matplotlib seaborn
pip install gym==0.12.1 pygame pyglet
pip install pyyaml tqdm einops

# Install MPE environment
cd third_party/multiagent-particle-envs
pip install -e .
cd ../..## Dataset

**Note:** Datasets are not included in this release due to size constraints. Please prepare your own offline datasets or contact us for access.

The expected dataset format should be placed in `diffuser/datasets/data/mpe/`:


## Usage

### Training

Use── ...
└── simple_world/
    └── ... `exp_specs/mpe/` to train the model:

# Train on simple_tag with medium-replay dataset
python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium_replay.yaml -g 0

# Train on simple_tag with medium dataset
python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium.yaml -g 0

# Train on simple_tag with random dataset
python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_random.yaml -g 0### Parallel Training (Multiple Datasets)

To train on multiple datasets simultaneously:

# Create logs directory
mkdir -p logs

# Train on medium dataset (GPU 0)
nohup python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium.yaml -g 0 > logs/tag_medium.log 2>&1 &

# Train on medium-replay dataset (GPU 1)
nohup python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_medium_replay.yaml -g 1 > logs/tag_medium_replay.log 2>&1 &

# Train on random dataset (GPU 2)
nohup python run_scripts/train_cc.py -e exp_specs/mpe/tag/cc_mpe_tag_random.yaml -g 2 > logs/tag_random.log 2>&1 &### Available Configuration Files

## Project Structure

DiMAC/
├── diffuser/
│   ├── datasets/          # Dataset loaders
│   ├── environments/      # Environment wrappers
│   ├── models/            # Diffusion models and backbones
│   └── utils/             # Training utilities
├── run_scripts/           # Training and evaluation scripts
├── exp_specs/             # Experiment configuration files
│   └── mpe/
│       ├── tag/
│       ├── spread/
│       └── world/
├── third_party/
│   └── multiagent-particle-envs/  # MPE environment
└── tests/                 # Unit tests
