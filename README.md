# Mamba-State-Hardening
Official implementation of 'Extending the Effective State Capacity of Mamba via Information Bottleneck Objectives'

This repository contains the official implementation of the research paper: "Extending the Effective State Capacity of Mamba via Information Bottleneck Objectives".

We investigate the limitations of Mamba (State Space Models) in exact-match associative recall over long contexts and propose a Curriculum Learning framework to harden the continuous-time memory state.
🚀 Overview

Mamba's hidden state (ht​) naturally decays, limiting its Effective State Capacity (ESC). We introduce three auxiliary objectives to counter this:

    Token-Distance Reconstruction (Lrec​): Forces archival memory of past tokens xt−k​.

    State-Entropy Regularization (Lrank​): Prevents rank collapse and memory saturation.

    Contrastive Trajectory Loss (Lcont​): Ensures distinct inputs maintain distinguishable states.

🛠 Repository Structure

    Mamba_Submital_Edition.ipynb: The primary research environment containing:

        The Surgery Module: Tools to materialize the internal Mamba recurrence in pure PyTorch.

        The Switchboard: A modular training loop to enable/disable specific objectives for ablation studies.

        The Grand Finale: An evaluation suite that sweeps from 2 to 100 facts across 2048-token contexts.

📈 Methodology: The 3-Phase Curriculum

Our research demonstrates that joint optimization of all objectives from a cold start fails due to inter-objective interference. We succeed via a phased curriculum:

    Phase 1 (Foundation): Lrec​ only to establish basic memory mapping.

    Phase 2 (Hardening): Introduction of Lrank​ and Lcont​ to stabilize the state space.

    Phase 3 (Integration): Final joint training with WikiText-2 to preserve linguistic capabilities.

💻 Usage
Environment Setup

To ensure compatibility with the pure PyTorch recurrence implementation and avoid CUDA kernel mismatches, the following environment block is required:
Python

import sys
sys.modules['mamba_ssm'] = None
sys.modules['causal_conv1d'] = None

import os
os.environ["IF_MAMBA_SSM_NOT_INSTALLED"] = "1"

Running Ablations

The CONFIG switchboard allows for rapid testing of different objective weightings:
Python

CONFIG = {
    "lm_weight": 5.0,
    "l_rec_weight": 0.1,
    "l_rank_weight": 0.1,
    "l_cont_weight": 0.1,
    "save_name": "mamba_130m_balanced.pt"
}

📊 Results

We evaluate models based on Effective State Capacity (ESC)—the maximum number of facts (M) a model can retrieve with ≥50% accuracy over a 2048-token horizon. Our curriculum-trained models exhibit significantly higher ESC than vanilla or jointly-optimized baselines.
