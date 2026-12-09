
# Performance Weighted Ensemble for Deep Reinforcement Learning in Stock Trading

**Author:** Adam Gomez  
**University:** California State Polytechnic University, Pomona  
**Department:** Electrical and Computer Engineering  
**Course:** ECE 4990.01 - Introduction to Deep Learning  
**Semester:** Fall 2026

## Project Overview

The purpose of this project is to investigate a modification to the ensemble trading architecture provided by FinRL. Instead of selecting a single reinforcement learning agent based on its validation performance, the Performance Weighted Ensemble (PWE) combines the trading decisions of five trained agents.

The five reinforcement learning algorithms used are:

- Advantage Actor-Critic (A2C)
- Proximal Policy Optimization (PPO)
- Deep Deterministic Policy Gradient (DDPG)
- Soft Actor-Critic (SAC)
- Twin Delayed Deep Deterministic Policy Gradient (TD3)

The ensemble weights are calculated using a softmax function applied to the validation Sharpe ratios of the individual agents. A temperature parameter controls the distribution of the weights.

## Experimental Objectives

- Investigate performance based action weighting.
- Compare PWE against winner takes all and equal weight ensemble strategies.
- Evaluate performance across two financial datasets.
- Investigate the effect of ensemble temperature.
- Measure neural network parameter changes during training.
- Verify saved model evaluation reproducibility.
- Check historical technical indicator consistency.

## Datasets

Two financial datasets were used:

- 30 individual stocks
- 9 sector exchange-traded funds (ETFs)

Historical financial data was obtained through Yahoo Finance using the FinRL data downloader.

| Partition | Start Date | End Date |
|---|---|---|
| Training | 2010-01-04 | 2021-09-30 |
| Validation | 2021-10-01 | 2021-12-31 |
| Testing | 2022-01-03 | 2023-01-03 |

The combined datasets contain 127,647 asset day observations.

The exact asset symbols, technical indicators, and experimental settings are recorded in `PWE_Project/experiment_config.json`.

Data source: https://finance.yahoo.com/

Historical data can be retrieved and processed through the notebook. Redistribution and use of market data remain subject to the original provider's terms.

## Experimental Configuration

| Parameter | Value |
|---|---|
| Random seed | 42 |
| Initial capital | $1,000,000 |
| Transaction cost | 0.1% |
| Maximum shares per action | 100 |
| Requested training timesteps | 4096 per agent |
| Hidden layers | 64, 64 |
| Primary temperature | 0.10 |
| Temperature values | 0.05, 0.10, 0.25, 0.50 |

All experiments were conducted using CPU computation.

## Main Experimental Results

| Dataset | Strategy | Return (%) | Annualized Sharpe Ratio | Maximum Drawdown (%) |
|---|---|---:|---:|---:|
| Stocks | Winner Takes All | -7.2615 | -0.2532 | -19.8520 |
| Stocks | Equal Weight | -12.2281 | -0.4126 | -19.3694 |
| Stocks | PWE | -12.5826 | -0.4247 | -20.2219 |
| ETFs | Winner Takes All | -5.2960 | -0.2219 | -17.4994 |
| ETFs | Equal Weight | 3.9821 | 0.3842 | -10.1444 |
| ETFs | PWE | 1.1041 | 0.1605 | -9.0394 |

PWE did not outperform the baseline strategies on the individual stock dataset. However, on the ETF dataset, PWE reduced annualized volatility by approximately 43.74% and maximum drawdown magnitude by approximately 48.34% compared with winner takes all.

The results indicate that performance based weighting can provide benefits under certain financial conditions but does not consistently improve trading performance.

## Repository Structure

- Jupyter notebook: Experimental implementation and recorded outputs.
- PWE_Project/Dow30: Individual stock experiment.
- PWE_Project/SectorETF: Sector ETF experiment.
- PWE_Project/Final_Results: Combined results and experimental graphs.
- PWE_Project/experiment_config.json: Experimental configuration and recorded software versions.
- PWE_Project/network_weight_summary.csv: Neural network parameter analysis.
- PWE_Project/all_neural_weight_changes.csv: Individual parameter tensor measurements.
- PWE_Project/reproducibility_summary.csv: Saved model evaluation verification.
- PWE_Project/feature_leakage_audit.csv: Historical feature consistency measurements.
- requirements.txt: Recorded dependencies.

## Running the Experiment

### 1. Download the repository

Clone the repository using Git or select Code > Download ZIP on GitHub.

Extract the repository and open a terminal inside its root directory.

### 2. Create a Python environment

The original experiments used Python 3.10.22 in an Anaconda environment.

Using Anaconda:

    conda create -n pwe python=3.10
    conda activate pwe

### 3. Install dependencies

    python -m pip install -r requirements.txt

The recorded software versions are also available in experiment_config.json. Additional platform-specific dependencies may be required by FinRL.

### 4. Open JupyterLab

    jupyter lab

Open the experimental notebook from the repository root.

The notebook must remain outside the PWE_Project folder because the implementation uses PWE_Project as a relative output directory.

### 5. Execute the PWE experiment

Run the notebook setup, historical data retrieval, and preprocessing sections.

If dependencies have already been installed, skip the original package installation cell.

The PWE experimental implementation begins with the code cell titled:

    Prepare a controlled experiment

Continue executing the experimental cells in order through:

    Save the reproducibility information

These cells perform model training, validation, ensemble testing, temperature analysis, parameter analysis, reproducibility verification, and feature consistency checks.

The later cells contain the original FinRL rolling ensemble tutorial and are not required to reproduce the primary results reported in the final paper.

Running the experiments again may overwrite existing saved models and results. Keep a separate copy of the original experimental files.

## Limitations

The experiments use a single random seed, a limited training budget, and one historical testing period. The implemented winner takes all baseline is a fixed period adaptation of the original FinRL rolling ensemble.

The results do not establish superiority over current state of the art methods. Additional training runs, historical periods, adaptive weighting methods, and baseline comparisons are necessary for stronger conclusions.

## References and Attribution

This project builds upon the original FinRL framework and its stock trading ensemble tutorial.

- FinRL: https://github.com/AI4Finance-Foundation/FinRL
- FinRL Tutorials: https://github.com/AI4Finance-Foundation/FinRL-Tutorials
- Stable-Baselines3: https://github.com/DLR-RM/stable-baselines3
- Yang et al., Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy, 2020.
- Liu et al., FinRL-Meta: Market Environments and Benchmarks for Data-Driven Financial Reinforcement Learning, 2022.
- Wang et al., FinRL Contests: Data-Driven Financial Reinforcement Learning Agents for Stock and Crypto Trading, 2025.

Original framework and tutorial attribution are retained in the experimental notebook. Existing third-party components remain subject to their respective licenses.

This repository is intended for academic research and educational purposes.
