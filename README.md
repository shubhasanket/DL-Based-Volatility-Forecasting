# Deep-Learning-Based-Volatility-Forecasting

## Overview

This repository contains a complete deep learning pipeline for forecasting next-day realized volatility on the **Oxford–Man Realized Volatility** dataset, jointly developed by **Shubha Sanket Samantaray** and **Ruben Cardoso** at ENS Paris-Saclay.

The notebook takes engineered daily features - lagged realized-volatility estimators (`rv5`, `rv10`, bipower variation `bv`, median realized variance `medrv`, realized semivariance `rsv`), daily and overnight log returns, and trade-count features - and forecasts the next-day log realized volatility for each of the equity-index instruments in the dataset.

A central design choice is that the pipeline is **symbol-aware**: rolling input windows are constructed independently per symbol, the train / validation / test split is enforced chronologically (70 / 15 / 15) within each symbol, and feature normalization statistics are fit only on the training partition. A single deep model is then trained jointly across all symbols, allowing it to learn shared structure across instruments without leaking information across them.

## Models

Six neural architectures are compared, alongside two classical econometric baselines.

**Classical baselines (fit per symbol):**
- HAR-RV - heterogeneous autoregressive model on daily / weekly / monthly realized volatility averages
- GARCH(1,1) - generalized autoregressive conditional heteroskedasticity

**Naive deep models (pooled across symbols):**
- Windowed MLP
- LSTM

**TCN-based architectures inspired by *DeepVol* (Moreno-Pino & Zohren, 2022):**
- `TCNVol` - stacked dilated causal convolutions
- `GatedTCNVol` - gated activations (tanh ⊙ sigmoid) replacing ReLU
- `TCNVolAttPool` - causal-convolution TCN with temporal attention pooling instead of last-step readout
- `ConvGRUAttVol` - hybrid causal Conv1d → GRU → attention pooling

## Evaluation

Models are evaluated with three metrics, each computed per symbol and then averaged:

- **MSE** on log-volatility
- **QLIKE** - the standard heteroskedastic loss used in the volatility-forecasting literature
- **Directional accuracy** - fraction of days the predicted volatility moves in the correct direction

## Key Findings

- HAR-RV remains the strongest model overall on both MSE and QLIKE - but it is fit per symbol.
- TCN-based architectures substantially outperform the MLP and LSTM baselines, and `GatedTCNVol` surpasses symbol-specific GARCH(1,1).
- A single deep model trained jointly across instruments can therefore rival symbol-specific parametric baselines for next-day volatility forecasting.
- Attention pooling provides only marginal gains over plain causal convolutions; architectural inductive bias (causal convolutions, gating) matters more than raw capacity.

## Running

The notebook is written for Google Colab and reads the Oxford-Man CSV from Google Drive. To run locally, replace the Colab mount cell with a direct path to your local copy of the data. A GPU is recommended for the TCN training loops.

## Dataset

Oxford-Man Institute Realized Volatility Library, retrieved via:

- https://github.com/onnokleen/mfGARCH/tree/v0.1.9/data-raw
- Direct download: https://github.com/onnokleen/mfGARCH/raw/v0.1.9/data-raw/OxfordManRealizedVolatilityIndices.zip
