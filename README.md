# Chess Blunder Prediction

This project uses Deep Learning (CNN) to predict the probability of a human player committing a "blunder" (a serious mistake) in a given chess position.

The model trains on real game data by analyzing the difference in engine evaluation (Stockfish) before and after a move.

## Results

All numbers come from the code in this repository, run on the committed sample in `data/processed/`.

**Data.** 418 positions, each encoded as a 12x8x8 tensor (`X.npy`), with 110 blunder labels (26.3%) and 308 normal moves (`y.npy`). The sample is described below as 10 games. The arrays store no game ids, so the game count was not re-checked.

**Results.**

| Check | ROC-AUC | Source |
|---|---|---|
| CNN scored on its own training positions (`python evaluate.py`, committed `model.pt`) | 0.813 | `evaluate.py` |
| CNN on held-out positions (318 train / 100 test, 5 seeds) | 0.761 (std 0.002) | `holdout_check.py` |
| Logistic regression on the flattened tensor, same split | 0.752 | `holdout_check.py` |
| Constant prediction (class share only) | 0.500 | by definition |

The held-out split puts the last 100 positions (33 blunders) in the test set. The split is placed at a game boundary found from the board changing by 8 or more squares between neighbouring positions, so no game is shared between train and test, if that assumption holds.

**Main findings.**

- The CNN ranks blunders above normal moves better than chance (0.761 held-out), but only by 0.009 over logistic regression (0.752). With 100 test positions from a few games, this gap is within what another split could change.
- `evaluate.py` scores the model on the data it was trained on, so its 0.813 is higher than the held-out result and is not a test score.
- The sample is too small to say how the model behaves on other games, players, or rating levels. The threshold of 150 centipawns was used as given and was not varied. Results on the full Lichess database were not measured.

## ⚠️ Important Data Note

`dataset.py` and `data/raw_pgn/sample.pgn`, mentioned below, are not in this repository at the moment. The committed arrays `data/processed/X.npy` and `y.npy` are what `train.py`, `evaluate.py` and `holdout_check.py` use, so the Results above can be reproduced without Stockfish or a PGN file.

**The original project relies on the massive Lichess Database.**

Since the full PGN database is hundreds of gigabytes and cannot be hosted on GitHub, this repository contains **only a small sample** (`data/raw_pgn/sample.pgn`) consisting of **10 games** for demonstration purposes.

To train the model effectively, you must:
1. Download a full PGN dump from [database.lichess.org](https://database.lichess.org/).
2. Place the file in the `data/raw_pgn/` directory.
3. Update the path in `dataset.py` to point to the full file.

## How It Works

The pipeline consists of three main stages:

### 1. Data Generation (`dataset.py`)
* **Parsing**: Reads games from PGN files.
* **Labeling**: Uses the Stockfish engine to evaluate positions.
    * Calculates the evaluation drop (delta) after a move.
    * If `eval_before - eval_after > 150` (centipawns), the move is labeled as a **Blunder (1)**.
    * Otherwise, it is a normal move (0).
* **Encoding**: Converts the board state into a **12x8x8 Spatial Tensor** (6 piece types × 2 colors) suitable for CNN input.

### 2. Model Architecture (`model.py`)
* **Type**: Convolutional Neural Network (CNN).
* **Layers**:
    * 2x Convolutional layers (Conv2d) to detect spatial patterns on the board.
    * Fully Connected (Linear) layers to process features.
    * **Sigmoid** activation output to represent the probability of a blunder ($P \in [0, 1]$).

### 3. Training & Evaluation
* **Training**: Optimized using Adam and Binary Cross Entropy Loss (`BCELoss`).
* **Evaluation**: Validated using **ROC-AUC** score to measure the model's ability to distinguish between safe moves and potential blunders.

## Installation & Usage

### 1. Prerequisites
Install the required Python packages:
```bash
pip install -r requirements.txt
```
Note: You must have the Stockfish engine installed and accessible in your system path for data generation.

2. Prepare Data
Run the processing script to generate NumPy arrays (X.npy, y.npy) from the PGN file:
```bash
python dataset.py
```
(By default, this processes the 10-game sample)

3. Train Model
Train the neural network:
```bash
python train.py
```
The trained model weights will be saved to model.pt.

4. Evaluate
Check the model's performance (ROC-AUC) on the processed data:
```bash
python evaluate.py
```
This scores the model on the same positions it was trained on. For a held-out check with a logistic regression baseline:
```bash
python holdout_check.py
```
Project Structure

dataset.py: Handles PGN parsing, Stockfish interaction, and board tensor encoding.

model.py: PyTorch CNN architecture definition.

train.py: Training loop and optimization.

evaluate.py: Model inference and metric calculation.

holdout_check.py: Held-out ROC-AUC and logistic regression baseline on the committed sample.

data/: Directory for raw PGNs and processed .npy tensors.






