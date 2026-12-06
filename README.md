# Satellite Image Classification with CNN

A convolutional neural network (CNN) for classifying satellite images into four categories: cloudy, desert, green area, and water.

Developed for Laboratory Activity 6 of CSci 141 – Intelligent Systems. This project covers dataset preparation, duplicate screening, CNN training, hyperparameter experiments, and evaluation on unseen images.

## Dataset

[Satellite Image Classification](https://www.kaggle.com/datasets/mahmoudreda55/satellite-image-classification) by Mahmoud Reda on Kaggle.

The original dataset contains 5,631 images. After removing 39 exact duplicates, 5,592 images remained. No corrupt images were detected. Images were converted to RGB, resized to 128 × 128 pixels, and split separately by class using an approximately 80/10/10 ratio.

| Class | Training | Validation | Testing | Total |
| --- | ---: | ---: | ---: | ---: |
| Cloudy | 1,200 | 150 | 150 | 1,500 |
| Desert | 874 | 109 | 109 | 1,092 |
| Green area | 1,200 | 150 | 150 | 1,500 |
| Water | 1,200 | 150 | 150 | 1,500 |
| **Total** | **4,474** | **559** | **559** | **5,592** |

Perceptual-hash and color screening flagged 671 potentially similar cross-split pairs. SSIM was used to rank these candidates for review. No further images were removed; similarity alone does not establish duplication. The exact duplicate check passed.

## Model

The model was adapted from the instructor's sample CNN using Keras with the PyTorch backend.

- Input: 128 × 128 RGB images
- Three convolutional blocks: 32, 64, and 128 filters, with ReLU and max pooling
- Dense layer: 128 neurons, batch normalization, ReLU, and dropout
- Output: four classes with softmax activation
- Optimizer: Adam
- Loss: categorical cross-entropy
- Maximum epochs: 155
- Early stopping: patience of 10 epochs, monitoring validation loss
- Checkpointing: save the best model by validation loss
- Total parameters: 3,305,668

## Experiment Results

Each experiment changes only one hyperparameter relative to the baseline.

| Experiment | Learning rate | Batch size | Dropout | Best epoch | Validation loss | Validation accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0.001 | 32 | 0.50 | 38 | 0.090578 | 96.24% |
| **Learning rate** | **0.0005** | **32** | **0.50** | **29** | **0.060493** | **98.03%** |
| Batch size | 0.001 | 64 | 0.50 | 18 | 0.149997 | 92.84% |
| Dropout | 0.001 | 32 | 0.25 | 17 | 0.150917 | 95.17% |

The learning-rate experiment had the lowest validation loss and was selected for final testing.

**Final test accuracy: 97.67% (546 out of 559 images)**  
Test loss: 0.074226

![Training and validation accuracy for the selected model](results/learning_rate/accuracy.png)

![Training and validation loss for the selected model](results/learning_rate/loss.png)

These results apply to the held-out split of this dataset and do not establish performance on satellite images from entirely new locations or sensors.

## Project Files

| File or folder | Description |
| --- | --- |
| `prepare_dataset.py` | Preprocesses images, removes exact duplicates, and creates the dataset splits |
| `check_similar.py` | Screens potentially similar images across splits |
| `ssim_check.py` | Ranks similarity candidates using SSIM and generates review sheets |
| `satellite_cnn.py` | Trains the four configurations and tests the selected checkpoint |
| `preprocessing_results/` | Saved image counts, manifests, and duplicate-screening records |
| `results/` | Saved training logs, learning curves, model summaries, and final evaluation |

## Setup and Reproduction

The original experiments used Python 3.11.9, Keras 3.16.0, PyTorch 2.7.1 with CUDA 11.8, and an NVIDIA GeForce RTX 4060. The training script currently requires a CUDA-enabled NVIDIA GPU.

Create and activate a virtual environment (Windows CMD):

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install keras==3.16.0 pillow numpy matplotlib scikit-image
```

Download the dataset from Kaggle and place the original ZIP file in the project root as `archive.zip`. Keep the original directory structure inside the ZIP.

The scripts protect existing outputs from accidental overwriting. To reproduce the experiments, move or rename any existing `dataset/`, `preprocessing_results/`, and `results/` folders outside the repository first. Keep the original results and checkpoints as a backup.

Run the preprocessing and similarity checks:

```cmd
python prepare_dataset.py
python check_similar.py
python ssim_check.py
```

Train each configuration separately:

```cmd
python satellite_cnn.py baseline
python satellite_cnn.py learning_rate
python satellite_cnn.py batch_size
python satellite_cnn.py dropout
```

Evaluate the best saved checkpoint on the test set:

```cmd
python satellite_cnn.py test
```

Raw and processed datasets, virtual environments, and trained model checkpoints are excluded from version control. The saved logs, metrics, and graphs document the original experiments. Retraining is needed to recreate the excluded checkpoints.
