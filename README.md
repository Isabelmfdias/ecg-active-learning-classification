# ECG Classification Using Active Learning

A comparative study of active and passive learning approaches for multi-class ECG classification using Convolutional Neural Networks (CNNs).

## Project Overview

This project was developed as part of the Artificial Intelligence course during the Master's degree in Biomedical Engineering at the University of Coimbra in 2024.

The main objective was to investigate how active learning could improve ECG classification by selectively incorporating informative samples into the training dataset.

The project builds upon the original DeepECG implementation, adapting its CNN architecture and extending it with an uncertainty-based active learning strategy.

## Dataset

The dataset was obtained from the 2017 PhysioNet/Computing in Cardiology Challenge and consists of single-lead ECG recordings classified into four categories:

- Normal sinus rhythm
- Atrial fibrillation
- Other rhythms
- Noisy recordings

[Access the original dataset](https://physionet.org/content/challenge-2017/1.0.0/)

## Methodology

### Passive Learning
- Training on a fixed set of 50 labeled samples
- ECG preprocessing and normalization
- CNN architecture adaptation
- Focal loss and class weighting
- Batch normalization, dropout and L2 regularization
- Training over 70 epochs

### Active Learning
- Initial training set of 50 labeled samples
- Entropy-based uncertainty estimation
- Selection of 20 informative samples per acquisition step
- Iterative expansion of the labeled dataset
- Seven iterations with 50 training epochs each

Both approaches were evaluated using training and validation accuracy and loss.

## Technologies

- Python
- TensorFlow and Keras
- NumPy
- Pandas
- SciPy
- Scikit-learn
- Matplotlib
- Google Colab

## Results

The active learning approach demonstrated improvements in training accuracy and loss across iterations. However, validation performance remained variable, highlighting challenges related to class imbalance, overfitting and model generalization.

The complete methodology, experimental results, graphs and discussion are available in the project report.

[Read the full project report](docs/Report.pdf)

## Repository Structure

- `src/` — Original active and passive learning implementations.
- `notebooks/` — Original active learning Google Colab notebook.
- `docs/` — Final project report.
- `requirements.txt` — Project dependencies.

## Execution

The original implementations were developed and executed using Google Colab.

To run the project:

1. Download the dataset from PhysioNet.
2. Install the dependencies listed in `requirements.txt`.
3. Configure the dataset and script paths according to your Google Drive directory.
4. Execute the corresponding Python script.

The original academic code has been preserved. The exact dependency versions used during the original experiments are not specified.
The original passive learning notebook is no longer available. However, the complete passive learning implementation is preserved in `src/CNN_ECG_PL.py`, and the original experimental results are documented in the project report.

## Authors

- Isabel Dias
- Maria Fidalgo
- Mariana Morais

## References

- [DeepECG — Original implementation](https://github.com/ismorphism/DeepECG)
- [Pyakillya et al. (2017) — Deep Learning for ECG Classification](https://doi.org/10.1088/1742-6596/913/1/012004)
- [PhysioNet/Computing in Cardiology Challenge 2017](https://physionet.org/content/challenge-2017/1.0.0/)
- The original DeepECG implementation is distributed under the MIT License. The original copyright and license notice are preserved in `LICENSE-DeepECG`.

## Disclaimer

This project was developed for academic and educational purposes and is not intended for clinical or diagnostic use.
