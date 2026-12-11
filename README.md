# SonicCipher

A dual-layer voice authentication system that combines speaker identification and spoken-phrase recognition, built with digital signal processing (DSP) and machine learning.

![SonicCipher](imgs/SS.jpg)

## Overview

SonicCipher grants access only when two checks both pass: the speaker must be recognised as an authorised person (voice fingerprint), and the spoken phrase must match an authorised password phrase (word fingerprint). Audio is recorded from a microphone, converted into DSP features (STFT, MFCCs, spectrogram and chroma features, each reduced with PCA), and classified by two Support Vector Classifiers (SVC, linear kernel): one trained on speakers and one trained on phrases. A PyQt5 desktop application shows the recorded signal's spectrogram, the per-class probabilities, and the access decision.

## Key features

1. **Voice fingerprinting.** Fourier transform, spectrograms and Mel-frequency cepstral coefficients (MFCCs) are used to extract characteristics of a speaker's voice for speaker identification.

   ![Voice Fingerprinting](imgs/VF.png)

2. **Word fingerprinting.** DSP features are also used to recognise the specific phrase that was spoken, so the system verifies both who is speaking and what is said.

   ![Word Fingerprinting](imgs/WF.png)

3. **Dual-layer authentication.** Access requires a successful speaker match and a successful phrase match.

   ![DLA](imgs/dla.png)

4. **Machine learning model (SVC).** A Support Vector Classifier from the SVM family is trained on users' voice recordings and on password phrases.

5. **Real-time processing.** A 2-second recording is captured, analysed and classified from within the application.

6. **User-friendly interface.** A PyQt5 interface lets the operator choose which speakers and phrases are allowed, record audio, and see the spectrogram and class probabilities.

## Tech stack

- Python 3 (the notebook outputs and bundled bytecode were produced with Python 3.11)
- librosa, NumPy, SciPy for audio and signal processing
- scikit-learn (SVC, PCA; a gradient boosting alternative is defined but not used for the saved models)
- PyQt5 and Matplotlib for the GUI
- PyAudio for microphone capture
- joblib for model persistence

## Repository structure

```
.
├── main.py                 # PyQt5 application entry point
├── main.ui, MainWindow.ui  # Qt Designer interface files
├── helpers.py              # Audio recording and feature extraction
├── prediction.py           # SvcModel and GbcModel wrappers (training / evaluation)
├── ML_Model.ipynb          # Model training and experiments
├── person_model.joblib     # Trained speaker model
├── password_model.joblib   # Trained phrase model
├── record.wav              # Most recent recording
├── assets/                 # Lock / unlock / recording icons
└── imgs/                   # Images used in this README
```

## Installation

```bash
git clone https://github.com/Ziyad-HF/SonicCipher.git
cd SonicCipher
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

PyAudio may require the PortAudio library to be installed on your system.

## Usage

Run the application from the repository root (it loads the `.joblib` models and the `assets/` icons using relative paths):

```bash
python main.py
```

In the window, tick the speakers and phrases that should be granted access, press the record button, and speak. The application records 2 seconds of audio to `record.wav`, plots its spectrogram, and shows the class probabilities. Access is granted only if the predicted speaker and the predicted phrase are both ticked. A speaker is reported as "Others" if the highest speaker probability is below 0.6, and a phrase is reported as "Others" if the highest phrase probability is below 0.8 (thresholds from `main.py`).

To retrain the models, run `ML_Model.ipynb`. It expects two folders, `people/` and `passwords/`, each containing one sub-folder per class (speaker name or phrase) with audio recordings. Training uses an 80/20 train/test split (`prediction.py`).

## Data

The training recordings (`people/` and `passwords/` folders) are not included in this repository. The phrase classes visible in the notebook output are "Grant me access", "Open the door" and "Unlock middle gate", and the speaker classes are Abdallah, Amgad, Amir, Camellia, Omar Mo, Osama and Ziyad.

## Results

Accuracy on the held-out 20% test split, as printed in `ML_Model.ipynb`:

| Model | Accuracy |
|-------|----------|
| Password (phrase) model | 1.0 |
| Person (speaker) model | 1.0 |

These figures come from a small, project-specific recording set and a single split, so they should not be read as general speaker-verification performance.

## Team / credits

- [Ziyad ElFayoumy](https://github.com/Ziyad-HF)
- [Amgad Atef](https://github.com/amg-eng)
- [Mahmoud Mohamed](https://github.com/Mahmoudm007)

## Contact

Ziyad ElFayoumy: [LinkedIn](https://www.linkedin.com/in/ziyad-el-fayoumy)
