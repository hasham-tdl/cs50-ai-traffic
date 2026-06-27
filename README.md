# Traffic — CNN Traffic Sign Classifier

**Train a convolutional neural network to classify 43 categories of German traffic signs from the GTSRB dataset, reaching high test accuracy on 30×30 pixel images.**

## The Problem

Autonomous vehicles and driver assistance systems need to identify traffic signs reliably from camera images. The German Traffic Sign Recognition Benchmark (GTSRB) has 43 categories including speed limits, stop signs, yield, and warnings — with real-world variation in lighting, angle, and distance.

## What It Does

Loads all GTSRB images from a directory tree (one subfolder per category), resizes each to 30×30 pixels, trains a CNN for 10 epochs on 60% of the data, and evaluates on the remaining 40%.

**Model architecture:**
```
Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
Conv2D(64, 3×3, ReLU) → MaxPool(2×2)
Conv2D(128, 3×3, ReLU) → MaxPool(2×2)
Flatten → Dropout(0.5) → Dense(1024, ReLU) → Dense(43, Softmax)
```

Compiled with Adam optimizer and categorical cross-entropy loss. Optionally saves the trained model to `.h5`.

## My Role

Solo — implemented `load_data` (image loading + resizing with OpenCV) and `get_model` (CNN architecture design and compilation).

## Tech Stack

`Python` · `TensorFlow / Keras` · `OpenCV` · `NumPy` · `scikit-learn`

## The Hard Part

Architecture selection: the number and size of Conv layers, pooling strategy, and regularization significantly affect accuracy on this dataset. The three-block structure (32→64→128 filters) progressively learns low-level edges, then shapes, then sign-specific patterns at increasing abstraction. The 0.5 Dropout before the dense layer was critical — without it, the model memorized training examples and test accuracy dropped significantly.

Running without the GTSRB data directory is a common setup issue — the dataset must be downloaded separately and placed in a `gtsrb/` folder.

## How to Run

```bash
# Download GTSRB dataset and extract to gtsrb/
pip install -r requirements.txt
python traffic.py gtsrb
python traffic.py gtsrb model.h5    # also save the model
```

## What I Learned

Dropout's effect is stark and fast to observe — training without it shows high training accuracy alongside noticeably lower test accuracy within the first few epochs. Three convolutional blocks outperformed two on this dataset, but four didn't improve results — suggesting the 30×30 resolution limits how much spatial hierarchy is extractable before pooling reduces spatial dimensions to near-zero.

---

*CS50 AI with Python — Week 5: Neural Networks*
