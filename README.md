# Tomato Leaf Disease Detector

A lightweight PyTorch CNN classifier for detecting tomato leaf diseases across all 10 classes in `data/` with a Streamlit web interface.

## Project Files
- `model.py` — `TomatoLeafCNN` architecture and shared OpenCV (`160x160`) preprocessing.
- `scripts/train.py` — Automatic detection of all class folders in `data/`, stratified 80/20 train/test split, model training with early stopping, and held-out test evaluation (accuracy, 10×10 confusion matrix, classification report).
- `app.py` — Streamlit web application for uploading tomato leaf images, predicting disease class & confidence, and displaying held-out test accuracy and the 10×10 confusion matrix.
- `requirements.txt` — Python dependencies.

## Run
```bash
python scripts/train.py
streamlit run app.py
```
