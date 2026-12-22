# Receipt OCR and extraction (Genesis 2.0, Week 1)

Image -> OpenCV cleaning -> deskew -> RapidOCR -> rules -> JSON

## Run (Python 3.12)
    pip install -r requirements.txt
    jupyter notebook main.ipynb

Keep `dataset/` and `labels/` next to the notebook. Predictions are saved in `outputs/`.
Tune rules using the train score only. The labels still need a hand check.
