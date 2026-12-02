# Nightshift

Nightshift is a local, cinematic diabetes classification demo using Kader Nawaz’s saved logistic regression model. It is intended for education and cannot provide a diagnosis.

## Run on Windows

Open PowerShell in this folder. With Python 3.12 installed, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:5000 in your browser. Choose **Enter hospital**, **Load sample case**, then **Run prediction**. Press Ctrl+C in the server terminal to stop it.

`index.html` includes the HTML, CSS, and JavaScript. Opening it directly previews the design. Run Flask to enable predictions. Keep it in the same folder as `app.py`, `Diabetes Prediction.pkl`, and `hospital.webp`.

## Model integration

The supplied classifier was serialized with scikit-learn 1.6.1. The notebook’s fitted scaler was absent, so the Flask app reconstructs its MinMax bounds from the notebook’s saved statistics and transformed rows. Five example rows matched the notebook’s displayed precision. The form accepts measurements within those training bounds. Class 1 is the positive class defined by the model. The accompanying score is the classifier’s uncalibrated class-1 output.

The server listens on the local loopback address and does not persist intake values. Only load pickle files from a trusted source.
