# Digit Classifier

Streamlit app for predicting handwritten digits with the included CNN model.

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Use **Draw on screen** to write a digit directly in the browser, or **Upload image** to predict from a PNG/JPG/JPEG handwritten digit.

## Train

The project already includes `cnn_digit_classifier.h5`. To retrain it from MNIST:

```powershell
python train_model.py
```
