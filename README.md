# Handwritten Digit Recognition

PAI Project 3 uses PyTorch to classify 8×8 handwritten digits, Optuna to tune learning rate and hidden layer size, and MLflow to track experiments and save the final model. A Streamlit app demonstrates predictions on held-out test images.

The dataset contains 1,797 images. The model has one hidden layer with ReLU activation. Five trials are evaluated on validation data before the final model is trained and evaluated on test data.


## Run Requirements First

```sh
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

To view training experiments:

```sh
python -m mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```
Open in your browser:
```sh
http://127.0.0.1:5000/
```
