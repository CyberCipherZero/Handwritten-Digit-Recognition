from pathlib import Path
import streamlit as st
import torch
import random
from dataset import load_data
from model import build_model

st.set_page_config(page_title='Handwritten Digit Recognition')
st.title('Handwritten Digit Recognition')
st.write('Select a handwritten digit and let the model recognize it.')


@st.cache_resource
def load_model():
    saved = torch.load(
        Path(__file__).with_name('model.pth'),
        map_location='cpu',
        weights_only=True
    )
    model = build_model(saved['hidden_size'])
    model.load_state_dict(saved['weights'])
    model.eval()
    return model, saved['test_accuracy']


model, test_accuracy = load_model()
_, _, X_test, _, _, y_test = load_data()

st.metric('Model Test Accuracy', f'{test_accuracy:.2%}')

if 'image_number' not in st.session_state:
    st.session_state.image_number = 1

if 'prediction' not in st.session_state:
    st.session_state.prediction = None


def change_image(step):
    st.session_state.image_number = (
        (st.session_state.image_number - 1 + step)
        % len(X_test)
    ) + 1
    st.session_state.prediction = None


def random_image():
    st.session_state.image_number = random.randint(1, len(X_test))
    st.session_state.prediction = None


def reset_prediction():
    st.session_state.prediction = None


st.divider()

col1, col2, col3 = st.columns(3)

col1.button('← Previous', on_click=change_image,
            args=(-1,), use_container_width=True)

col2.button('Random', on_click=random_image,
            use_container_width=True)

col3.button('Next →', on_click=change_image,
            args=(1,), use_container_width=True)

st.number_input(
    'Image Number',
    min_value=1,
    max_value=len(X_test),
    step=1,
    key='image_number',
    on_change=reset_prediction
)

index = st.session_state.image_number - 1
image = X_test[index]

st.caption(f'Image {index + 1} of {len(X_test)}')

left, center, right = st.columns([1, 2, 1])

with center:
    st.image(
        image.reshape(8, 8).numpy(),
        width=280,
        clamp=True
    )

if st.button('Predict Digit', type='primary',
             use_container_width=True):
    with torch.no_grad():
        probabilities = torch.softmax(
            model(image.unsqueeze(0)), dim=1
        )
        confidence, prediction = probabilities.max(dim=1)

    st.session_state.prediction = (
        prediction.item(),
        confidence.item()
    )

if st.session_state.prediction is not None:
    prediction, confidence = st.session_state.prediction
    actual = y_test[index].item()

    st.divider()

    col1, col2, col3 = st.columns(3)
    col1.metric('Predicted Digit', prediction)
    col2.metric('Actual Digit', actual)
    col3.metric('Confidence', f'{confidence:.2%}')

    if prediction == actual:
        st.success('Correct Prediction!')
    else:
        st.error('Incorrect Prediction')