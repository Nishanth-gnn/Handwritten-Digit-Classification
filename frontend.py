# -*- coding: utf-8 -*-
"""
Created on Tue Aug  5 11:25:52 2025
@author: Sunita
"""

import numpy as np
import pickle
import streamlit as st
import cv2

model = pickle.load(open('C:/Users/Sunita/Downloads/mnist_ann.sav', 'rb'))

def predict_digit(input_path):
    input_image = cv2.imread(input_path)

    if input_image is None:
        return None, "Could not load image."

    img_rgb = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
    grayscale = cv2.cvtColor(input_image, cv2.COLOR_BGR2GRAY)

    if grayscale.mean() > 127:
        grayscale = 255 - grayscale

    input_image_resize = cv2.resize(grayscale, (28, 28))
    input_image_resize = input_image_resize / 255.0

    image_reshaped = np.reshape(input_image_resize, [1, 28, 28])
    image_reshaped = np.expand_dims(image_reshaped, -1)

    input_prediction = model.predict(image_reshaped)
    input_pred_label = int(np.argmax(input_prediction))

    return img_rgb, input_pred_label

def main():
    st.title("Handwritten Digit Recognition")

    path = st.text_input("Enter the full path of the image:")

    if path:
        image, result = predict_digit(path)

        if image is None:
            st.error(result)
        else:
            st.image(image, caption="Uploaded Image", use_column_width=True)
            st.success(f"The Handwritten Digit is recognised as **{result}**")

if __name__ == '__main__':
    main()
