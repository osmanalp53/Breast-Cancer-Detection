from tkinter import *
from tkinter import filedialog
import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
import h5py
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Dropout
from keras.layers import Flatten
from keras.layers.convolutional import Conv2D
from keras.layers.convolutional import MaxPooling2D
from keras.utils import np_utils
from keras import backend as K
from keras.models import load_model 
from keras.utils.vis_utils import plot_model
import cv2
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report,confusion_matrix

# Modeli yükle
model = load_model('28april.h5')

# Kullanıcıdan görüntü seçip tahmin yapan fonksiyon
def classify_image():
    path = filedialog.askopenfilename(filetypes=(("JPG", ".jpg"), ("All files", "*.*")))
    
    # Kullanıcı iptal tuşuna basarsa işlev sonlanır
    if not path:
        print("Görüntü seçilmedi. Program sonlandırıldı.")
        return False

    img = cv2.imread(path)
    plt.imshow(img)
    plt.show()

    # Görüntü işleme
    test_image = cv2.imread(path)
    test_image = cv2.resize(test_image, (140, 92))
    test_image = test_image.reshape(92, 140, 3)
    test_image = np.array(test_image)
    test_image = test_image.astype('float32')
    test_image /= 255
    test_image = np.expand_dims(test_image, axis=0)

    # Tahmin yap
    pa = model.predict(test_image)
    if model.predict_classes(test_image) == [0]:
        s = "BENIGN with Accuracy: " + str(pa[0][0] * 100) + "%\n"
    else:
        s = "MALIGNANT with Accuracy: " + str(pa[0][1] * 100) + "%\n"

    print(s)
    return True

# Program döngüsü
while True:
    print("Görüntü seçmek için dosya yöneticisi açılacak. Çıkmak için 'İptal' tuşuna basın.")
    if not classify_image():  # Kullanıcı iptal tuşuna basarsa döngü biter
        break

print("Program sonlandırıldı.")
