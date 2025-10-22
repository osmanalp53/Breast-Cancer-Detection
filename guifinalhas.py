from tkinter import *
from tkinter import filedialog
import tkinter as tk
import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from keras.utils import np_utils
from keras import backend as K
import cv2
import os
from sklearn.model_selection import train_test_split
K.set_image_dim_ordering('tf')

# Model başlangıçta None
model = None
path = "img.png"
window = tk.Tk()
window.title("Graphical Interface")
wd = str(window.winfo_screenwidth() - 260) + "x" + str(window.winfo_screenheight() - 200)
window.geometry(wd)

# Model parametreleri
numepochs = 5
batchsize = 128
folder_path = './data/'
images = []
labels = []
class_label = 0

# Klasör ve görüntü kontrol fonksiyonu
def load_images_from_folder(folder, class_label):
    # Klasör yolunu oluştur
    folder = os.path.join(folder_path, folder)
    # Klasörün varlığını kontrol et
    if not os.path.exists(folder):
        raise FileNotFoundError(f"Folder '{folder}' not found. Please ensure the directory exists and contains valid images.")
    
    for filename in os.listdir(folder):
        img_path = os.path.join(folder, filename)
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, (140, 92))
            img = img.reshape(92, 140, 3)
            images.append(img)
            labels.append(class_label)
    class_label += 1
    return class_label

# Model tanımı
def larger_model():
    model = Sequential()
    model.add(Conv2D(32, (3, 3), padding="same", input_shape=(92, 140, 3), activation='relu'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
    model.add(MaxPooling2D(pool_size=(2, 2)))
    model.add(Dropout(0.5))
    model.add(Flatten())
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(2, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Klasörlerden veriyi yükleme
try:
    class_label = load_images_from_folder('benign', class_label)
    class_label = load_images_from_folder('malignant', class_label)
except FileNotFoundError as e:
    print(e)
    exit()

Data = np.asarray(images)
Labels = np.asarray(labels)

X_train, X_test, y_train, y_test = train_test_split(Data, Labels, test_size=0.2, random_state=2)

# Normalize ve one-hot encode
X_train = X_train / 255
X_test = X_test / 255
y_train = np_utils.to_categorical(y_train)
y_test = np_utils.to_categorical(y_test)

# Eğitim ve model fonksiyonları
def training(X_train, y_train, X_test, y_test):
    global hist
    model = larger_model()
    hist = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=numepochs, batch_size=batchsize)
    model.summary()
    scores = model.evaluate(X_test, y_test, verbose=1, batch_size=batchsize)
    model.save('28april.h5')
    print(f"Model Accuracy: {scores[1]*100:.2f}%")
    return model

def graphh():
    train_loss = hist.history['loss']
    val_loss = hist.history['val_loss']
    train_acc = hist.history['acc']
    val_acc = hist.history['val_acc']
    xc = range(numepochs)

    plt.figure(1, figsize=(10, 5))
    plt.subplot(121)
    plt.plot(xc, train_loss)
    plt.plot(xc, val_loss)
    plt.xlabel('num of Epochs')
    plt.ylabel('loss')
    plt.title('train_loss vs val_loss')
    plt.grid(True)
    plt.legend(['train', 'val'])
    plt.style.use(['classic'])

    plt.subplot(122)
    plt.plot(xc, train_acc)
    plt.plot(xc, val_acc)
    plt.xlabel('num of Epochs')
    plt.ylabel('accuracy')
    plt.title('train_acc vs val_acc')
    plt.grid(True)
    plt.legend(['train', 'val'], loc=4)
    plt.style.use(['classic'])
    plt.show()

def test_test(model):
    test_image = X_test[0:1]
    pa = model.predict(test_image)
    predicted_class = np.argmax(pa, axis=-1)
    if predicted_class == [0]:
        return f"BENIGN with Accuracy: {pa[0][0]*100:.2f}%"
    else:
        return f"MALIGNANT with Accuracy: {pa[0][1]*100:.2f}%"

def test_random(model, path):
    test_image = cv2.imread(path)
    test_image = cv2.resize(test_image, (140, 92))
    test_image = test_image.astype('float32') / 255
    test_image = np.expand_dims(test_image, axis=0)
    pa = model.predict(test_image)
    predicted_class = np.argmax(pa, axis=-1)
    if predicted_class == [0]:
        return f"BENIGN with Accuracy: {pa[0][0]*100:.2f}%"
    else:
        return f"MALIGNANT with Accuracy: {pa[0][1]*100:.2f}%"

# GUI Buton İşlevleri
def b_training():
    global model
    model = training(X_train, y_train, X_test, y_test)

def b_test_test():
    greetings = test_test(model)
    greetings_disp = tk.Text(master=window, height=1, width=45, fg="midnight blue")
    greetings_disp.grid(column=0, row=6)
    greetings_disp.insert(tk.END, greetings)

def b_random_test():
    path = filedialog.askopenfilename(filetypes=(("JPG", ".jpg"), ("All files", "*.*")))
    greetings = test_random(model, path)
    greetings_disp = tk.Text(master=window, height=1, width=45, fg="midnight blue")
    greetings_disp.grid(column=0, row=12)
    greetings_disp.insert(tk.END, greetings)
    img = cv2.imread(path)
    plt.imshow(img)
    plt.show()

# GUI Elemanları
labelfont = ('Arial', 40, 'bold')
label1 = tk.Label(text="   Breast Cancer Detection using Deep Learning     ", anchor='n', font=labelfont, fg="midnight blue", bg="mint cream")
label1.grid(column=0, row=0)

button1 = tk.Button(text="Start Training", command=b_training, bg="powder blue")
button1.grid(column=0, row=2)

button2 = tk.Button(text="Test an Image from Dataset", command=b_test_test, bg="powder blue")
button2.grid(column=0, row=5)

button4 = tk.Button(text="Select an Image for Testing", command=b_random_test, bg="powder blue")
button4.grid(column=0, row=11)

button5 = tk.Button(text="See Loss and Accuracy plots", command=graphh, bg="powder blue")
button5.grid(column=0, row=13)

window.mainloop()
