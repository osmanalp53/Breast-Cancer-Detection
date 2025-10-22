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

# Parameters
numepochs = 500
batchsize = 128
folder_path = './data/'
images = []
labels = []
class_label = 0

def load_images_from_folder(folder, class_label):
    for filename in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, filename))
        if img is not None:
            img = cv2.resize(img, (140, 92))
            img = img.reshape(92, 140, 3)
            images.append(img)
            labels.append(class_label)
    class_label += 1
    return class_label

# Load data
class_label = load_images_from_folder(folder_path + 'benign', class_label)
class_label = load_images_from_folder(folder_path + 'malignant', class_label)

Data = np.asarray(images)
Labels = np.asarray(labels)
print(f"Data shape: {Data.shape}")
print(f"Labels shape: {Labels.shape}")

X_train, X_test, y_train, y_test = train_test_split(Data, Labels, test_size=0.2, random_state=2)

# Normalize inputs from 0-255 to 0-1
X_train = X_train / 255
X_test = X_test / 255
# One hot encode outputs
y_train = np_utils.to_categorical(y_train)
y_test = np_utils.to_categorical(y_test)
num_classes = y_test.shape[1]

# Print dataset shapes
print("train data shape:", X_train.shape)
print("test data shape:", X_test.shape)
print("train label shape:", y_train.shape)
print("test label shape:", y_test.shape)

# Define the larger model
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
    model.add(Dense(num_classes, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model

# Build and train the model
model = larger_model()
hist = model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=numepochs, batch_size=batchsize)
model.summary()

# Evaluate the model
scores = model.evaluate(X_test, y_test, verbose=1, batch_size=batchsize)
model.save('28april.h5')
print("Deep Net Accuracy: %.2f%%" % (scores[1] * 100))

# Testing an image from the test set
print("\n\n***** TESTING AN IMAGE FROM TEST SET *****\n")
test_image = X_test[0:1]
print("Shape of test image 1:", test_image.shape)
print("Predicted accuracies:", model.predict(test_image))
print("Predicted class:", np.argmax(model.predict(test_image), axis=-1))
print("Actual class:", y_test[0:1])

# Testing any random image
print("\n\n***** TESTING ANY RANDOM IMAGE *****\n")
image_path = r"C:\Users\osman\Desktop\memecanser\Breast-Cancer-Detection-Using-Deep-Learning\m1.jpg"
test_image = cv2.imread(image_path)

if test_image is None:
    print(f"Error: Image '{image_path}' not found or cannot be read!")
else:
    test_image = cv2.resize(test_image, (140, 92))
    test_image = test_image.astype('float32') / 255  # Normalize
    test_image = np.expand_dims(test_image, axis=0)  # Add batch dimension
    print("Shape of test image 2:", test_image.shape)
    print("Predicted accuracies:", model.predict(test_image))
    print("Predicted class:", np.argmax(model.predict(test_image), axis=-1))

# Visualizing losses and accuracy
train_loss = hist.history['loss']
val_loss = hist.history['val_loss']

# TensorFlow 1.14 için 'acc' anahtarını kullanıyoruz
train_acc = hist.history['acc']
val_acc = hist.history['val_acc']

xc = range(numepochs)

plt.figure(1, figsize=(14, 7))
plt.subplot(121)
plt.plot(xc, train_loss)
plt.plot(xc, val_loss)
plt.xlabel('num of Epochs')
plt.ylabel('loss')
plt.title('train_loss vs val_loss')
plt.grid(True)
plt.legend(['train', 'val'])

plt.subplot(122)
plt.plot(xc, train_acc)
plt.plot(xc, val_acc)
plt.xlabel('num of Epochs')
plt.ylabel('accuracy')
plt.title('train_acc vs val_acc')
plt.grid(True)
plt.legend(['train', 'val'], loc=4)

plt.show()

