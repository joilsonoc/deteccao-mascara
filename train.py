import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Activation, Flatten, Dropout, Dense
from sklearn.model_selection import train_test_split

DATASET_DIR = "dataset"

categories = ["with_mask", "without_mask"]

data = []
labels = []

IMG_SIZE = 100

print("[INFO] Carregando imagens...")

for category in categories:

    path = os.path.join(DATASET_DIR, category)
    class_num = categories.index(category)

    for img in os.listdir(path):

        try:
            img_path = os.path.join(path, img)

            image = cv2.imread(img_path)

            image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

            data.append(image)
            labels.append(class_num)

        except Exception as e:
            print("Erro:", e)

data = np.array(data, dtype="float") / 255.0
labels = np.array(labels)

labels = to_categorical(labels, 2)

(X_train, X_test, y_train, y_test) = train_test_split(
    data,
    labels,
    test_size=0.20,
    random_state=42
)

print("[INFO] Criando modelo...")

model = Sequential()

model.add(Conv2D(32, (3,3), padding="same",
input_shape=(IMG_SIZE, IMG_SIZE, 3)))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Conv2D(64, (3,3), padding="same"))
model.add(Activation("relu"))
model.add(MaxPooling2D(pool_size=(2,2)))

model.add(Flatten())

model.add(Dense(128))
model.add(Activation("relu"))
model.add(Dropout(0.5))

model.add(Dense(2))
model.add(Activation("softmax"))

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

print("[INFO] Treinando rede neural...")

H = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    batch_size=32,
    epochs=10,
    verbose=1
)

print("[INFO] Salvando modelo...")

if not os.path.exists("models"):
    os.makedirs("models")

model.save("models/mask_detector.h5")

print("[INFO] Modelo salvo com sucesso.")