import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = "models/mask_detector.h5"

print("[INFO] Carregando modelo...")
model = load_model(MODEL_PATH)

print("[INFO] Carregando detector facial...")

faceCascade = cv2.CascadeClassifier(
    "haarcascade_frontalface_default.xml"
)

# 0 - camera principal 1 - camera secundaria
camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

IMG_SIZE = 100

while True:

    ret, frame = camera.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(60, 60)
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        try:

            face = cv2.resize(face, (IMG_SIZE, IMG_SIZE))

            face = face.astype("float") / 255.0

            face = np.reshape(face, (1, IMG_SIZE, IMG_SIZE, 3))

            prediction = model.predict(face)

            mask = prediction[0][0]
            withoutMask = prediction[0][1]

            if mask > withoutMask:

                label = "COM MASCARA"
                color = (0, 255, 0)

            else:

                label = "SEM MASCARA"
                color = (0, 0, 255)

            cv2.putText(
                frame,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

        except Exception as e:
            print(e)

    cv2.imshow("Deteccao de Mascara", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

camera.release()
cv2.destroyAllWindows()