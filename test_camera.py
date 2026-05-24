import cv2

camera = cv2.VideoCapture(1, cv2.CAP_DSHOW)

while True:

    ret, frame = camera.read()

    if not ret:
        print("Erro ao acessar webcam")
        break

    cv2.imshow("Teste Webcam", frame)

    if cv2.waitKey(1) == 27:
        break

camera.release()
cv2.destroyAllWindows()