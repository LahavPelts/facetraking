from cvzone.FaceMeshModule import FaceMeshDetector
import cv2

cap = cv2.VideoCapture(1)
detector = FaceMeshDetector(maxFaces=2)
while True:
    success, img = cap.read()
    if not success:
        print("No picture from the camera. Try VideoCapture(0).")
        break
    img, faces = detector.findFaceMesh(img)
    if faces:
        print(faces[0:1])
    cv2.imshow("Image", img)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
