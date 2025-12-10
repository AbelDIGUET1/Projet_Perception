import cv2 as cv
import numpy as np

video_path = "balle.mp4"

epsilon_h = 10  # Hue pour HSV
epsilon_s = 60  # Saturation pour HSV

h0, s0 = 25, 180   # Couleur cible (jaune/orangé)

#definition des limites et création du masque
lowerhsv = np.array([max(0, h0 - epsilon_h), max(0, s0 - epsilon_s), 0])
upperhsv = np.array([min(179, h0 + epsilon_h), min(255, s0 + epsilon_s), 255])


cap = cv.VideoCapture(video_path)

fps = cap.get(cv.CAP_PROP_FPS)
if fps <= 0:
    fps = 30
delay = int(1000 / fps)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    #Conversion et Création du masque HSV
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lowerhsv, upperhsv)
    mask = cv.medianBlur(mask, 5)

    # Trouver les contours dans le masque
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if contours:
        largest_contour = max(contours, key=cv.contourArea)
        (x_center, y_center), radius = cv.minEnclosingCircle(largest_contour)
        center = (int(x_center), int(y_center))
        radius = int(radius)
        if radius > 5:  #limitation du bruit
            cv.circle(frame, center, radius, (0, 255, 0), 2)

    # --- Affichage ---
    cv.imshow("Détection balle HSV", frame)

    # Attendre pour lecture fluide
    if cv.waitKey(delay) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
 