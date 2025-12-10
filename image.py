import cv2 as cv
import numpy as np

# Chargement de l'image
img = cv.imread("P:\\MEA4\\S7\\Perception\\balle.jpg")
if img is None:
    raise SystemExit("Erreur: image introuvable")

img_blur = cv.blur(img, (7, 7))

cv.imshow("balle0", img)

# Tolérances
epsilon_bgr = 100   # pour clic gauche BGR
epsilon_h = 10   # Hue pour HSV
epsilon_s = 60  # Saturation pour HSV

# Conversion HSV
hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

def click(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        # --- Clic gauche : BRG ---
        b, g, r = [int(v) for v in img[y, x]]

        #definition des limites du masque
        lower = np.array([max(0, b - epsilon_bgr), max(0, g - epsilon_bgr), max(0, r - epsilon_bgr)])
        upper = np.array([min(255, b + epsilon_bgr), min(255, g + epsilon_bgr), min(255, r + epsilon_bgr)])

        #création du masque et du resultat
        mask = cv.inRange(img, lower, upper)
        result = img.copy()
        result[mask > 0] = (0, 255, 255)  

        #affichage de l'image BRG
        disp = img.copy()
        cv.imshow("balle0", disp)
        cv.imshow("resultat", result)

    elif event == cv.EVENT_RBUTTONDOWN:
        # --- Clic droit : HSV --- 
        h, s, v = [int(v) for v in hsv[y, x]]

        #definition des limites et création du masque
        lowerhsv = np.array([max(0, h - epsilon_h), max(0, s - epsilon_s), 0])
        upperhsv = np.array([min(179, h + epsilon_h), min(255, s + epsilon_s), 255])
        mask = cv.inRange(hsv, lowerhsv, upperhsv)

        # Trouver les contours dans le masque
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        # Image HSV pour affichage 
        result = np.zeros_like(img)
        result[mask > 0] = (255, 0, 255) 
        img_with_circle = img.copy()

        if contours:
            largest_contour = max(contours, key=cv.contourArea)
            (x_center, y_center), radius = cv.minEnclosingCircle(largest_contour)
            center = (int(x_center), int(y_center))
            radius = int(radius)

            cv.circle(img_with_circle, center, radius, (0, 255, 0), 2)

        # Affichage des résultats
        cv.imshow("balle0", img_with_circle)
        cv.imshow("resultat1", result)


cv.setMouseCallback("balle0", click)

cv.waitKey(0)
cv.destroyAllWindows()
