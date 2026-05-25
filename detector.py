"""
detector.py
===========
Detectia obiectelor in miscare folosind MOG2 (Mixture of Gaussians).

MOG2 = Background Subtraction bazat pe modele Gaussiene mixte.
Functioneaza ideal pentru camere statice (trafic stradal, parcari, etc.)

Cum functioneaza:
    1. Invata modelul de fundal din primele frame-uri
    2. La fiecare frame nou: calculeaza diferenta fata de fundal
    3. Pixelii cu diferenta mare = obiecte in miscare (foreground)
    4. Aplica operatii morfologice pentru a curata zgomotul
    5. Gaseste contururile → extrage bounding boxes + centroizi

De ce MOG2 si nu altceva:
    - Built-in in OpenCV, zero dependente externe
    - Adapteaza modelul de fundal in timp (schimbari de lumina etc.)
    - Suficient de robust pentru a demonstra algoritmul Hungarian
    - YOLO ar fi mai precis dar e overkill → contribuia noastra e Kuhn, nu detectorul
"""

import cv2
import numpy as np


class VehicleDetector:
    """
    Detecteaza obiecte in miscare dintr-un frame video.
    """

    def __init__(self,
                 min_area=800,
                 max_area=50000,
                 learning_rate=0.005,
                 blur_kernel=5,
                 dilate_iters=3):
        """
        Parametri:
            min_area:       aria minima a unui blob pentru a fi considerat vehicul (pixeli^2)
            max_area:       aria maxima (filtreaza zgomot mare sau intreaga scena)
            learning_rate:  cat de repede se actualizeaza modelul de fundal (0=static, 1=imediat)
            blur_kernel:    dimensiunea kernelului Gaussian pentru stergerea zgomotului
            dilate_iters:   numarul de iteratii de dilatare (umple gauri in blob-uri)
        """
        self.min_area = min_area
        self.max_area = max_area
        self.learning_rate = learning_rate
        self.blur_kernel = blur_kernel
        self.dilate_iters = dilate_iters

        # MOG2: modelul de fundal
        # history=300: numarul de frame-uri folosite pentru modelul de fundal
        # varThreshold=25: sensibilitatea la schimbari (mai mare = mai putine detectii false)
        # detectShadows=True: detecteaza umbre si le marcheaza diferit
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=25,
            detectShadows=True
        )

        self.frame_count = 0
        self.warmup_frames = 30  # primele N frame-uri: doar invatam fundalul, nu detectam

    def detecteaza(self, frame):
        """
        Detecteaza obiectele in miscare dintr-un frame.

        Parametru:
            frame: numpy array BGR (iesirea standard OpenCV)

        Returneaza:
            detectii: lista de dict {'centroid': (x,y), 'bbox': (x,y,w,h), 'area': int}
            mask:     masca binara (foreground/background) pentru vizualizare
        """
        self.frame_count += 1

        # ----------------------------------------------------------------
        # PRE-PROCESARE
        # ----------------------------------------------------------------
        # Redimensionam pentru performanta (optional)
        # Gray nu e necesar pentru MOG2 (lucreaza pe BGR)

        # Blur Gaussian pentru reducerea zgomotului
        frame_blur = cv2.GaussianBlur(frame, (self.blur_kernel, self.blur_kernel), 0)

        # ----------------------------------------------------------------
        # MOG2: Background Subtraction
        # ----------------------------------------------------------------
        # Returneaza masca: 0=fundal, 127=umbra, 255=foreground
        mask = self.subtractor.apply(frame_blur, learningRate=self.learning_rate)

        # Eliminam umbrele (127 → 0), pastram doar foreground pur (255)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)

        # ----------------------------------------------------------------
        # POST-PROCESARE MORFOLOGICA
        # ----------------------------------------------------------------
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Erode: elimina punctele mici de zgomot
        mask = cv2.erode(mask, kernel, iterations=1)

        # Dilate: umple gaurile din vehicule (care apar din cauza culorii uniforme)
        mask = cv2.dilate(mask, kernel, iterations=self.dilate_iters)

        # Close: inchide gaurile mici din interiorul blob-urilor
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # ----------------------------------------------------------------
        # DETECTIA CONTURURILOR
        # ----------------------------------------------------------------
        if self.frame_count <= self.warmup_frames:
            return [], mask  # Inca invatam fundalul

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detectii = []
        for contour in contours:
            area = cv2.contourArea(contour)

            # Filtreaza dupa dimensiune
            if area < self.min_area or area > self.max_area:
                continue

            # Bounding box
            x, y, w, h = cv2.boundingRect(contour)

            # Filtru aspect ratio: elimina forme prea inguste sau prea late
            aspect_ratio = w / float(h) if h > 0 else 0
            if aspect_ratio > 5.0 or aspect_ratio < 0.2:
                continue

            # Centroid
            M = cv2.moments(contour)
            if M["m00"] == 0:
                cx, cy = x + w // 2, y + h // 2
            else:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

            detectii.append({
                'centroid': (cx, cy),
                'bbox': (x, y, w, h),
                'area': int(area),
                'contour': contour
            })

        return detectii, mask

    def reseteaza(self):
        """Reseteaza modelul de fundal (util cand schimbam video-ul)."""
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300,
            varThreshold=25,
            detectShadows=True
        )
        self.frame_count = 0