"""
visualizer.py
=============
Deseneaza rezultatele tracking-ului pe frame-uri video.

Ce afiseaza:
    - Bounding box colorat per ID (fiecare vehicul are culoarea sa)
    - ID-ul vehiculului deasupra bbox-ului
    - Traiectoria (ultimele N pozitii) ca linie colorata
    - Centroidul ca punct
    - Panel de statistici (stanga sus)
    - Indicator "Hungarian Assignment" (dreapta sus)
    - Linii de asignare (optional, mode debug) — vizualizeaza exact
      ce a facut algoritmul Hungarian in ultimul frame
"""

import cv2
import numpy as np
import colorsys


# Genereaza o paleta de culori distincte pentru ID-uri
def _genereaza_culori(n=100):
    """Genereaza N culori distincte folosind HSV spacing uniform."""
    culori = []
    for i in range(n):
        h = i / n
        s = 0.85
        v = 0.95
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        culori.append((int(b * 255), int(g * 255), int(r * 255)))  # BGR pentru OpenCV
    return culori


CULORI = _genereaza_culori(100)


def culoare_pentru_id(obj_id):
    """Returneaza o culoare BGR consistenta pentru un ID."""
    return CULORI[obj_id % len(CULORI)]


class Visualizer:
    """
    Gestioneaza toata vizualizarea pe frame.
    """

    def __init__(self, show_trajectories=True, show_debug=False,
                 show_mask=False, show_assignments=False):
        """
        Parametri:
            show_trajectories:  deseneaza traiectoriile obiectelor
            show_debug:         afiseaza info suplimentara (distante, etc.)
            show_mask:          afiseaza masca MOG2 intr-un colt
            show_assignments:   afiseaza liniile de asignare Hungarian
        """
        self.show_trajectories = show_trajectories
        self.show_debug = show_debug
        self.show_mask = show_mask
        self.show_assignments = show_assignments

    def deseneaza(self, frame, obiecte_active, statistici, mask=None, asignari=None):
        """
        Deseneaza toate elementele vizuale pe frame.

        Parametri:
            frame:           frame-ul original BGR
            obiecte_active:  lista de TrackedObject
            statistici:      dict cu statistici de la tracker
            mask:            masca MOG2 (optional)
            asignari:        lista de asignari Hungarian (optional)

        Returneaza:
            frame cu overlay desenat
        """
        output = frame.copy()

        # ----------------------------------------------------------------
        # 1. Traiectorii (desenate primele, sub restul)
        # ----------------------------------------------------------------
        if self.show_trajectories:
            for obj in obiecte_active:
                if len(obj.traiectorie) >= 2:
                    culoare = culoare_pentru_id(obj.id)
                    pts = np.array(obj.traiectorie, dtype=np.int32)

                    # Deseneaza linie cu grosime variabila (mai groasa la capatul nou)
                    for k in range(1, len(pts)):
                        alpha = k / len(pts)
                        grosime = max(1, int(3 * alpha))
                        cv2.line(output, tuple(pts[k-1]), tuple(pts[k]),
                                 culoare, grosime, cv2.LINE_AA)

        # ----------------------------------------------------------------
        # 2. Linii de asignare Hungarian (mode debug)
        # ----------------------------------------------------------------
        if self.show_assignments and asignari:
            for asignare in asignari:
                cv2.line(output,
                         asignare['centroid_vechi'],
                         asignare['centroid_nou'],
                         (0, 255, 255), 1, cv2.LINE_AA)
                if self.show_debug:
                    mid = (
                        (asignare['centroid_vechi'][0] + asignare['centroid_nou'][0]) // 2,
                        (asignare['centroid_vechi'][1] + asignare['centroid_nou'][1]) // 2
                    )
                    cv2.putText(output, f"{asignare['dist']}px",
                                mid, cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                                (0, 255, 255), 1, cv2.LINE_AA)

        # ----------------------------------------------------------------
        # 3. Bounding boxes si ID-uri
        # ----------------------------------------------------------------
        for obj in obiecte_active:
            culoare = culoare_pentru_id(obj.id)
            x, y, w, h = obj.bbox
            cx, cy = obj.centroid

            # Bounding box
            cv2.rectangle(output, (x, y), (x + w, y + h), culoare, 2)

            # Centroid
            cv2.circle(output, (cx, cy), 4, culoare, -1)
            cv2.circle(output, (cx, cy), 6, (255, 255, 255), 1)

            # Label cu ID
            label = f"ID:{obj.id}"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)

            # Fundal pentru text
            cv2.rectangle(output,
                          (x, y - lh - 8),
                          (x + lw + 6, y),
                          culoare, -1)
            cv2.putText(output, label,
                        (x + 3, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 2, cv2.LINE_AA)

            # Info debug sub bbox
            if self.show_debug:
                info = f"frames:{len(obj.traiectorie)}"
                cv2.putText(output, info,
                            (x, y + h + 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            culoare, 1, cv2.LINE_AA)

        # ----------------------------------------------------------------
        # 4. Panel statistici (stanga sus)
        # ----------------------------------------------------------------
        self._deseneaza_panel_statistici(output, statistici)

        # ----------------------------------------------------------------
        # 5. Badge "Hungarian Algorithm" (dreapta sus)
        # ----------------------------------------------------------------
        self._deseneaza_badge_algoritm(output)

        # ----------------------------------------------------------------
        # 6. Masca MOG2 in coltul din dreapta jos (optional)
        # ----------------------------------------------------------------
        if self.show_mask and mask is not None:
            self._deseneaza_miniatura_mask(output, mask)

        return output

    def _deseneaza_panel_statistici(self, frame, statistici):
        """Deseneaza un panel semi-transparent cu statistici."""
        h_frame, w_frame = frame.shape[:2]

        linii = [
            f"Frame: {statistici['frame']}",
            f"Active: {statistici['obiecte_active']}",
            f"Total tracked: {statistici['total_detectate']}",
            f"Assignments: {statistici['asignari_last_frame']}",
        ]

        padding = 8
        line_h = 22
        panel_h = len(linii) * line_h + padding * 2
        panel_w = 210

        # Overlay semi-transparent
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        for i, linie in enumerate(linii):
            y = padding + (i + 1) * line_h - 4
            # Culori diferite per linie
            culori_text = [
                (200, 200, 200),
                (100, 220, 100),
                (100, 180, 255),
                (255, 200, 100),
            ]
            cv2.putText(frame, linie, (padding, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        culori_text[i % len(culori_text)], 1, cv2.LINE_AA)

    def _deseneaza_badge_algoritm(self, frame):
        """Deseneaza un badge discret in dreapta sus."""
        h_frame, w_frame = frame.shape[:2]

        text1 = "Hungarian Algorithm"
        text2 = "Optimal Assignment"

        (w1, h1), _ = cv2.getTextSize(text1, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        (w2, h2), _ = cv2.getTextSize(text2, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)

        panel_w = max(w1, w2) + 16
        panel_h = 42
        x0 = w_frame - panel_w - 5
        y0 = 5

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(frame, text1, (x0 + 8, y0 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 220, 100), 1, cv2.LINE_AA)
        cv2.putText(frame, text2, (x0 + 8, y0 + 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

    def _deseneaza_miniatura_mask(self, frame, mask):
        """Deseneaza o miniatura a mastii MOG2 in coltul din dreapta jos."""
        h_frame, w_frame = frame.shape[:2]
        scale = 0.22
        mini_h = int(h_frame * scale)
        mini_w = int(w_frame * scale)

        mask_rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        mini = cv2.resize(mask_rgb, (mini_w, mini_h))

        x0 = w_frame - mini_w - 5
        y0 = h_frame - mini_h - 5

        # Bordura
        cv2.rectangle(frame, (x0 - 2, y0 - 2),
                      (x0 + mini_w + 2, y0 + mini_h + 2),
                      (100, 100, 100), 1)

        frame[y0:y0 + mini_h, x0:x0 + mini_w] = mini

        cv2.putText(frame, "MOG2 mask",
                    (x0, y0 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                    (150, 150, 150), 1, cv2.LINE_AA)