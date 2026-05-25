"""
tracker.py
==========
Gestionarea ID-urilor persistente ale obiectelor detectate.

Rolul acestui modul:
    - Mentine o lista de obiecte "active" cu ID-uri stabile
    - La fiecare frame nou, foloseste algoritmul Hungarian pentru a asocia
      detectiile noi cu obiectele existente
    - Gestioneaza aparitia obiectelor noi si disparitia celor vechi
    - Mentine istoricul pozitiilor (traiectoria) fiecarui obiect

Fara Hungarian → ID-urile se incurca cand obiectele se incruciseaza
Cu Hungarian   → asignare globala optima, ID-uri stabile
"""

import numpy as np
from collections import defaultdict
from hungarian import hungarian, construieste_matrice_cost


# Distanta maxima la care consideram ca un obiect nou "este" un obiect vechi
# Daca distanta > MAX_DIST, tratam detectia ca obiect NOU
MAX_DIST = 80  # pixeli

# Cate frame-uri poate "lipsi" un obiect inainte sa fie sters
MAX_FRAMES_DISPARUT = 15


class TrackedObject:
    """
    Reprezinta un singur obiect tracked cu ID persistent.
    """

    def __init__(self, obj_id, centroid, bbox):
        self.id = obj_id
        self.centroid = centroid          # (x, y) — pozitia curenta
        self.bbox = bbox                  # (x, y, w, h) — bounding box curent
        self.traiectorie = [centroid]     # istoricul pozitiilor
        self.frames_disparut = 0          # cate frame-uri nu a mai fost detectat
        self.activ = True
        self.frame_aparitie = 0

    def actualizeaza(self, centroid, bbox):
        """Actualizeaza pozitia cu o detectie noua."""
        self.centroid = centroid
        self.bbox = bbox
        self.traiectorie.append(centroid)
        self.frames_disparut = 0
        self.activ = True

        # Pastram doar ultimele 40 de pozitii pentru traiectorie
        if len(self.traiectorie) > 40:
            self.traiectorie = self.traiectorie[-40:]

    def marcheaza_disparut(self):
        """Incrementeaza contorul de absenta."""
        self.frames_disparut += 1
        self.activ = False


class HungarianTracker:
    """
    Tracker principal care foloseste algoritmul Hungarian pentru asociere.

    La fiecare frame:
    1. Primeste lista de detectii noi (centroizi + bbox-uri)
    2. Construieste matricea de cost (distante euclidiene)
    3. Aplica Hungarian → asignare optima globala
    4. Actualizeaza obiectele existente cu detectiile asignate
    5. Creeaza obiecte noi pentru detectiile neasignate
    6. Marcheaza ca disparute obiectele fara detectie
    """

    def __init__(self, max_dist=MAX_DIST, max_frames_disparut=MAX_FRAMES_DISPARUT):
        self.obiecte = {}           # {id: TrackedObject}
        self.next_id = 1
        self.max_dist = max_dist
        self.max_frames_disparut = max_frames_disparut
        self.frame_count = 0

        # Statistici pentru afisare
        self.total_obiecte_detectate = 0
        self.cost_matrix_last = None        # ultima matrice de cost (pentru debug/vizualizare)
        self.asignari_last = []             # ultima lista de asignari

    def actualizeaza(self, detectii):
        """
        Proceseaza detectiile dintr-un frame nou.

        Parametru:
            detectii: lista de dict {'centroid': (x,y), 'bbox': (x,y,w,h)}

        Returneaza:
            lista de TrackedObject activi
        """
        self.frame_count += 1

        # ----------------------------------------------------------------
        # Cazuri simple: fara obiecte existente sau fara detectii noi
        # ----------------------------------------------------------------
        if len(detectii) == 0:
            # Niciun obiect detectat → toti dispar
            for obj in self.obiecte.values():
                obj.marcheaza_disparut()
            self._sterge_obiecte_vechi()
            return self._obiecte_activi()

        if len(self.obiecte) == 0:
            # Prima detectie → cream toate obiectele
            for det in detectii:
                self._creeaza_obiect(det['centroid'], det['bbox'])
            return self._obiecte_activi()

        # ----------------------------------------------------------------
        # PASUL PRINCIPAL: algoritmul Hungarian
        # ----------------------------------------------------------------
        obiecte_active = list(self.obiecte.values())
        centroizi_vechi = [obj.centroid for obj in obiecte_active]
        centroizi_noi = [det['centroid'] for det in detectii]

        # Construieste matricea de cost
        cost_matrix = construieste_matrice_cost(centroizi_vechi, centroizi_noi)
        self.cost_matrix_last = cost_matrix.copy()

        # Aplica Hungarian → asignare optima
        row_ind, col_ind = hungarian(cost_matrix)

        # ----------------------------------------------------------------
        # Procesam asignarile
        # ----------------------------------------------------------------
        obiecte_asignate = set()
        detectii_asignate = set()
        self.asignari_last = []

        for r, c in zip(row_ind, col_ind):
            if r >= len(obiecte_active) or c >= len(detectii):
                continue

            dist = cost_matrix[r, c]

            if dist <= self.max_dist:
                # Asignare valida → actualizeaza obiectul
                obiecte_active[r].actualizeaza(
                    detectii[c]['centroid'],
                    detectii[c]['bbox']
                )
                obiecte_asignate.add(r)
                detectii_asignate.add(c)
                self.asignari_last.append({
                    'obj_id': obiecte_active[r].id,
                    'dist': round(dist, 2),
                    'centroid_vechi': centroizi_vechi[r],
                    'centroid_nou': centroizi_noi[c]
                })

        # Obiecte fara detectie → marcheaza disparut
        for r, obj in enumerate(obiecte_active):
            if r not in obiecte_asignate:
                obj.marcheaza_disparut()

        # Detectii fara obiect → obiecte noi
        for c, det in enumerate(detectii):
            if c not in detectii_asignate:
                self._creeaza_obiect(det['centroid'], det['bbox'])

        # Sterge obiectele care au disparut prea mult timp
        self._sterge_obiecte_vechi()

        return self._obiecte_activi()

    def _creeaza_obiect(self, centroid, bbox):
        """Creeaza un obiect nou cu urmatorul ID disponibil."""
        obj = TrackedObject(self.next_id, centroid, bbox)
        obj.frame_aparitie = self.frame_count
        self.obiecte[self.next_id] = obj
        self.next_id += 1
        self.total_obiecte_detectate += 1

    def _sterge_obiecte_vechi(self):
        """Sterge obiectele care nu au mai fost detectate de prea mult timp."""
        ids_de_sters = [
            obj_id for obj_id, obj in self.obiecte.items()
            if obj.frames_disparut > self.max_frames_disparut
        ]
        for obj_id in ids_de_sters:
            del self.obiecte[obj_id]

    def _obiecte_activi(self):
        """Returneaza lista obiectelor cu frames_disparut == 0."""
        return [obj for obj in self.obiecte.values() if obj.frames_disparut == 0]

    def get_statistici(self):
        """Returneaza statistici curente despre tracker."""
        return {
            'frame': self.frame_count,
            'obiecte_active': len(self._obiecte_activi()),
            'obiecte_total_tracked': len(self.obiecte),
            'total_detectate': self.total_obiecte_detectate,
            'asignari_last_frame': len(self.asignari_last),
        }