"""
hungarian.py
============
Implementarea Algoritmului Hungarian (Kuhn-Munkres) de la zero.

Problema rezolvata:
    Dat fiind N obiecte detectate in frame-ul anterior (pozitii vechi)
    si M obiecte detectate in frame-ul curent (pozitii noi),
    gaseste asignarea de cost MINIM intre ele.

    cost[i][j] = distanta euclidiana dintre centroidul i (vechi) si centroidul j (nou)

De ce Hungarian si nu Greedy?
    Greedy: fiecare obiect vechi se asigneaza la cel mai apropiat obiect nou
            → poate face alegeri suboptime GLOBAL

    Exemplu:
        Obiecte vechi:  A(0,0)   B(5,0)
        Obiecte noi:    X(4,0)   Y(1,0)

        Greedy: A→X (dist 4), B→Y (dist 4) → cost total 8
        Kuhn:   A→Y (dist 1), B→X (dist 1) → cost total 2  ✓

Complexitate: O(n^3) — optim pentru n < 1000 obiecte

Referinta teoretica: Harold W. Kuhn, "The Hungarian Method for the
assignment problem", Naval Research Logistics Quarterly, 1955.
"""

import numpy as np


def hungarian(cost_matrix):
    """
    Rezolva problema de asignare de cost minim folosind algoritmul Hungarian.

    Parametri:
        cost_matrix: numpy array (n x m) — costul asignarii obiectului i la obiectul j

    Returneaza:
        row_ind: array de indici pentru randuri (obiecte vechi)
        col_ind: array de indici pentru coloane (obiecte noi)

        Interpretare: obiectul vechi row_ind[k] este asignat obiectului nou col_ind[k]
    """
    cost = np.array(cost_matrix, dtype=float)
    n_rows, n_cols = cost.shape

    # Lucram pe o matrice patrata (padding cu valori mari daca e non-patrata)
    n = max(n_rows, n_cols)
    C = np.full((n, n), fill_value=1e9, dtype=float)
    C[:n_rows, :n_cols] = cost

    # -------------------------------------------------------------------------
    # PASUL 1: Scadem minimul din fiecare rand
    # Obiectiv: sa cream cat mai multi zerouri — fiecare zero e o asignare potentiala
    # -------------------------------------------------------------------------
    for i in range(n):
        C[i] -= C[i].min()

    # -------------------------------------------------------------------------
    # PASUL 2: Scadem minimul din fiecare coloana
    # -------------------------------------------------------------------------
    for j in range(n):
        C[:, j] -= C[:, j].min()

    # -------------------------------------------------------------------------
    # PASII 3-6: Acoperire minima cu linii si ajustare (iterativ)
    # -------------------------------------------------------------------------
    # Structuri de date pentru matching
    row_covered = np.zeros(n, dtype=bool)
    col_covered = np.zeros(n, dtype=bool)
    starred = np.zeros((n, n), dtype=bool)   # zero "stelat" = parte din solutie
    primed = np.zeros((n, n), dtype=bool)    # zero "primat" = candidat

    # PASUL 3: Steleaza zerouri independente (fara conflict pe rand/coloana)
    for i in range(n):
        for j in range(n):
            if C[i, j] == 0 and not row_covered[i] and not col_covered[j]:
                starred[i, j] = True
                row_covered[i] = True
                col_covered[j] = True

    row_covered[:] = False
    col_covered[:] = False

    # Loop principal
    while True:
        # PASUL 4: Acopera coloanele cu zerouri stelate
        col_covered[:] = False
        for j in range(n):
            if starred[:, j].any():
                col_covered[j] = True

        # Daca toate coloanele sunt acoperite → avem solutia optima
        if col_covered.sum() >= n:
            break

        # PASUL 5: Cauta un zero neacoperit si "primeaza-l"
        primed[:] = False
        path_start = None

        done = False
        while not done:
            # Gaseste un zero neacoperit
            zero_found = False
            for i in range(n):
                for j in range(n):
                    if C[i, j] == 0 and not row_covered[i] and not col_covered[j]:
                        primed[i, j] = True
                        # Exista un zero stelat pe randul i?
                        star_col = -1
                        for jj in range(n):
                            if starred[i, jj]:
                                star_col = jj
                                break
                        if star_col == -1:
                            # Nu exista zero stelat pe rand → am gasit punctul de start
                            path_start = (i, j)
                            done = True
                            zero_found = True
                            break
                        else:
                            # Acopera randul, descopera coloana stelata
                            row_covered[i] = True
                            col_covered[star_col] = False
                        zero_found = True
                        break
                if done:
                    break

            if not zero_found:
                # PASUL 6: Nu exista zero neacoperit → ajusteaza matricea
                # Gaseste minimul elementelor neacoperite
                min_val = np.inf
                for i in range(n):
                    for j in range(n):
                        if not row_covered[i] and not col_covered[j]:
                            if C[i, j] < min_val:
                                min_val = C[i, j]

                # Scade din neacoperite, adauga la dublu acoperite
                for i in range(n):
                    for j in range(n):
                        if not row_covered[i] and not col_covered[j]:
                            C[i, j] -= min_val
                        elif row_covered[i] and col_covered[j]:
                            C[i, j] += min_val
                done = True  # Relua cautarea

        if path_start is None:
            continue

        # PASUL 5 (continuare): Construieste lantul alternant si actualizeaza stelele
        # Lan: primat → stelat pe coloana → primat pe rand → ...
        path = [path_start]
        while True:
            r, c = path[-1]
            # Cauta zero stelat pe coloana c
            star_row = -1
            for i in range(n):
                if starred[i, c]:
                    star_row = i
                    break
            if star_row == -1:
                break
            path.append((star_row, c))
            # Cauta zero primat pe randul star_row
            prime_col = -1
            for j in range(n):
                if primed[star_row, j]:
                    prime_col = j
                    break
            if prime_col == -1:
                break
            path.append((star_row, prime_col))

        # Inverseaza stelele de-a lungul lantului
        for k, (r, c) in enumerate(path):
            if k % 2 == 0:
                starred[r, c] = True   # primat → stelat
            else:
                starred[r, c] = False  # stelat → normal

        # Reset
        row_covered[:] = False
        col_covered[:] = False
        primed[:] = False

    # -------------------------------------------------------------------------
    # Extrage solutia: pozitiile zerourilor stelate = asignarea optima
    # -------------------------------------------------------------------------
    row_ind = []
    col_ind = []
    for i in range(n_rows):
        for j in range(n_cols):
            if starred[i, j]:
                row_ind.append(i)
                col_ind.append(j)

    return np.array(row_ind), np.array(col_ind)


def construieste_matrice_cost(centroizi_vechi, centroizi_noi):
    """
    Construieste matricea de cost pentru algoritmul Hungarian.

    cost[i][j] = distanta euclidiana dintre centroidul vechi i si centroidul nou j

    Parametri:
        centroizi_vechi: lista de tuple (x, y) — centroizii din frame-ul anterior
        centroizi_noi:   lista de tuple (x, y) — centroizii din frame-ul curent

    Returneaza:
        numpy array (len(vechi) x len(noi))
    """
    n = len(centroizi_vechi)
    m = len(centroizi_noi)
    cost = np.zeros((n, m), dtype=float)

    for i, (x1, y1) in enumerate(centroizi_vechi):
        for j, (x2, y2) in enumerate(centroizi_noi):
            cost[i, j] = np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

    return cost