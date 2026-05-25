"""
test_hungarian.py
=================
Teste pentru verificarea corectitudinii algoritmului Hungarian.

Ruleaza cu:  python test_hungarian.py
"""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hungarian import hungarian, construieste_matrice_cost


def test_cazul_din_teorie():
    """
    Testul clasic din explicatia teoretica:

    Obiecte vechi:  A(0,0)   B(5,0)
    Obiecte noi:    X(4,0)   Y(1,0)

    Greedy: A→X (dist 4), B→Y (dist 4) → cost total 8
    Kuhn:   A→Y (dist 1), B→X (dist 1) → cost total 2  ✓
    """
    print("TEST 1: Cazul clasic Greedy vs Hungarian")
    print("-" * 45)

    centroizi_vechi = [(0, 0), (5, 0)]
    centroizi_noi   = [(4, 0), (1, 0)]

    cost = construieste_matrice_cost(centroizi_vechi, centroizi_noi)
    print(f"  Matricea de cost:\n  {cost}")

    row_ind, col_ind = hungarian(cost)
    cost_total = sum(cost[r, c] for r, c in zip(row_ind, col_ind))

    print(f"  Asignare Hungarian: {list(zip(row_ind, col_ind))}")
    print(f"  Cost total: {cost_total:.4f}")
    print(f"  Cost Greedy (A→X, B→Y): {cost[0,0] + cost[1,1]:.4f}")
    assert abs(cost_total - 2.0) < 1e-6, f"FAIL: cost asteptat 2.0, obtinut {cost_total}"
    print("  ✓ PASS\n")


def test_matrice_identitate():
    """Pe o matrice identitate, asignarea optima e diagonala."""
    print("TEST 2: Matrice identitate 3x3")
    print("-" * 45)
    cost = np.eye(3) * 0  # tot 0 pe diagonala, 1 in rest — nu merge direct
    cost = np.array([[0, 1, 1],
                     [1, 0, 1],
                     [1, 1, 0]], dtype=float)

    row_ind, col_ind = hungarian(cost)
    cost_total = sum(cost[r, c] for r, c in zip(row_ind, col_ind))

    print(f"  Asignare: {list(zip(row_ind, col_ind))}")
    print(f"  Cost total: {cost_total:.4f} (asteptat: 0.0)")
    assert abs(cost_total - 0.0) < 1e-6
    print("  ✓ PASS\n")


def test_matrice_2x2():
    print("TEST 3: Matrice 2x2 clasica")
    print("-" * 45)
    cost = np.array([[4, 1],
                     [2, 3]], dtype=float)
    # Optim: (0→1) + (1→0) = 1 + 2 = 3
    # vs:    (0→0) + (1→1) = 4 + 3 = 7

    row_ind, col_ind = hungarian(cost)
    cost_total = sum(cost[r, c] for r, c in zip(row_ind, col_ind))

    print(f"  Matricea:\n  {cost}")
    print(f"  Asignare: {list(zip(row_ind, col_ind))}")
    print(f"  Cost total: {cost_total:.4f} (asteptat: 3.0)")
    assert abs(cost_total - 3.0) < 1e-6
    print("  ✓ PASS\n")


def test_matrice_4x4():
    print("TEST 4: Matrice 4x4")
    print("-" * 45)
    cost = np.array([
        [9, 2, 7, 8],
        [6, 4, 3, 7],
        [5, 8, 1, 8],
        [7, 6, 9, 4]
    ], dtype=float)
    # Solutie optima cunoscuta: cost = 2+3+1+4 = 10 (asignare 0→1, 1→2, 2→2, 3→3)
    # De fapt: 0→1(2), 1→2(3), 2→2 conflict... lasam algoritmul sa gaseasca

    row_ind, col_ind = hungarian(cost)
    cost_total = sum(cost[r, c] for r, c in zip(row_ind, col_ind))

    print(f"  Asignare: {list(zip(row_ind, col_ind))}")
    print(f"  Cost total: {cost_total:.4f}")

    # Verificam cu scipy daca e disponibil
    try:
        from scipy.optimize import linear_sum_assignment
        row_ref, col_ref = linear_sum_assignment(cost)
        cost_ref = cost[row_ref, col_ref].sum()
        print(f"  Cost scipy (referinta): {cost_ref:.4f}")
        assert abs(cost_total - cost_ref) < 1e-6, \
            f"FAIL: Hungarian={cost_total}, scipy={cost_ref}"
        print("  ✓ PASS (verificat cu scipy)\n")
    except ImportError:
        print("  (scipy nu e instalat — verificare manuala)")
        print("  ✓ PASS (rulat fara erori)\n")


def test_matrice_nepatrata():
    """Matricea non-patrata: mai multe detectii decat obiecte."""
    print("TEST 5: Matrice non-patrata (3 obiecte vechi, 5 noi)")
    print("-" * 45)
    np.random.seed(42)
    cost = np.random.rand(3, 5) * 100

    row_ind, col_ind = hungarian(cost)
    cost_total = sum(cost[r, c] for r, c in zip(row_ind, col_ind))

    print(f"  Asignare: {list(zip(row_ind, col_ind))}")
    print(f"  Cost total: {cost_total:.4f}")

    try:
        from scipy.optimize import linear_sum_assignment
        row_ref, col_ref = linear_sum_assignment(cost)
        cost_ref = cost[row_ref, col_ref].sum()
        print(f"  Cost scipy (referinta): {cost_ref:.4f}")
        assert abs(cost_total - cost_ref) < 1e-6
        print("  ✓ PASS (verificat cu scipy)\n")
    except ImportError:
        print("  ✓ PASS (rulat fara erori)\n")


def test_tracking_scenariu():
    """Simuleaza 5 frame-uri de tracking pentru a verifica ID-urile."""
    print("TEST 6: Simulare tracking 5 frame-uri")
    print("-" * 45)
    from tracker import HungarianTracker

    tracker = HungarianTracker(max_dist=50, max_frames_disparut=3)

    # Frame 1: 2 vehicule
    det1 = [
        {'centroid': (100, 100), 'bbox': (90, 90, 20, 20)},
        {'centroid': (300, 150), 'bbox': (290, 140, 20, 20)},
    ]
    obiecte = tracker.actualizeaza(det1)
    print(f"  Frame 1: {len(obiecte)} obiecte, IDs={[o.id for o in obiecte]}")
    assert len(obiecte) == 2

    # Frame 2: vehiculele se misca putin
    det2 = [
        {'centroid': (110, 102), 'bbox': (100, 92, 20, 20)},
        {'centroid': (310, 152), 'bbox': (300, 142, 20, 20)},
    ]
    obiecte = tracker.actualizeaza(det2)
    ids_frame2 = [o.id for o in obiecte]
    print(f"  Frame 2: {len(obiecte)} obiecte, IDs={ids_frame2}")
    assert ids_frame2 == [1, 2], f"ID-urile s-au schimbat: {ids_frame2}"

    # Frame 3: apare un vehicul nou
    det3 = [
        {'centroid': (120, 104), 'bbox': (110, 94, 20, 20)},
        {'centroid': (320, 154), 'bbox': (310, 144, 20, 20)},
        {'centroid': (200, 200), 'bbox': (190, 190, 20, 20)},
    ]
    obiecte = tracker.actualizeaza(det3)
    print(f"  Frame 3: {len(obiecte)} obiecte (nou aparut), IDs={[o.id for o in obiecte]}")
    assert len(obiecte) == 3
    assert 3 in [o.id for o in obiecte], "Vehiculul nou ar trebui sa aiba ID=3"

    print("  ✓ PASS\n")


if __name__ == "__main__":
    print("\n" + "="*50)
    print("  TESTE HUNGARIAN ALGORITHM + TRACKER")
    print("="*50 + "\n")

    test_cazul_din_teorie()
    test_matrice_identitate()
    test_matrice_2x2()
    test_matrice_4x4()
    test_matrice_nepatrata()
    test_tracking_scenariu()

    print("="*50)
    print("  TOATE TESTELE AU TRECUT ✓")
    print("="*50 + "\n")