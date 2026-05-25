"""
main.py
=======
Entry point pentru Vehicle Tracker cu Hungarian Algorithm.

Utilizare:
    python main.py                          → webcam (camera 0)
    python main.py --video cale/video.mp4   → fisier video
    python main.py --video video.mp4 --debug         → mod debug
    python main.py --video video.mp4 --mask          → arata masca MOG2
    python main.py --video video.mp4 --assignments   → arata liniile de asignare

Taste in timpul rularii:
    Q / ESC  → iesire
    P        → pauza / reluare
    D        → toggle debug info
    M        → toggle masca MOG2
    A        → toggle linii asignare Hungarian
    S        → salveaza screenshot
    R        → reseteaza tracker si detector
    +/-      → mareste/micsoreaza pragul de detectie
"""

import cv2
import numpy as np
import argparse
import sys
import os
from datetime import datetime

from detector import VehicleDetector
from tracker import HungarianTracker
from visualizer import Visualizer


def parse_args():
    parser = argparse.ArgumentParser(
        description='Vehicle Tracker cu Hungarian Algorithm (Kuhn-Munkres)'
    )
    parser.add_argument('--video', type=str, default=None,
                        help='Calea catre fisierul video. Daca lipseste → webcam.')
    parser.add_argument('--debug', action='store_true',
                        help='Afiseaza informatii suplimentare de debug.')
    parser.add_argument('--mask', action='store_true',
                        help='Afiseaza masca MOG2 in coltul din dreapta jos.')
    parser.add_argument('--assignments', action='store_true',
                        help='Afiseaza liniile de asignare Hungarian.')
    parser.add_argument('--min-area', type=int, default=800,
                        help='Aria minima a unui blob pentru detectie (default: 800).')
    parser.add_argument('--max-dist', type=int, default=80,
                        help='Distanta maxima de asignare Hungarian in pixeli (default: 80).')
    parser.add_argument('--output', type=str, default=None,
                        help='Salveaza video-ul procesat la aceasta cale.')
    return parser.parse_args()


def main():
    args = parse_args()

    # ----------------------------------------------------------------
    # Initializare componente
    # ----------------------------------------------------------------
    detector = VehicleDetector(
        min_area=args.min_area,
        max_area=60000,
        learning_rate=0.005
    )

    tracker = HungarianTracker(
        max_dist=args.max_dist,
        max_frames_disparut=15
    )

    visualizer = Visualizer(
        show_trajectories=True,
        show_debug=args.debug,
        show_mask=args.mask,
        show_assignments=args.assignments
    )

    # ----------------------------------------------------------------
    # Deschide sursa video
    # ----------------------------------------------------------------
    if args.video is not None:
        if not os.path.exists(args.video):
            print(f"[EROARE] Fisierul video nu exista: {args.video}")
            sys.exit(1)
        cap = cv2.VideoCapture(args.video)
        sursa = f"Video: {os.path.basename(args.video)}"
    else:
        cap = cv2.VideoCapture(0)
        sursa = "Webcam (camera 0)"

    if not cap.isOpened():
        print(f"[EROARE] Nu s-a putut deschide sursa: {sursa}")
        sys.exit(1)

    fps_sursa = cap.get(cv2.CAP_PROP_FPS) or 30
    w_sursa = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_sursa = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n{'='*60}")
    print(f"  Vehicle Tracker — Hungarian Algorithm (Kuhn-Munkres)")
    print(f"{'='*60}")
    print(f"  Sursa:       {sursa}")
    print(f"  Rezolutie:   {w_sursa}x{h_sursa} @ {fps_sursa:.1f} FPS")
    print(f"  Min area:    {args.min_area} px²")
    print(f"  Max dist:    {args.max_dist} px")
    print(f"\n  Taste: Q=iesire | P=pauza | D=debug | M=masca | A=asignari | S=screenshot | R=reset")
    print(f"{'='*60}\n")

    # ----------------------------------------------------------------
    # Video writer (optional)
    # ----------------------------------------------------------------
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps_sursa, (w_sursa, h_sursa))
        print(f"  Salvare output: {args.output}")

    # ----------------------------------------------------------------
    # Loop principal
    # ----------------------------------------------------------------
    pauza = False
    frame_count = 0
    screenshot_count = 0

    # FPS counter
    fps_timer = cv2.getTickCount()
    fps_actual = 0.0
    fps_frames = 0

    while True:
        if not pauza:
            ret, frame = cap.read()

            if not ret:
                if args.video is not None:
                    print("\n  [INFO] Video terminat. Apasa Q pentru iesire sau R pentru restart.")
                    pauza = True
                    continue
                else:
                    print("\n  [EROARE] Nu s-a putut citi frame de la webcam.")
                    break

            frame_count += 1
            fps_frames += 1

            # Calcul FPS real
            if fps_frames >= 15:
                elapsed = (cv2.getTickCount() - fps_timer) / cv2.getTickFrequency()
                fps_actual = fps_frames / elapsed
                fps_timer = cv2.getTickCount()
                fps_frames = 0

            # ------------------------------------------------------------
            # DETECTIE
            # ------------------------------------------------------------
            detectii, mask = detector.detecteaza(frame)

            # ------------------------------------------------------------
            # TRACKING cu Hungarian Algorithm
            # ------------------------------------------------------------
            obiecte_active = tracker.actualizeaza(detectii)

            # ------------------------------------------------------------
            # VIZUALIZARE
            # ------------------------------------------------------------
            statistici = tracker.get_statistici()
            statistici['fps'] = round(fps_actual, 1)

            output_frame = visualizer.deseneaza(
                frame,
                obiecte_active,
                statistici,
                mask=mask,
                asignari=tracker.asignari_last
            )

            # FPS in coltul din dreapta jos (deasupra mastii daca e activa)
            fps_text = f"FPS: {fps_actual:.1f}"
            cv2.putText(output_frame, fps_text,
                        (w_sursa - 100, h_sursa - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (150, 150, 150), 1, cv2.LINE_AA)

            # Salveaza in video output
            if writer is not None:
                writer.write(output_frame)

            cv2.imshow("Vehicle Tracker — Hungarian Algorithm", output_frame)

        # ----------------------------------------------------------------
        # Input tastatura
        # ----------------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF

        if key in (ord('q'), ord('Q'), 27):  # Q sau ESC
            print("\n  [INFO] Iesire.")
            break

        elif key in (ord('p'), ord('P')):
            pauza = not pauza
            print(f"  [INFO] {'PAUZA' if pauza else 'RELUARE'}")

        elif key in (ord('d'), ord('D')):
            visualizer.show_debug = not visualizer.show_debug
            print(f"  [INFO] Debug: {'ON' if visualizer.show_debug else 'OFF'}")

        elif key in (ord('m'), ord('M')):
            visualizer.show_mask = not visualizer.show_mask
            print(f"  [INFO] Masca MOG2: {'ON' if visualizer.show_mask else 'OFF'}")

        elif key in (ord('a'), ord('A')):
            visualizer.show_assignments = not visualizer.show_assignments
            print(f"  [INFO] Linii asignare: {'ON' if visualizer.show_assignments else 'OFF'}")

        elif key in (ord('s'), ord('S')):
            screenshot_count += 1
            filename = f"screenshot_{screenshot_count:03d}.png"
            cv2.imwrite(filename, output_frame)
            print(f"  [INFO] Screenshot salvat: {filename}")

        elif key in (ord('r'), ord('R')):
            print("  [INFO] Reset tracker si detector...")
            detector.reseteaza()
            tracker = HungarianTracker(
                max_dist=args.max_dist,
                max_frames_disparut=15
            )
            if args.video is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            pauza = False

        elif key == ord('+'):
            detector.min_area = min(detector.min_area + 100, 5000)
            print(f"  [INFO] Min area: {detector.min_area}")

        elif key == ord('-'):
            detector.min_area = max(detector.min_area - 100, 100)
            print(f"  [INFO] Min area: {detector.min_area}")

    # ----------------------------------------------------------------
    # Cleanup
    # ----------------------------------------------------------------
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\n  Statistici finale:")
    print(f"  Frame-uri procesate: {frame_count}")
    print(f"  Total vehicule detectate: {tracker.total_obiecte_detectate}")


if __name__ == "__main__":
    main()