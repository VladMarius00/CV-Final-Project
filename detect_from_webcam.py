import cv2
import numpy as np
import argparse
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import time
import sys

# ------------------ ARGUMENTS ------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Real-time mask detection using a webcam stream.")
    ap.add_argument(
        "-c", "--camera",
        default="0",
        help="Camera index (0,1,...) or video stream URL (RTSP/HTTP). Default: 0"
    )
    ap.add_argument(
        "-o", "--output",
        default="output_annotated.mp4",
        help="Path to output video file (will be written). Default: output_annotated.mp4"
    )
    ap.add_argument(
        "-m", "--model",
        default="mask_detector_final.h5",
        help="Path to trained Keras model. Default: mask_detector_final.h5"
    )
    ap.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Face detection confidence threshold. Default: 0.5"
    )
    ap.add_argument(
        "--no-display",
        action="store_true",
        help="Do not display window (still records to output file if provided)."
    )
    return ap.parse_args()

# ------------------ MAIN ------------------
def main():
    args = parse_args()

    # camera argument may be numeric index or a URL
    cam_source = args.camera
    try:
        cam_index = int(cam_source)
        cam_source = cam_index
    except Exception:
        # keep as string (e.g., RTSP/HTTP URL)
        pass

    # load model
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"[ERROR] Model file not found: {model_path}")
        sys.exit(1)

    print("[INFO] Loading mask classifier...")
    model = load_model(str(model_path))

    print("[INFO] Loading DNN face detector...")
    proto_path = "models/deploy.prototxt"
    model_weights = "models/res10_300x300_ssd_iter_140000.caffemodel"
    if not Path(proto_path).exists() or not Path(model_weights).exists():
        print("[ERROR] Face detector model files not found. Expected:")
        print("  ", proto_path)
        print("  ", model_weights)
        sys.exit(1)

    face_net = cv2.dnn.readNetFromCaffe(proto_path, model_weights)

    print(f"[INFO] Opening camera/source: {args.camera}")
    cap = cv2.VideoCapture(cam_source)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera/source:", args.camera)
        sys.exit(1)

    out = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    print("[INFO] Starting stream. Press 'q' in the window to quit.")
    start_time = time.time()
    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                # sometimes webcam returns None for a few frames; wait a bit and continue
                # but if repeated failures, break.
                print("[WARN] Empty frame received from camera; retrying...")
                time.sleep(0.1)
                # try once more
                ret, frame = cap.read()
                if not ret or frame is None:
                    print("[ERROR] Failed to read frame from camera. Exiting.")
                    break
            frame = cv2.flip(frame, 1)
            # initialize writer after we know frame size and FPS
            if out is None:
                height, width = frame.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
                if fps <= 0 or np.isnan(fps):
                    # fallback for webcams that report 0 FPS
                    fps = 25.0
                out = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
                print(f"[INFO] Recording to {args.output} ({width}x{height} @ {fps:.2f} FPS)")

            (h, w) = frame.shape[:2]

            # -------- FACE DETECTION (DNN) --------
            blob = cv2.dnn.blobFromImage(
                cv2.resize(frame, (300, 300)),
                1.0,
                (300, 300),
                (104.0, 177.0, 123.0)
            )

            face_net.setInput(blob)
            detections = face_net.forward()

            for i in range(detections.shape[2]):
                conf = float(detections[0, 0, i, 2])
                if conf < args.confidence:
                    continue

                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")

                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)

                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                # -------- CLASSIFICATION --------
                try:
                    face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, (224, 224))
                    x_in = preprocess_input(
                        np.expand_dims(face_resized.astype("float32"), axis=0)
                    )

                    pred = model.predict(x_in, verbose=0)
                    pred_val = float(np.squeeze(pred))

                    # handle logits if needed
                    if pred_val < 0 or pred_val > 1:
                        pred_val = 1.0 / (1.0 + np.exp(-pred_val))

                except Exception as e:
                    print("[WARN] Failed prediction:", e)
                    continue

                # IMPORTANT: model mapping
                # mask = 0, no_mask = 1
                is_mask = pred_val < 0.5
                label = "Mask" if is_mask else "No Mask"
                prob = (1.0 - pred_val) if is_mask else pred_val
                color = (0, 255, 0) if is_mask else (0, 0, 255)

                # -------- DRAW --------
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                text = f"{label} {prob:.2f}"

                (tw, th), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
                )
                cv2.rectangle(
                    frame,
                    (x1, y1 - th - 8),
                    (x1 + tw + 6, y1),
                    color,
                    -1
                )
                cv2.putText(
                    frame,
                    text,
                    (x1 + 3, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1
                )

            out.write(frame)
            frame_count += 1

            if not args.no_display:
                cv2.imshow("Mask Detection (Webcam)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] 'q' pressed — exiting.")
                    break

    except KeyboardInterrupt:
        print("\n[INFO] Keyboard interrupt received — exiting.")

    finally:
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()

        elapsed = time.time() - start_time
        print(f"[DONE] Frames processed: {frame_count}")
        print(f"[DONE] Time: {elapsed:.1f}s ({frame_count / max(elapsed,1e-6):.2f} FPS)")
        print(f"[DONE] Output saved to: {args.output}")

# ------------------ RUN ------------------
if __name__ == "__main__":
    main()
