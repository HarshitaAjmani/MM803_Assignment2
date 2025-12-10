import cv2
import time
from ultralytics import YOLO

# --- CONFIGURATION ---
VIDEO_PATH = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/video/Video1.mp4"   # <--- CHANGE THIS
OUTPUT_NAME = "yolo_output.mp4"

def run_yolo():
    # 1. Load a pretrained YOLOv8 Segmentation model
    # 'yolov8n-seg.pt' is the "Nano" version (Fastest)
    # 'yolov8m-seg.pt' is "Medium" (Better accuracy, slower)
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n-seg.pt') 

    # 2. Open Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # 3. Setup Output Writer
    out = cv2.VideoWriter(OUTPUT_NAME, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    print("Starting YOLO Processing...")
    start_time = time.time()
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # 4. Run YOLO Tracking & Segmentation
        # 'persist=True' tells YOLO to keep tracking objects between frames
        results = model.track(frame, persist=True, verbose=False)

        # 5. Plot results on the frame
        # This draws the mask and the box automatically
        annotated_frame = results[0].plot()

        out.write(annotated_frame)
        cv2.imshow("YOLO Output", annotated_frame)
        
        frame_count += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

   # --- END TIMER ---
    end_time = time.time()
    total_time = end_time - start_time
    average_fps = frame_count / total_time

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n--- YOLO Results ---")
    print(f"Processed {frame_count} frames in {total_time:.2f} seconds.")
    print(f"Average Speed: {average_fps:.2f} FPS")
    print(f"Output saved to {OUTPUT_NAME}")

    # --- PRINT STATS FOR YOUR REPORT ---
    print("\n\n" + "="*30)
    print("      YOLO PERFORMANCE DATA      ")
    print("="*30)
    print(f"Total Frames:   {frame_count}")
    print(f"Total Time:     {total_time:.2f} seconds")
    print(f"Average Speed:  {average_fps:.2f} FPS") # <--- COPY THIS NUMBER
    print("="*30 + "\n")

if __name__ == "__main__":
    run_yolo()