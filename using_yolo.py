import cv2
import time
from ultralytics import YOLO

video_path = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/MM803_Assignment2/video/Video2.mp4"
output_name = "yolo_output_video2.mp4"

def run_yolo():
    print("Loading YOLOv8 model...")
    model = YOLO('yolov8n-seg.pt') 

    #Open Video
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    #Output Writer
    out = cv2.VideoWriter(output_name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    print("Starting YOLO Processing...")
    start_time = time.time()
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO Tracking & Segmentation
        results = model.track(frame, persist=True, verbose=False)

        # Plot results on the frame
        annotated_frame = results[0].plot()

        out.write(annotated_frame)
        cv2.imshow("YOLO Output", annotated_frame)
        
        frame_count += 1
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    end_time = time.time()
    total_time = end_time - start_time
    average_fps = frame_count / total_time

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\n--- YOLO Results ---")
    print(f"Processed {frame_count} frames in {total_time:.2f} seconds.")
    print(f"Average Speed: {average_fps:.2f} FPS")
    print(f"Output saved to {output_name}")

    print("\n\n" + "="*30)
    print("      YOLO PERFORMANCE DATA      ")
    print("="*30)
    print(f"Total Frames:   {frame_count}")
    print(f"Total Time:     {total_time:.2f} seconds")
    print(f"Average Speed:  {average_fps:.2f} FPS")
    print("="*30 + "\n")

if __name__ == "__main__":
    run_yolo()