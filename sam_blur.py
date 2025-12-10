import cv2
import numpy as np
import pickle
import torch
import time
import sys
from segment_anything import sam_model_registry, SamPredictor

# --- CONFIGURATION ---
VIDEO_PATH = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/video/Video2.mp4"        # <--- CHANGE THIS
TRACKER_DATA = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/tracking_data2.pkl"   # File from Step 1
OUTPUT_VIDEO = "final_output.mp4"    # Name of the result video
MODEL_TYPE = "vit_b"
CHECKPOINT_PATH = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/sam_vit_b_01ec64.pth"

# Setup Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")

def apply_blur_effect(frame, mask):
    # 1. Create a blurred version of the entire frame
    # (21, 21) is the blur kernel size. Increase for stronger blur.
    blurred_frame = cv2.GaussianBlur(frame, (21, 21), 0)
    
    # 2. The mask from SAM is True/False. Convert to 0 or 255 (uint8)
    # We expand dimensions to match the 3 color channels of the image
    mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

    # 3. Combine: Where mask is True, use original Frame. Where False, use Blurred Frame.
    output = np.where(mask_3d, frame, blurred_frame)
    return output

def main():
    # 1. Load Tracking Data
    try:
        with open(TRACKER_DATA, 'rb') as f:
            tracking_boxes = pickle.load(f)
        print(f"Loaded tracking data for {len(tracking_boxes)} frames.")
    except FileNotFoundError:
        print("Error: tracking_data.pkl not found. Run Step 1 first!")
        return

    # 2. Load SAM Model
    print("Loading SAM Model... (This takes a few seconds)")
    sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    # 3. Open Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error opening video.")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 4. Setup Output Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # or 'XVID' if mp4v fails
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    frame_idx = 0
    print("Starting Processing. Press 'q' to stop early.")

    # --- START TIMER ---
    start_time = time.time()
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx >= len(tracking_boxes):
            break

        # Get the box for this frame from Step 1
        box = tracking_boxes[frame_idx]

        if box is not None:
            # SAM requires RGB images (OpenCV gives BGR)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # --- THE HEAVY PART: ENCODE IMAGE ---
            predictor.set_image(frame_rgb)

            # SAM requires box as numpy array [x_min, y_min, x_max, y_max]
            # Our box is [x, y, w, h], so we convert it
            input_box = np.array([box[0], box[1], box[0]+box[2], box[1]+box[3]])

            # --- PREDICT MASK ---
            masks, _, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box[None, :],
                multimask_output=False,
            )
            # We get the best mask (index 0)
            best_mask = masks[0]

            # --- APPLY EFFECT ---
            final_frame = apply_blur_effect(frame, best_mask)
            
            # Draw the box just to see it (Optional - remove if you want clean output)
            # x, y, w, h = box
            # cv2.rectangle(final_frame, (x, y), (x+w, y+h), (0, 255, 0), 1)

        else:
            # If tracking failed, just blur everything (or keep original)
            print(f"Frame {frame_idx}: Tracking lost. Blurring full frame.")
            final_frame = cv2.GaussianBlur(frame, (21, 21), 0)

        # Write to file
        out.write(final_frame)
        
        # Show progress
        cv2.imshow("Processing Output", final_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        print(f"Processed Frame {frame_idx}/{total_frames}", end='\r')
        frame_idx += 1

    # --- END TIMER ---
    end_time = time.time()
    total_time = end_time - start_time
    average_fps = frame_idx / total_time

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\nProcessing Complete! Video saved as {OUTPUT_VIDEO}")

    print("\n\n" + "="*30)
    print("      SAM PERFORMANCE DATA      ")
    print("="*30)
    print(f"Total Frames:   {frame_idx}")
    print(f"Total Time:     {total_time:.2f} seconds")
    print(f"Average Speed:  {average_fps:.2f} FPS")  # <--- COPY THIS NUMBER
    print("="*30 + "\n")

if __name__ == "__main__":
    main()