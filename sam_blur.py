import cv2
import numpy as np
import pickle
import torch
import time
import sys
from segment_anything import sam_model_registry, SamPredictor

video_path = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/video/Video2.mp4"        
tracker_data = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/tracking_data2.pkl"   
output_video = "final_output.mp4"
model_type = "vit_b"
chk_path = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/sam_vit_b_01ec64.pth"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on: {device}")

def apply_blur_effect(frame, mask):
    blurred_frame = cv2.GaussianBlur(frame, (21, 21), 0)
    
    # The mask from SAM 
    mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2)

    # Combine: Where mask is True, use original Frame. Where False, use Blurred Frame.
    output = np.where(mask_3d, frame, blurred_frame)
    return output

def main():
    # Load Tracking Data
    with open(tracker_data, 'rb') as f:
        tracking_boxes = pickle.load(f)
    print(f"Loaded tracking data for {len(tracking_boxes)} frames.")
    
    # Load SAM Model
    print("Loading SAM Model....")
    sam = sam_model_registry[model_type](checkpoint=chk_path)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    #Open Video
    cap = cv2.VideoCapture(video_path)

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # or 'XVID' if mp4v fails
    out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

    frame_idx = 0
    print("Starting Processing. Press 'q' to stop early.")

    #TIMER
    start_time = time.time()
    frame_idx = 0

    while True:
        frame = cap.read()

        if frame_idx >= len(tracking_boxes):
            break

        box = tracking_boxes[frame_idx]

        if box is not None:
            # SAM requires RGB images (OpenCV gives BGR)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            predictor.set_image(frame_rgb)
            input_box = np.array([box[0], box[1], box[0]+box[2], box[1]+box[3]])

            masks, _, _ = predictor.predict(
                point_coords=None,
                point_labels=None,
                box=input_box[None, :],
                multimask_output=False,
            )
            best_mask = masks[0]

            final_frame = apply_blur_effect(frame, best_mask)

        else:
            # If tracking failed, just blur everything (or keep original)
            print(f"Frame {frame_idx}: Tracking lost. Blurring full frame.")
            final_frame = cv2.GaussianBlur(frame, (21, 21), 0)

        out.write(final_frame)

        # Show progress
        cv2.imshow("Processing Output", final_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        print(f"Processed Frame {frame_idx}/{total_frames}", end='\r')
        frame_idx += 1

    # END TIMER
    end_time = time.time()
    total_time = end_time - start_time
    average_fps = frame_idx / total_time

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"\nProcessing Complete! Video saved as {output_video}")

    print("\n\n" + "="*30)
    print("      SAM PERFORMANCE DATA      ")
    print("="*30)
    print(f"Total Frames:   {frame_idx}")
    print(f"Total Time:     {total_time:.2f} seconds")
    print(f"Average Speed:  {average_fps:.2f} FPS")  
    print("="*30 + "\n")

if __name__ == "__main__":
    main()