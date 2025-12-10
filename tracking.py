import cv2
import numpy as np
import pickle  
# pickle is usde to save the tracking data

video_path1 = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/video/Video1.mp4"
video_path2 = "D:/Alberta/UofA/Fall 2025/MM803/assignment2/a2/video/Video2.mp4"

tracker_dataFile = "tracking_data2.pkl"

def perform_tracking():
    cap = cv2.VideoCapture(video_path2) #Open Video
    ret, frame = cap.read() #Read First Frame & Select Object
        
    print("Step 1: Draw a box around the object and press ENTER.")
    bbox = cv2.selectROI("Select Object", frame, False)
    cv2.destroyWindow("Select Object")
    
    #Initialize Tracker 
    tracker = cv2.legacy.TrackerCSRT_create()
    tracker.init(frame, bbox)

    all_boxes = []
    all_boxes.append(bbox)
    
    print("Tracker running....")
    
    while True:
        ret, frame = cap.read()
        
        # --- CRITICAL FIX: STOP IF FRAME IS EMPTY ---
        if not ret or frame is None:
            print("End of video reached.")
            break

        success, box = tracker.update(frame)
        
        if success:
            box = tuple(map(int, box)) #int conversion
            all_boxes.append(box)
            
            p1 = (int(box[0]), int(box[1]))
            p2 = (int(box[0] + box[2]), int(box[1] + box[3]))
            cv2.rectangle(frame, p1, p2, (0, 255, 0), 2)
        else:
            all_boxes.append(None) # Lost tracking
            
        if frame is not None and frame.shape[0] > 0 and frame.shape[1] > 0:
            cv2.imshow("Tracking", frame)
            
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()
    
    # Save the data 
    with open(tracker_dataFile, 'wb') as f:
        pickle.dump(all_boxes, f)
        
    print(f"Tracking Complete. Processed {len(all_boxes)} frames.")
    print(f"Boxes saved to {tracker_dataFile}")

if __name__ == "__main__":
    perform_tracking()