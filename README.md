# MM803_Assignment2
Assignment 2: Object Segmentation and Tracking 

  

gitHub_repo link: https://github.com/HarshitaAjmani/MM803_Assignment2 



Name: Harshita Ajmani
ccid: ajmani

  

## Overview 

This project implements a video processing pipeline that performs object segmentation and tracking across frames. It utilizes a **Single Object Tracker (CSRT)** to guide the **Segment Anything Model (SAM)** for high-quality segmentation. Additionally, it implements **YOLOv8** as a secondary model for performance comparison. 

  

## 1. Environment Setup and Dependencies 

To run this code, you need a Python environment with PyTorch and OpenCV installed. 

  

**Required Libraries:** 

Run the following command to install all dependencies: 

```bash 

pip install torch torchvision 

pip install opencv-python opencv-contrib-python 

pip install segment-anything 

pip install ultralytics 

``` 

  

## 2. To Run the code 

This assignment has three separate Python scripts to handle tracking, SAM segmentation, and the comparative YOLO model. 

  

### 1. tracking.py 

Step 1: Target Selection & Tracking 

This script initializes the pipeline by allowing the user to select a target object on the first frame. It then employs a Single Object Tracker (CSRT) to track the object's bounding box throughout the video 

  

Command: python tracking.py 

Output: Generates a file named tracking_data.pkl containing the coordinates for every frame. 

  

### 2. sam_blur.py 

Step 2: SAM Segmentation & Blur 

This script takes the tracking coordinates from the previous step and feeds them into the Segment Anything Model (SAM) as prompts. It generates a high-quality segmentation mask for each frame and applies a background blur effect while keeping the target object in color. 

  

Command: python sam_blur.py 

Output: Saves the final processed video as final_output.mp4. 

  

### 3. using_yolo.py 

Step 3: Comparison Model 

This script implements the second segmentation model using YOLOv8-seg. It performs simultaneous detection, tracking, and segmentation in real-time to provide a performance baseline for comparison against SAM. 

  

Command: python using_yolo.py 

Output: Saves the comparison video as yolo_output.mp4. 

  

These python files are executed for both the vidos seperstely. 

  

  

## 3. Pretrained Model Download Links 

Download the following model weights and place them in the project directory before running the code. 

  

1. Segment Anything Model (SAM) - ViT-B 

The "Base" version of the ViT backbone, chosen for its balance of speed and accuracy on the available hardware. 

  

Download Link: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth 

  

2. YOLOv8 (Nano) 

The "Nano" version of YOLOv8-seg, optimized for extreme speed. 

  

Download Link: No manual download required. The ultralytics library will automatically download yolov8n-seg.pt    

  

  

## References 

1. Segment Anything Model (SAM): 

Kirillov, A., et al. (2023). Segment Anything. https://segment-anything.com/ 

GitHub Repository: facebookresearch/segment-anything 

  

2. YOLOv8 (Ultralytics): 

  Jocher, G., et al. (2023). Ultralytics YOLO. https://github.com/ultralytics/ultralytics 

  

3.OpenCV Library: 

OpenCV Documentation (Object Tracking API). https://docs.opencv.org/ 
