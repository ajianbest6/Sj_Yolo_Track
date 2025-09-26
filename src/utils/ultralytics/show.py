from ultralytics import YOLO

# Load a model
model = YOLO(r'E:\Desktop\YOLOv11\ultralytics-main\runs\detect\train45\weights\best.pt')  # pretrained YOLO11n model

img = r'E:\Desktop\ultralytics-main\datasets\Photovoltaic_detects\test\images\crop_jpg.rf.e97f5880d1942127dc9b779d0755e920.jpg'
# Run batched inference on a list of images
results = model(img)  # return a list of Results objects

# Process results list
for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    result.show()  # display to screen
    # result.save(filename=r'E:\Desktop\ultralytics-main\imgs\11.jpg')  # save to disk