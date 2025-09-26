import supervision as sv
from trackers import SORTTracker
from ultralytics import YOLO

tracker = SORTTracker()
model = YOLO("/home/h/SJ_PROJECTS/source/model/yolo11m.pt")
annotator = sv.LabelAnnotator(text_position=sv.Position.CENTER)

def callback(frame, _):
    result = model(frame)[0]
    detections = sv.Detections.from_ultralytics(result)
    detections = tracker.update(detections)
    return annotator.annotate(frame, detections, labels=detections.tracker_id)

sv.process_video(
    source_path="/home/h/SJ_PROJECTS/src/supervision/people-walking.mp4",
    target_path="/home/h/SJ_PROJECTS/src/trackers/test/output.mp4",
    callback=callback,
)