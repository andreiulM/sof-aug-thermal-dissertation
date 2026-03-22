from ultralytics import YOLO

def train_hit_uav():
    print("Initializing YOLOv26-Small Training on HIT-UAV...")
    
    model = YOLO("yolo26s.pt")

    results = model.train(
        data="hit_uav.yaml",
        epochs=150,
        imgsz=640,
        batch=32,
        device=0,
        name="yolo26s_hit_uav_person",
        patience=30
    )
    
    print("\nTraining complete!")
    print(f"Model weights are saved at: {results.save_dir}/weights/best.pt")

if __name__ == "__main__":
    train_hit_uav()
