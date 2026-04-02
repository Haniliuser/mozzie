import modal

yolo_image = modal.Image.debian_slim(python_version="3.10").apt_install("python3-opencv").pip_install("ultralytics", "opencv-python")

app = modal.App()

vol = modal.Volume.from_name("runs", create_if_missing=True)

YOLO_DATASET = "data/yolo_datasets/01uninfmoswell"

@app.function(
    image=yolo_image, 
    gpu="any", 
    mounts=[modal.Mount.from_local_dir(YOLO_DATASET, remote_path="/root/datasets/yolo"), 
        modal.Mount.from_local_file("training/modal.yaml", remote_path="/root/modal.yaml")],
    volumes={"/root/runs": vol}
)
def train():
    from ultralytics import YOLO
    import os

    model = YOLO('yolo11n.pt')
    print("test")
    print(os.listdir("."))
    print(os.getcwd())
    train_res = model.train(data="modal.yaml", epochs=100, device='cuda')