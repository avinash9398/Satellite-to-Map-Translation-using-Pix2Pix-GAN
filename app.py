import os
import json
import base64
import threading
from io import BytesIO
import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from model import UNetGenerator
from generate_samples import generate_pair, build_dataset
from train import run_training

# Initialize directories
os.makedirs("static", exist_ok=True)
os.makedirs("static/samples", exist_ok=True)
os.makedirs("weights", exist_ok=True)

# Generate sample files for the interactive playground if they are missing
def populate_samples():
    for i in range(1, 4):
        sat_path = f"static/samples/sat_{i}.png"
        map_path = f"static/samples/map_{i}.png"
        if not os.path.exists(sat_path) or not os.path.exists(map_path):
            sat, map_val = generate_pair()
            # Convert BGR (OpenCV) to RGB for PIL saving
            sat_rgb = cv2_to_pil(sat)
            map_rgb = cv2_to_pil(map_val)
            sat_rgb.save(sat_path)
            map_rgb.save(map_path)

def cv2_to_pil(img):
    # Convert OpenCV image to RGB PIL Image
    rgb = cv2_to_rgb(img)
    return Image.fromarray(rgb)

def cv2_to_rgb(img):
    import cv2
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Threading control for training
training_thread = None
stop_requested = False
training_lock = threading.Lock()

app = FastAPI(title="Satellite-to-Map Translation Server")

# Enable CORS for convenience
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize generator model globally
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
generator_model = UNetGenerator().to(device)
model_loaded = False

def load_generator_weights():
    global model_loaded
    weights_path = "weights/generator_latest.pth"
    if os.path.exists(weights_path):
        try:
            # Load weights
            state_dict = torch.load(weights_path, map_location=device)
            generator_model.load_state_dict(state_dict)
            generator_model.eval()
            model_loaded = True
            print("Successfully loaded generator weights for inference.")
        except Exception as e:
            print("Could not load generator weights:", e)
    else:
        print("No pre-trained weights found. Running inference with randomly initialized weights.")
        generator_model.eval()

# Load weights on startup
@app.on_event("startup")
def startup_event():
    # Try importing OpenCV to create sample pictures
    try:
        populate_samples()
    except Exception as e:
        print("Failed to auto-populate samples on startup (probably OpenCV missing):", e)
    load_generator_weights()

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/", response_class=HTMLResponse)
def read_index():
    # Serve index.html template from templates folder
    template_path = os.path.join("templates", "index.html")
    if os.path.exists(template_path):
        with open(template_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h3>Error: templates/index.html not found!</h3>")

@app.post("/api/translate")
async def translate_image(file: UploadFile = File(...)):
    """
    Accepts a satellite image, feeds it to the Generator,
    and returns the predicted map representation.
    """
    global model_loaded
    try:
        # 1. Load weights dynamically in case a new model was trained
        load_generator_weights()
        
        # 2. Read and preprocess uploaded image
        contents = await file.read()
        pil_img = Image.open(BytesIO(contents)).convert("RGB").resize((256, 256))
        
        # Transform image to PyTorch tensor
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        input_tensor = transform(pil_img).unsqueeze(0).to(device) # Shape: (1, 3, 256, 256)
        
        # 3. Model Inference
        with torch.no_grad():
            output_tensor = generator_model(input_tensor).squeeze(0) # Shape: (3, 256, 256)
            
        # 4. Denormalize and convert output to Base64 image
        out_arr = output_tensor.cpu().numpy()
        out_arr = np.transpose(out_arr, (1, 2, 0)) # H,W,C
        out_arr = (out_arr * 0.5 + 0.5) * 255.0     # Denormalize
        out_arr = np.clip(out_arr, 0, 255).astype(np.uint8)
        
        out_pil = Image.fromarray(out_arr)
        
        # Save PIL to byte buffer
        buffered = BytesIO()
        out_pil.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        
        return JSONResponse({
            "success": True,
            "map_image": f"data:image/png;base64,{img_str}",
            "weights_used": "weights/generator_latest.pth" if model_loaded else "Random Initialized Weights"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

# Asynchronous training helper
def background_training_task(epochs, batch_size, lr, lambda_l1):
    global stop_requested
    try:
        # Generate dataset if it does not exist
        if not os.path.exists("data/train"):
            build_dataset("data", num_train=80, num_val=10)
            
        def check_stop():
            return stop_requested
            
        run_training(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            lambda_l1=lambda_l1,
            data_dir="data",
            stop_signal_check=check_stop
        )
    except Exception as e:
        print("Training thread encountered an error:", e)
        with open("training_status.json", "w") as f:
            json.dump({"status": "error", "error_message": str(e)}, f)

@app.post("/api/train/start")
def start_training(config: dict = None):
    """
    Triggers model training in a separate thread.
    """
    global training_thread, stop_requested
    
    with training_lock:
        # Check if already training
        status_file = "training_status.json"
        if os.path.exists(status_file):
            try:
                with open(status_file, "r") as f:
                    curr_status = json.load(f)
                    if curr_status.get("status") in ["training", "started"]:
                        return JSONResponse({"success": False, "message": "Training is already in progress!"})
            except Exception:
                pass # Continue if file is corrupt
                
        # Parse hyperparameters
        config = config or {}
        epochs = int(config.get("epochs", 10))
        batch_size = int(config.get("batch_size", 4))
        lr = float(config.get("lr", 0.0002))
        lambda_l1 = float(config.get("lambda_l1", 100.0))
        
        # Reset stop flag and start thread
        stop_requested = False
        training_thread = threading.Thread(
            target=background_training_task,
            args=(epochs, batch_size, lr, lambda_l1),
            daemon=True
        )
        training_thread.start()
        
        return JSONResponse({"success": True, "message": "Training started successfully in background thread."})

@app.post("/api/train/stop")
def stop_training():
    """
    Aborts the current training run.
    """
    global stop_requested
    stop_requested = True
    return JSONResponse({"success": True, "message": "Stop signal sent to the trainer."})

@app.get("/api/train/status")
def get_training_status():
    """
    Reads the latest training progress from training_status.json.
    """
    status_file = "training_status.json"
    if os.path.exists(status_file):
        try:
            with open(status_file, "r") as f:
                data = json.load(f)
            return JSONResponse(data)
        except Exception:
            return JSONResponse({"status": "idle", "message": "Waiting for training logs..."})
    else:
        return JSONResponse({"status": "idle", "message": "No training runs initiated yet."})

@app.get("/api/samples")
def get_sample_list():
    """
    Returns lists of sample satellite and map images.
    """
    samples = []
    for i in range(1, 4):
        samples.append({
            "id": i,
            "sat": f"/static/samples/sat_{i}.png",
            "map": f"/static/samples/map_{i}.png"
        })
    return JSONResponse({"samples": samples})

# Running the app locally
if __name__ == "__main__":
    import uvicorn
    # Trigger uvicorn server on port 8000
    uvicorn.run(app, host="127.0.0.1", port=8000)
