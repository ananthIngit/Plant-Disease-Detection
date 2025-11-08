import cv2
import torch
from torchvision import transforms
from models.hybrid_model import HybridPlantNet
from utils.dataset_loader import get_class_names

# --- Configuration ---
MODEL_PATH = "hybrid_model.pth"
DATA_DIR = "data/PlantVillage"
# Fallback classes (used if get_class_names fails)
CLASSES_FALLBACK = ["Class 0", "Class 1", "Class 2"] 
# ---------------------

# --- Dynamic Class Loading ---
try:
    # Attempt to load classes from the dataset directory
    CLASSES = get_class_names(DATA_DIR)
    NUM_CLASSES = len(CLASSES)
except Exception:
    print(f"WARNING: Could not determine classes from {DATA_DIR}. Using fallback classes.")
    CLASSES = CLASSES_FALLBACK
    NUM_CLASSES = len(CLASSES_FALLBACK)

# --- Model Loading ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
try:
    model = HybridPlantNet(num_classes=NUM_CLASSES)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    model.to(DEVICE)
    print("Model loaded successfully.")
except FileNotFoundError:
    print(f"ERROR: Model file {MODEL_PATH} not found. Run train.py first.")
    exit()

# --- Preprocessing Transform ---
transform = transforms.Compose([
    transforms.ToPILImage(), 
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# --- Real-time Inference Loop ---
if __name__ == '__main__':
    cap = cv2.VideoCapture(0) # Open default webcam

    if not cap.isOpened():
        print("ERROR: Could not open video stream (Webcam).")
        exit()

    print("Starting real-time detection. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Preprocessing
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 
        input_tensor = transform(img_rgb).unsqueeze(0).to(DEVICE) 

        # Prediction
        with torch.no_grad():
            output = model(input_tensor)
            probabilities = torch.nn.functional.softmax(output, dim=1)
            pred_idx = torch.argmax(probabilities, dim=1).item()
            pred_class = CLASSES[pred_idx]

        # Visualization/Output
        cv2.putText(frame, f"Prediction: {pred_class}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("Leaf Disease Detection", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()