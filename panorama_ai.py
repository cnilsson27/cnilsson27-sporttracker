import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

# --- DINA INSTÄLLNINGAR ---
CAMERA_SOURCE = 5   # <--- ÄNDRA TILL NUMRET DU HITTADE I STEG 3!
MODEL_SIZE = 'yolov8m.pt' # Använd 'n' om det laggar, 'm' eller 'l' för bättre kvalitet.

# Panorama-mått (Måste matcha OBS)
INPUT_WIDTH = 3840
INPUT_HEIGHT = 1080

# Det vi vill sända ut (Vanlig HD)
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080

class SmoothCamera:
    """Hanterar mjuka rörelser (Cinematic feel)"""
    def __init__(self):
        self.x = INPUT_WIDTH // 2
        self.zoom = 0.5 # Starta med att visa 50% av bredden (1920px)
        
        # PID inställningar (Lek med dessa om kameran är för snabb/långsam)
        self.kp = 0.05  # Speed
        self.ki = 0.005 # Memory
        self.kd = 0.1   # Breaking
        self.integral = 0
        self.last_error = 0

    def update(self, target_x):
        # PID Logik
        error = target_x - self.x
        self.integral = max(min(self.integral + error, 50), -50)
        derivative = error - self.last_error
        
        movement = (error * self.kp) + (self.integral * self.ki) + (derivative * self.kd)
        self.x += movement
        self.last_error = error
        
        # Säkerhetsspärrar (så vi inte filmar utanför bilden)
        view_w = int(INPUT_WIDTH * self.zoom)
        min_x = view_w / 2
        max_x = INPUT_WIDTH - (view_w / 2)
        
        self.x = max(min_x, min(self.x, max_x))
        return int(self.x)

def main():
    print("--- STARTAR PANORAMA AI TRACKER ---")
    print(f"Ansluter till kamera index {CAMERA_SOURCE}...")
    
    # Ladda modellen
    model = YOLO(MODEL_SIZE)
    
    # Koppla till OBS Virtual Camera
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    # Tvinga API att begära panorama-upplösning
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, INPUT_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, INPUT_HEIGHT)
    
    cam = SmoothCamera()
    
    print("Kör! Tryck 'q' för att avsluta.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Ingen bild. Är OBS Virtuell Kamera startad?")
            break

        # 1. AI Detektion
        # Vi använder enbart klass 0 (person). conf=0.25 filtrerar skräp.
        results = model(frame, verbose=False, conf=0.25, classes=[0])[0]
        detections = sv.Detections.from_ultralytics(results)
        
        target_x = INPUT_WIDTH // 2 # Default till mitten

        if len(detections) > 0:
            # Hämta alla X-positioner
            x_all = detections.xyxy[:, 0] + (detections.xyxy[:, 2] - detections.xyxy[:, 0]) / 2
            
            # --- SMART LOGIK FÖR HANDBOLL ---
            # 1. Sortera spelarna
            x_sorted = np.sort(x_all)
            
            # 2. Ta bort de yttersta 20% (målvakter/hörnspelare som står still)
            # Detta kallas "Trimmed Mean"
            trim_count = int(len(x_sorted) * 0.2)
            if trim_count > 0 and len(x_sorted) > 3:
                core_players = x_sorted[trim_count:-trim_count]
            else:
                core_players = x_sorted
            
            # 3. Räkna ut medelvärdet av kärntruppen
            if len(core_players) > 0:
                target_x = np.mean(core_players)

        # 2. Beräkna kamerarörelse
        current_cam_x = cam.update(target_x)
        
        # 3. Beskär bilden (Den virtuella kameran)
        view_w = int(INPUT_WIDTH * cam.zoom)
        view_h = INPUT_HEIGHT
        
        x1 = int(current_cam_x - (view_w / 2))
        x1 = max(0, min(x1, INPUT_WIDTH - view_w))
        
        # Crop
        final_view = frame[0:view_h, x1:x1+view_w]
        
        # Skala om till 1080p för sändning
        broadcast_out = cv2.resize(final_view, (OUTPUT_WIDTH, OUTPUT_HEIGHT))
        
        # Visa resultatet
        cv2.imshow("AI BROADCAST (Skicka till OBS)", broadcast_out)
        
        if cv2.waitKey(1) == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()