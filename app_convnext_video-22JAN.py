import logging, time, cv2, numpy as np, torch, os
from ultralytics import YOLO
from flask import Flask, render_template, Response, jsonify, request
import timm 
from torchvision import transforms 
from werkzeug.utils import secure_filename 
import torch.nn.functional as F

# /media/gpu2080/Data/Cocoa2025/app/app_convnext_video-22JAN.py
# ------------------------------------------------------------------------------
# 0) GPU SETUP (เพิ่มใหม่)
# ------------------------------------------------------------------------------
# เช็คว่ามีการ์ดจอ NVIDIA หรือไม่
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"🚀 Processing Device: {device.upper()}")
if device == 'cuda':
    print(f" GPU Name: {torch.cuda.get_device_name(0)}")

# ------------------------------------------------------------------------------
# 1) CONFIG 
# ------------------------------------------------------------------------------
logging.getLogger("ultralytics").setLevel(logging.ERROR)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
if not os.path.exists(UPLOAD_FOLDER): os.makedirs(UPLOAD_FOLDER)

class_names_weight1 = {0: "เมล็ดสีม่วง", 1: "เมล็ดสีน้ำตาล"}
class_names_vit_defect = {0: "เมล็ดปกติ", 1: "เมล็ดงอก", 2: "เมล็ดสีเทาหินชนวน", 3: "เมล็ดขึ้นรา"}
class_names_vit_color = class_names_weight1.copy()

color_map_weight1 = { 0: (128, 0, 128), 1: (96, 164, 244) }
color_map_weight2 = { 0: (0, 255, 0), 1: (0, 255, 255), 2: (255, 0, 0), 3: (0, 0, 255) }

DESIRED_WIDTH, DESIRED_HEIGHT = 1280, 720

# ------------------------------------------------------------------------------
# 2) LOAD MODELS 
# ------------------------------------------------------------------------------
print("Loading Models...")

# (Path ของคุณ)
YOLO_COLOR_PATH = "/media/gpu2080/Data/Cocoa2025/runs/detect/save/yolo11l-aug/weights/best.pt"
YOLO_DEFECT_PATH = "/media/gpu2080/Data/Cocoa2025/runs/detect/save/Yolo11l-defect/weights/best.pt"

try:
    # YOLO จะโหลดลง GPU เองถ้ามี แต่เราส่ง device ไปย้ำได้
    model_yolo_color = YOLO(YOLO_COLOR_PATH)
    model_yolo_defect = YOLO(YOLO_DEFECT_PATH)
except Exception as e: print(f"Error YOLO: {e}")

VIT_COLOR_PATH  = "/media/gpu2080/Data/Cocoa2025/model_checkpoints/convnext_best__tiny_augmentation.pth"
VIT_DEFECT_PATH = "/media/gpu2080/Data/Cocoa2025/model_checkpoints/convnext_defect_best.pth"
BASE_CONVNEXT_MODEL = "convnext_tiny" 

image_processor = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)),
    transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

try:
    model_convnext_color = timm.create_model(BASE_CONVNEXT_MODEL, pretrained=False, num_classes=len(class_names_vit_color))
    model_convnext_defect = timm.create_model(BASE_CONVNEXT_MODEL, pretrained=False, num_classes=len(class_names_vit_defect))
    
    # โหลด Weights (map_location='cpu' ก่อนแล้วค่อยย้ายไป GPU จะปลอดภัยกว่า)
    model_convnext_color.load_state_dict(torch.load(VIT_COLOR_PATH, map_location='cpu'))
    model_convnext_defect.load_state_dict(torch.load(VIT_DEFECT_PATH, map_location='cpu'))
    
    # [สำคัญ] ย้ายโมเดลไปที่ GPU
    model_convnext_color.to(device)
    model_convnext_defect.to(device)
    
    model_convnext_color.eval()
    model_convnext_defect.eval()
    print("✅ Models Loaded Successfully on GPU!")
except Exception as e: print(f"Error ConvNeXt: {e}")

# ------------------------------------------------------------------------------
# 3) UTILITIES  
# ------------------------------------------------------------------------------
def detect_objects_single_frame(model, frame, conf_thres=0.45, iou_thres=0.35):
    # ส่ง device ไปให้ YOLO ด้วย
    result = model.predict(source=frame, conf=conf_thres, iou=iou_thres, verbose=False, device=device)[0]
    detections = []
    for box in result.boxes:
        detections.append({
            "class_id": int(box.cls.item()),
            "confidence": float(box.conf.item()),
            "bbox": box.xyxy[0].tolist()
        })
    return detections

def vit_predict(model, crop, class_dict):
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    
    # [สำคัญ] ย้าย Input Tensor ไปที่ GPU (.to(device))
    inputs = image_processor(rgb).unsqueeze(0).to(device)
    
    with torch.no_grad():
        logits = model(inputs)
        probs = F.softmax(logits, dim=1)
    
    top_p, top_class = probs.topk(1, dim=1)
    idx = top_class.item()
    conf = top_p.item() * 100
    return idx, class_dict.get(idx, str(idx)), conf

def vit_predict_batch(model, crops, class_dict, batch_size=64):
    """Batch prediction - ประมวลผลหลาย crops พร้อมกันใน GPU"""
    if not crops:
        return []
    
    all_results = []
    for i in range(0, len(crops), batch_size):
        batch_crops = crops[i:i+batch_size]
        tensors = []
        for crop in batch_crops:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            tensors.append(image_processor(rgb))
        
        batch_tensor = torch.stack(tensors).to(device)
        
        with torch.no_grad():
            logits = model(batch_tensor)
            probs = F.softmax(logits, dim=1)
        
        top_p, top_class = probs.topk(1, dim=1)
        for j in range(len(batch_crops)):
            idx = top_class[j].item()
            conf = top_p[j].item() * 100
            lbl = class_dict.get(idx, str(idx))
            all_results.append((idx, lbl, conf))
    
    return all_results

def draw_rect(img, bbox, color, thick=2, text=None):
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    if text:
        font_scale = 0.4; thickness = 1
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h + 5), color, -1)
        text_color = (255, 255, 255) if sum(color) < 400 else (0, 0, 0)
        cv2.putText(img, text, (x1, y1 + h + 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)

def check_grade(c1, c2, c3):
    th = [("พิเศษ", 3, 3, 2.5), ("ชั้น 1", 3, 5, 3), ("ชั้น 2", 4, 8, 5)]
    if c1 > 4 or c2 > 8 or c3 > 5: return "ตกเกรด"
    for g, m1, m2, m3 in th:
        if c1 <= m1 and c2 <= m2 and c3 <= m3: return g
    return "ตกเกรด"

# ------------------------------------------------------------------------------
# 4) FLASK & STATE
# ------------------------------------------------------------------------------
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

latest_detection = {"live1": {}, "live2": {}, "grade": {}}
prediction_mode = False
current_model_mode = 'combo'

# State Variables
cap = None
source_type = None      
static_frame = None     

def init_source():
    global cap, source_type, static_frame
    if cap is not None: cap.release()
    
    if source_type == 'webcam':
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened(): cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    elif source_type == 'image':
        cap = None

# ------------------------------------------------------------------------------
# 5) ROUTES
# ------------------------------------------------------------------------------
@app.route('/')
def index(): return render_template('index_video.html')

@app.route('/use_webcam', methods=['POST'])
def use_webcam():
    global source_type, prediction_mode
    source_type = 'webcam'; prediction_mode = False
    init_source()
    return jsonify({"status": "success"})

@app.route('/upload_image', methods=['POST'])
def upload_image():
    global source_type, static_frame, prediction_mode
    file = request.files.get('file')
    if file and file.filename != '':
        try:
            # 1. จัดการชื่อไฟล์ให้ปลอดภัย (รองรับกรณีชื่อภาษาไทยล้วน)
            filename = secure_filename(file.filename)
            if not filename:
                filename = f"img_{int(time.time())}.jpg"
            
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)
            
            # 2. ใช้ Numpy อ่านไฟล์เพื่อความปลอดภัยสูงสุด (ป้องกันบัค Path ภาษาไทย)
            file_bytes = np.fromfile(path, np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if img is not None:
                static_frame = cv2.resize(img, (DESIRED_WIDTH, DESIRED_HEIGHT))
                source_type = 'image'
                prediction_mode = False
                
                # ล้างข้อมูลการตรวจเก่าเพื่อให้หน้าเว็บรีเซ็ต
                latest_detection["grade"] = {}
                latest_detection["live1"] = {}
                latest_detection["live2"] = {}
                
                init_source()
                print(f"✅ Upload Success: {filename}")
                return jsonify({"status": "success", "file": filename})
            else:
                return jsonify({"status": "error", "message": "ไม่สามารถแปลงไฟล์รูปภาพได้"})
        except Exception as e:
            return jsonify({"status": "error", "message": f"Server Error: {str(e)}"})
            
    return jsonify({"status": "error", "message": "ไม่พบไฟล์ที่ส่งมา"})

@app.route('/toggle_prediction', methods=['POST'])
def toggle_prediction():
    global prediction_mode
    if source_type is None: return jsonify({"status": "error", "message": "No source"})
    prediction_mode = True
    return jsonify({"status": "active"})

@app.route('/exit_prediction', methods=['POST'])
def exit_prediction():
    global prediction_mode
    prediction_mode = False
    return jsonify({"status": "live mode resumed"})

@app.route('/set_model_mode', methods=['POST'])
def set_model_mode():
    global current_model_mode
    data = request.json
    current_model_mode = data.get('mode', 'combo')
    return jsonify({"status": "success", "mode": current_model_mode})

@app.route('/detection_data')
def detection_data():
    data = latest_detection.copy()
    data["mode"] = "Prediction" if prediction_mode else "Live"
    return jsonify(data)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# ------------------------------------------------------------------------------
# 6) MAIN LOGIC
# ------------------------------------------------------------------------------
def generate_frames():
    global prediction_mode, latest_detection, cap, source_type, current_model_mode, static_frame
    prev_time = time.time()

    while True:
        frame = None
        if source_type == 'webcam':
            if cap is None or not cap.isOpened():
                time.sleep(0.01); yield empty_frame(); continue
            ret, f = cap.read()
            if not ret: cap.release(); time.sleep(1); continue
            frame = cv2.rotate(f, cv2.ROTATE_180)
            frame = cv2.resize(frame, (DESIRED_WIDTH, DESIRED_HEIGHT))
        elif source_type == 'image':
            if static_frame is None:
                time.sleep(0.1); yield empty_frame(); continue
            frame = static_frame.copy()
        else:
            time.sleep(0.1); yield empty_frame("Please Select Source"); continue

        if not prediction_mode:
            # LIVE VIEW
            combo = np.hstack((frame, frame.copy()))
            fps = 1 / max(time.time() - prev_time, 1e-4); prev_time = time.time()
            mode_txt = "YOLO" if current_model_mode == 'yolo' else "COMBO"
            cv2.putText(combo, f"Mode: {mode_txt} | Src: {source_type.upper()}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            
            yield encode_frame(combo)
            time.sleep(0.03)

        else:
            # PREDICTION MODE
            frame_big = frame.copy()
            temp = frame_big.copy()
            cv2.putText(temp, "Processing...", (DESIRED_WIDTH//2-100, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 3)
            for _ in range(3): yield encode_frame(np.hstack((temp, temp.copy())))

            # [สำคัญ] ล้างค่าเวลาเก่าทิ้ง เพื่อให้หน้าเว็บรู้ว่าเริ่มนับใหม่
            latest_detection["grade"] = {}

            start_proc = time.time()
            frame1, cnt_color = frame_big.copy(), {}
            frame2, cnt_defect = frame_big.copy(), {}

            if current_model_mode == 'yolo':
                dets_color = detect_objects_single_frame(model_yolo_color, frame_big)
                for d in dets_color:
                    idx = d['class_id']; conf = d['confidence'] * 100
                    lbl = class_names_weight1.get(idx, str(idx))
                    cnt_color[lbl] = cnt_color.get(lbl,0)+1
                    draw_rect(frame1, d['bbox'], color_map_weight1.get(idx,(255,255,255)), 2, f"{int(conf)}%")
                
                dets_defect = detect_objects_single_frame(model_yolo_defect, frame_big)
                for d in dets_defect:
                    idx = d['class_id']; conf = d['confidence'] * 100
                    lbl = class_names_vit_defect.get(idx, str(idx))
                    cnt_defect[lbl] = cnt_defect.get(lbl,0)+1
                    draw_rect(frame2, d['bbox'], color_map_weight2.get(idx,(255,255,255)), 2, f"{int(conf)}%")
            else:
                # COMBO MODE (Batch Processing - GPU)
                dets = detect_objects_single_frame(model_yolo_color, frame_big)
                
                # เก็บ crops ทั้งหมดก่อน แล้วค่อย batch predict
                valid_indices = []
                crops_list = []
                for i, d in enumerate(dets):
                    x1,y1,x2,y2 = map(int, d["bbox"])
                    crop = frame_big[max(0,y1):y2, max(0,x1):x2]
                    if crop.size == 0: continue
                    valid_indices.append(i)
                    crops_list.append(crop)
                
                # Batch predict สี (1 forward pass แทน N ครั้ง)
                color_results = vit_predict_batch(model_convnext_color, crops_list, class_names_vit_color)
                for j, vi in enumerate(valid_indices):
                    idx, lbl, conf = color_results[j]
                    cnt_color[lbl] = cnt_color.get(lbl,0)+1
                    draw_rect(frame1, dets[vi]["bbox"], color_map_weight1.get(idx,(255,255,255)), 2, f"{int(conf)}%")
                
                # Batch predict ความผิดปกติ (1 forward pass แทน N ครั้ง)
                defect_results = vit_predict_batch(model_convnext_defect, crops_list, class_names_vit_defect)
                for j, vi in enumerate(valid_indices):
                    idx, lbl, conf = defect_results[j]
                    cnt_defect[lbl] = cnt_defect.get(lbl,0)+1
                    draw_rect(frame2, dets[vi]["bbox"], color_map_weight2.get(idx,(255,255,255)), 2, f"{int(conf)}%")

            total1 = sum(cnt_color.values()); total2 = sum(cnt_defect.values())
            if total2 > 0:
                c1 = 100 * cnt_defect.get("เมล็ดขึ้นรา", 0) / total2
                c3 = 100 * cnt_defect.get("เมล็ดงอก", 0) / total2
                c2 = 100 * (cnt_color.get("เมล็ดสีม่วง", 0) + cnt_defect.get("เมล็ดสีเทาหินชนวน", 0)) / total2
            else: c1, c2, c3 = 0, 0, 0
            
            grade = check_grade(c1, c2, c3)
            elapsed = round(time.time() - start_proc, 2)

            latest_detection["live1"] = {"Total": total1, "Counts": cnt_color}
            latest_detection["live2"] = {"Total": total2, "Counts": cnt_defect}
            latest_detection["grade"] = {"c1": round(c1,2), "c2": round(c2,2), "c3": round(c3,2), "grade": grade, "time_sec": elapsed}

            combo = np.hstack((frame1, frame2))
            cv2.putText(combo, f"RESULT (Time: {elapsed}s)", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
            
            while prediction_mode:
                if source_type is None: break
                yield encode_frame(combo)
                time.sleep(0.1)

def empty_frame(text="Waiting for Source..."):
    blank = np.zeros((DESIRED_HEIGHT, DESIRED_WIDTH, 3), dtype=np.uint8)
    cv2.putText(blank, text, (100, DESIRED_HEIGHT//2), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    return encode_frame(blank)

def encode_frame(img):
    ok, buf = cv2.imencode(".jpg", img)
    return (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)