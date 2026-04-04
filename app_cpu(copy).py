import logging, time, cv2, numpy as np, torch, os , threading
from ultralytics import YOLO
from flask import Flask, render_template, Response, jsonify, request
import timm 
from torchvision import transforms 
from werkzeug.utils import secure_filename 
import torch.nn.functional as F

# ------------------------------------------------------------------------------
# 0) DEVICE SETUP (ปรับสำหรับ CPU โดยเฉพาะ)
# ------------------------------------------------------------------------------
device = torch.device('cpu')
# จำกัดจำนวน Thread สำหรับ PyTorch บน CPU เพื่อป้องกัน overhead และลดปัญหา CPU 100%
torch.set_num_threads(4) 
print(f"🚀 Processing Device: {device.type.upper()}")
print(f"⚙️ PyTorch CPU Threads: {torch.get_num_threads()}")
# ------------------------------------------------------------------------------

# 1) CONFIG 
# ------------------------------------------------------------------------------
logging.getLogger("ultralytics").setLevel(logging.ERROR)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
if not os.path.exists(UPLOAD_FOLDER): os.makedirs(UPLOAD_FOLDER)

class_names_weight1 = {0: "เมล็ดสีน้ำตาล", 1: "เมล็ดสีน้ำม่วง"}
class_names_vit_defect = {0: "เมล็ดปกติ", 1: "เมล็ดงอก", 2: "เมล็ดสีเทาหินชนวน", 3: "เมล็ดขึ้นรา"}
class_names_vit_color = class_names_weight1.copy()

color_map_weight1 = { 0: (96, 164, 244) , 1: (128, 0, 128) }
color_map_weight2 = { 0: (0, 255, 0), 1: (0, 255, 255), 2: (255, 0, 0), 3: (0, 0, 255) }

DESIRED_WIDTH, DESIRED_HEIGHT = 1280, 720

# ------------------------------------------------------------------------------
# 2) LOAD MODELS 
# ------------------------------------------------------------------------------
print("Loading Models...")

YOLO_COLOR_PATH = r"D:\Chula\Senior_Project\annotation\weight\color\best_v11l-aug_color_merge_new_old_data.pt"
YOLO_DEFECT_PATH = r"D:\Chula\Senior_Project\annotation\weight\defect\best_v11s_defect_merge_new_old_data.pt"

try:
    model_yolo_color = YOLO(YOLO_COLOR_PATH)
    model_yolo_defect = YOLO(YOLO_DEFECT_PATH)
except Exception as e: print(f"Error YOLO: {e}")

VIT_COLOR_PATH  = r"D:\Chula\Senior_Project\Phase_d03_best.pth"
VIT_DEFECT_PATH = r"D:\Chula\Senior_Project\Phase3_WD0.25_best.pth"
BASE_CONVNEXT_MODEL = "convnext_tiny" 

image_processor = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)),
    transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

try:
    model_convnext_color = timm.create_model(BASE_CONVNEXT_MODEL, pretrained=False, num_classes=len(class_names_vit_color))
    model_convnext_defect = timm.create_model(BASE_CONVNEXT_MODEL, pretrained=False, num_classes=len(class_names_vit_defect))
    
    model_convnext_color.load_state_dict(torch.load(VIT_COLOR_PATH, map_location='cpu'))
    model_convnext_defect.load_state_dict(torch.load(VIT_DEFECT_PATH, map_location='cpu'))
    
    model_convnext_color.to(device)
    model_convnext_defect.to(device)
    
    model_convnext_color.eval()
    model_convnext_defect.eval()
    print("✅ Models Loaded Successfully on CPU!")
except Exception as e: print(f"Error ConvNeXt: {e}")

# ------------------------------------------------------------------------------
# 3) UTILITIES  
# ------------------------------------------------------------------------------
def detect_objects_single_frame(model, frame, conf_thres=0.45, iou_thres=0.35):
    result = model.predict(source=frame, conf=conf_thres, iou=iou_thres, verbose=False, device=device)[0]
    detections = []
    for box in result.boxes:
        detections.append({
            "class_id": int(box.cls.item()),
            "confidence": float(box.conf.item()),
            "bbox": box.xyxy[0].tolist()
        })
    return detections

def vit_predict_batch(model, crops, class_dict, batch_size=32):
    # ปรับลด batch_size ลงเล็กน้อยให้เหมาะกับ CPU memory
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

latest_detection = {"live1": {}, "live2": {}, "grade": {}, "profiling": {}}
prediction_mode = False
current_model_mode = 'combo'

cap = None
source_type = None      
static_frame = None     
is_processing = False
processed_frame = None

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

# ... [KEEP YOUR EXISTING ROUTES: /, /use_webcam, /upload_image, /toggle_prediction, /exit_prediction, /set_model_mode] ...
# (ละ route เดิมไว้เพื่อให้โค้ดกระชับ คุณสามารถใช้ของเดิมในส่วนนี้ได้เลยครับ)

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
            filename = secure_filename(file.filename)
            if not filename: filename = f"img_{int(time.time())}.jpg"
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if img is not None:
                static_frame = cv2.resize(img, (DESIRED_WIDTH, DESIRED_HEIGHT))
                path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                cv2.imwrite(path, static_frame) 
                
                source_type = 'image'; prediction_mode = False
                latest_detection["grade"] = {}
                latest_detection["live1"] = {}
                latest_detection["live2"] = {}
                latest_detection["profiling"] = {}
                init_source()
                return jsonify({"status": "success", "file": filename})
            else:
                return jsonify({"status": "error", "message": "ไม่สามารถแปลงไฟล์รูปภาพได้"})
        except Exception as e:
            return jsonify({"status": "error", "message": f"Server Error: {str(e)}"})
    return jsonify({"status": "error", "message": "ไม่พบไฟล์ที่ส่งมา"})

@app.route('/toggle_prediction', methods=['POST'])
def toggle_prediction():
    global prediction_mode, is_processing, processed_frame
    if source_type is None: return jsonify({"status": "error", "message": "No source"})
    prediction_mode = True; is_processing = False; processed_frame = None
    return jsonify({"status": "active"})

@app.route('/exit_prediction', methods=['POST'])
def exit_prediction():
    global prediction_mode, is_processing, processed_frame
    prediction_mode = False; is_processing = False; processed_frame = None
    return jsonify({"status": "live mode resumed"})

@app.route('/set_model_mode', methods=['POST'])
def set_model_mode():
    global current_model_mode
    current_model_mode = request.json.get('mode', 'combo')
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
# 6) MAIN LOGIC (เพิ่มการจับเวลาใน Pipeline)
# ------------------------------------------------------------------------------
def process_ai_background(frame_big, mode):
    global is_processing, processed_frame, latest_detection
    
    try:
        t_start_total = time.time()
        
        # --- 1. Initialization & Prep ---
        t0 = time.time()
        frame1, cnt_color = frame_big.copy(), {}
        frame2, cnt_defect = frame_big.copy(), {}
        t_prep = time.time() - t0
        
        # ตัวแปรเก็บเวลาเริ่มต้น
        t_yolo = 0.0
        t_crop = 0.0
        t_vit = 0.0
        t_logic = 0.0
        t_render = 0.0
        t_render_start = 0.0

        if mode == 'yolo':
            # --- 2. YOLO Inference ---
            t1 = time.time()
            dets_color = detect_objects_single_frame(model_yolo_color, frame_big)
            dets_defect = detect_objects_single_frame(model_yolo_defect, frame_big)
            t_yolo = time.time() - t1
            
            # --- Rendering Setup (YOLO) ---
            t_render_start = time.time()
            for d in dets_color:
                idx = d['class_id']; conf = d['confidence'] * 100
                lbl = class_names_weight1.get(idx, str(idx))
                cnt_color[lbl] = cnt_color.get(lbl,0)+1
                draw_rect(frame1, d['bbox'], color_map_weight1.get(idx,(255,255,255)), 2, f"{int(conf)}%")
            
            for d in dets_defect:
                idx = d['class_id']; conf = d['confidence'] * 100
                lbl = class_names_vit_defect.get(idx, str(idx))
                cnt_defect[lbl] = cnt_defect.get(lbl,0)+1
                draw_rect(frame2, d['bbox'], color_map_weight2.get(idx,(255,255,255)), 2, f"{int(conf)}%")
                
        else:
            # COMBO MODE
            # --- 2. YOLO Detection ---
            t1 = time.time()
            dets = detect_objects_single_frame(model_yolo_color, frame_big)
            t_yolo = time.time() - t1

            # --- 3. Image Cropping ---
            t2 = time.time()
            valid_indices = []
            crops_list = []
            for i, d in enumerate(dets):
                x1,y1,x2,y2 = map(int, d["bbox"])
                crop = frame_big[max(0,y1):y2, max(0,x1):x2]
                if crop.size == 0: continue
                valid_indices.append(i)
                crops_list.append(crop)
            t_crop = time.time() - t2
            
            # --- 4. ConvNeXt Batch Inference ---
            t3 = time.time()
            import concurrent.futures
            
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                future_color = executor.submit(vit_predict_batch, model_convnext_color, crops_list, class_names_vit_color)
                future_defect = executor.submit(vit_predict_batch, model_convnext_defect, crops_list, class_names_vit_defect)
                
                color_results = future_color.result()
                defect_results = future_defect.result()
                
            t_vit = time.time() - t3

            # --- Rendering Setup (Combo) ---
            t_render_start = time.time()
            for j, vi in enumerate(valid_indices):
                idx_c, lbl_c, conf_c = color_results[j]
                cnt_color[lbl_c] = cnt_color.get(lbl_c,0)+1
                draw_rect(frame1, dets[vi]["bbox"], color_map_weight1.get(idx_c,(255,255,255)), 2, f"C:{int(conf_c)}%")
                
                idx_d, lbl_d, conf_d = defect_results[j]
                cnt_defect[lbl_d] = cnt_defect.get(lbl_d,0)+1
                draw_rect(frame2, dets[vi]["bbox"], color_map_weight2.get(idx_d,(255,255,255)), 2, f"D:{int(conf_d)}%")

        # --- 5. Grading Logic ---
        t_logic_start = time.time()
        total1 = sum(cnt_color.values()); total2 = sum(cnt_defect.values())
        if total2 > 0:
            c1 = 100 * cnt_defect.get("เมล็ดขึ้นรา", 0) / total2
            c3 = 100 * cnt_defect.get("เมล็ดงอก", 0) / total2
            c2 = 100 * (cnt_color.get("เมล็ดสีม่วง", 0) + cnt_defect.get("เมล็ดสีเทาหินชนวน", 0)) / total2
        else: c1, c2, c3 = 0, 0, 0
        
        grade = check_grade(c1, c2, c3)
        t_logic = time.time() - t_logic_start

        # --- 6. Final Rendering & Output ---
        # นับเวลา Render รวมกับการวาด Bounding Box ด้านบน
        combo = np.hstack((frame1, frame2))
        
        total_time = time.time() - t_start_total
        t_render = time.time() - t_render_start
        
        # บันทึกลลง Metadata ส่งให้ Frontend JSON
        latest_detection["profiling"] = {
            "prep_sec": round(t_prep, 4),
            "yolo_sec": round(t_yolo, 4),
            "crop_sec": round(t_crop, 4),
            "vit_sec": round(t_vit, 4),
            "logic_sec": round(t_logic, 4),
            "render_sec": round(t_render, 4),
            "total_sec": round(total_time, 4)
        }
        
        latest_detection["live1"] = {"Total": total1, "Counts": cnt_color}
        latest_detection["live2"] = {"Total": total2, "Counts": cnt_defect}
        latest_detection["grade"] = {"c1": round(c1,2), "c2": round(c2,2), "c3": round(c3,2), "grade": grade}

        # วาด Text สรุปเวลาแบบละเอียดลงบนภาพมุมซ้ายบน
        overlay_y = 40
        cv2.putText(combo, f"DETAILED PROFILING (CPU)", (20, overlay_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.putText(combo, f"1. Prep:      {round(t_prep, 3)}s", (20, overlay_y+30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(combo, f"2. YOLO:      {round(t_yolo, 3)}s", (20, overlay_y+55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(combo, f"3. Crop:      {round(t_crop, 3)}s", (20, overlay_y+80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(combo, f"4. ConvNeXt:  {round(t_vit, 3)}s", (20, overlay_y+105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(combo, f"5. Logic:     {round(t_logic, 3)}s", (20, overlay_y+130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(combo, f"6. Render:    {round(t_render, 3)}s", (20, overlay_y+155), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        cv2.putText(combo, f"TOTAL TIME:   {round(total_time, 3)}s", (20, overlay_y+190), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        processed_frame = combo 
        
    except Exception as e:
        print(f"❌ Error: {e}")
        processed_frame = np.hstack((frame_big, frame_big))
    finally:
        is_processing = False

# ... [KEEP YOUR EXISTING generate_frames, empty_frame, encode_frame, if __name__ == "__main__":] ...
# (ส่วนล่างสุดคงเดิมได้เลยครับ)

def generate_frames():
    global prediction_mode, latest_detection, cap, source_type, current_model_mode, static_frame
    global is_processing, processed_frame
    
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
            mode_txt = "YOLO" if current_model_mode == 'yolo' else "COMBO"
            cv2.putText(combo, f"Mode: {mode_txt} | Src: {source_type.upper()}", (20,40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            yield encode_frame(combo)
            time.sleep(0.03)

        else:
            # PREDICTION MODE
            if not is_processing and processed_frame is None:
                # เริ่มให้ AI ทำงานเบื้องหลัง (ทำงานแค่ครั้งเดียว)
                is_processing = True
                latest_detection["grade"] = {}
                frame_to_process = frame.copy()
                threading.Thread(target=process_ai_background, args=(frame_to_process, current_model_mode)).start()

            if is_processing:
                # ระหว่างรอ AI คิด ส่งภาพนี้ไปเลี้ยง Browser ไม่ให้หลุด
                temp = frame.copy()
                cv2.putText(temp, "AI is Analyzing... Please Wait", (DESIRED_WIDTH//2-200, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,165,255), 3)
                yield encode_frame(np.hstack((temp, temp.copy())))
                time.sleep(0.1) # ส่งภาพทุกๆ 0.1 วินาที
                
            elif processed_frame is not None:
                # เมื่อ AI คิดเสร็จแล้ว ให้ส่งภาพผลลัพธ์โชว์ค้างไว้
                yield encode_frame(processed_frame)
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
    