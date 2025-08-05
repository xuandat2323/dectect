import cv2  # Thư viện xử lý ảnh OpenCV
import torch  # Thư viện PyTorch để tải mô hình YOLO
import time  # Thư viện để đo thời gian xử lý
import tkinter as tk  # Thư viện để tạo giao diện GUI
from tkinter import filedialog, messagebox  # Hỗ trợ hộp thoại mở/lưu file và thông báo
from PIL import Image, ImageTk  # Thư viện xử lý ảnh trong Tkinter

import function.utils_rotate as utils_rotate  # Module hỗ trợ xoay ảnh
import function.helper as helper  # Module hỗ trợ OCR

# Tải mô hình YOLO để nhận diện biển số xe
yolo_LP_detect = torch.hub.load('yolov5', 'custom', path='model/LP_detector.pt', force_reload=True, source='local')
yolo_license_plate = torch.hub.load('yolov5', 'custom', path='model/LP_ocr.pt', force_reload=True, source='local')
yolo_license_plate.conf = 0.60  # Đặt độ tin cậy tối thiểu là 60%

# Biến toàn cục để lưu trạng thái của chương trình
current_original_image_cv = None  # Lưu ảnh gốc
current_processed_image_cv = None  # Lưu ảnh sau xử lý
recognized_texts = set()  # Danh sách biển số nhận diện được
processing_time = 0  # Thời gian xử lý

def cv2_to_tk(cv_img, max_size=(500, 500)):
    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)  # Chuyển ảnh từ BGR sang RGB
    pil_img = Image.fromarray(rgb)  # Chuyển sang định dạng PIL
    pil_img.thumbnail(max_size, Image.Resampling.LANCZOS)  # Resize ảnh mà vẫn giữ nguyên tỉ lệ
    return ImageTk.PhotoImage(pil_img)  # Chuyển sang định dạng Tkinter

def process_image(image_path):
    global processing_time, recognized_texts
    start_time = time.time()  # Ghi lại thời gian bắt đầu xử lý

    img = cv2.imread(image_path)  # Đọc ảnh từ đường dẫn
    original_img = img.copy()  # Lưu lại bản sao của ảnh gốc
    recognized_texts.clear()  # Xóa dữ liệu nhận diện cũ

    # Sử dụng mô hình YOLO để nhận diện biển số
    plates = yolo_LP_detect(img, size=640)  
    list_plates = plates.pandas().xyxy[0].values.tolist()  # Chuyển kết quả về danh sách

    if len(list_plates) == 0:  # Nếu không phát hiện biển số
        lp = helper.read_plate(yolo_license_plate, img)  # Thử nhận diện trực tiếp trên toàn ảnh
        if lp != "unknown":
            cv2.putText(img, lp, (7, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)  # Hiển thị biển số lên ảnh
            recognized_texts.add(lp)  # Lưu biển số nhận diện được
    else:  # Nếu phát hiện biển số
        for plate in list_plates:
            x, y, w, h = int(plate[0]), int(plate[1]), int(plate[2] - plate[0]), int(plate[3] - plate[1])
            crop_img = img[y:y+h, x:x+w]  # Cắt ảnh vùng chứa biển số
            cv2.rectangle(img, (int(plate[0]), int(plate[1])), (int(plate[2]), int(plate[3])), (0, 0, 225), thickness=2)  # Vẽ khung biển số
            
            # Thử nhiều góc xoay khác nhau để tăng độ chính xác của OCR
            for cc in range(0, 2):  
                for ct in range(0, 2):
                    lp = helper.read_plate(yolo_license_plate, utils_rotate.deskew(crop_img, cc, ct))
                    if lp != "unknown":
                        recognized_texts.add(lp)  # Lưu biển số nhận diện được
                        cv2.putText(img, lp, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)  # Hiển thị biển số lên ảnh
                        break
    
    processing_time = time.time() - start_time  # Tính thời gian xử lý
    return original_img, img  # Trả về ảnh gốc và ảnh đã xử lý

def choose_image():
    global current_original_image_cv, current_processed_image_cv, processing_time, recognized_texts
    file_path = filedialog.askopenfilename(
        filetypes=[("Image Files", "*.jpg *.jpeg *.png")],
        title="Chọn ảnh"
    )
    if file_path:
        original, processed = process_image(file_path)
        current_original_image_cv = original
        current_processed_image_cv = processed
        
        original_tk = cv2_to_tk(original, max_size=(500,500))
        processed_tk = cv2_to_tk(processed, max_size=(500,500))
        
        original_label.config(image=original_tk)
        original_label.image = original_tk
        
        processed_label.config(image=processed_tk)
        processed_label.image = processed_tk
        
        info_text = f"Thời gian xử lý: {processing_time:.2f} giây\n"
        if recognized_texts:
            info_text += "Biển số nhận diện: " + ", ".join(recognized_texts)
        else:
            info_text += "Không nhận diện được biển số!"
        info_label.config(text=info_text)


def save_image():
    
    global current_processed_image_cv
    if current_processed_image_cv is not None:
        save_path = filedialog.asksaveasfilename(defaultextension=".jpg", filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")], title="Lưu ảnh")
        if save_path:
            cv2.imwrite(save_path, current_processed_image_cv)  # Ghi ảnh xuống file
            messagebox.showinfo("Lưu ảnh", "Ảnh đã được lưu thành công!")

def save_text():
    
    global recognized_texts
    if recognized_texts:
        save_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text File", "*.txt")], title="Lưu biển số")
        if save_path:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write("\n".join(recognized_texts))  # Ghi biển số vào file
            messagebox.showinfo("Lưu biển số", "Biển số đã được lưu thành công!")

def reset():
    global current_original_image_cv, current_processed_image_cv, recognized_texts, processing_time
    current_original_image_cv = None
    current_processed_image_cv = None
    recognized_texts.clear()
    processing_time = 0
    original_label.config(image="")
    processed_label.config(image="")
    info_label.config(text="")

root = tk.Tk()
root.title("Nhận diện biển số xe")

top_frame = tk.Frame(root)
top_frame.pack(pady=10)

original_frame = tk.LabelFrame(top_frame, text="Ảnh gốc", padx=10, pady=10)
original_frame.pack(side="left", padx=10)
original_label = tk.Label(original_frame)
original_label.pack()

processed_frame = tk.LabelFrame(top_frame, text="Ảnh sau xử lý", padx=10, pady=10)
processed_frame.pack(side="left", padx=10)
processed_label = tk.Label(processed_frame)
processed_label.pack()

info_label = tk.Label(root, text="", fg="blue", font=("Arial", 12))
info_label.pack(pady=10)

buttons_frame = tk.Frame(root)
buttons_frame.pack(pady=10)

choose_btn = tk.Button(buttons_frame, text="Chọn ảnh", width=15, command=choose_image)
choose_btn.grid(row=0, column=0, padx=5)

save_btn = tk.Button(buttons_frame, text="Lưu ảnh", width=15, command=save_image)
save_btn.grid(row=0, column=1, padx=5)

save_text_btn = tk.Button(buttons_frame, text="Lưu biển số", width=15, command=save_text)
save_text_btn.grid(row=0, column=2, padx=5)

reset_btn = tk.Button(buttons_frame, text="Reset", width=15, command=reset)
reset_btn.grid(row=0, column=3, padx=5)

root.mainloop()
