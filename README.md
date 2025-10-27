# 🪄 AI Product Imagery
**Studio-quality product images instantly — powered by AI.**

AI Product Imagery is a full-stack application that automatically enhances product images by applying background cleanup, soft shadows, and realistic lighting — helping businesses create professional visuals in seconds.

---

## 🚀 Features

* 🖼️ **AI-based Product Enhancement** — Automatically refines lighting, removes background noise, and adds natural shadows.  
* ⚙️ **Smart Frame Selection** — Picks the best-looking product frame using Gemini’s multimodal intelligence.  
* 🧠 **Backend Intelligence** — Built with FastAPI (Python) for AI-powered image processing.  
* 🌐 **Modern Frontend** — Next.js 14 + Tailwind CSS for a clean, responsive UI.  
* ☁️ **Cloud Integration** — Supports image uploads and API-driven processing.  

---

## 🧩 Tech Stack

**Frontend:**  
* Next.js 14  
* Tailwind CSS  
* TypeScript  

**Backend:**  
* FastAPI (Python)  
* PIL (Pillow) for image editing  
* LangGraph / Gemini API for AI image logic  

**Others:**  
* Git & GitHub for version control  
* (Optional) AWS S3 or local storage for image saving  

---

## 📸 Screenshots

| UI Page         | Screenshot                                 |
| --------------- | ------------------------------------------ |
| Best Frame       | ![Best Frame](./assets/screenshots/best_frame.png)     |
| Segmented Image     | ![Segmented Image](./assets/screenshots/segmented_image.png) |
| Enhanced Image | ![Enhanced Image](./assets/screenshots/enhanced_image.png) |
| Best Mutiple Frames | ![Best Multiple Frames](./assets/screenshots/best_multiple_frames.png) |
| Segmented Mutiple Frames | ![Segmented Multiple Images](./assets/screenshots/segmented_multiple_images.png) |
| Enhanced Mutiple Images | ![Enhanced Multiple Images](./assets/screenshots/enhanced_multiple_images.png) |

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the repo
```bash
git clone https://github.com/rishitvithal/AI-Product-Imagery.git
cd AI-Product-Imagery

### Backend Setup
cd backend
python -m venv venv
venv/Scripts/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000

### Frontend Setup
cd ../frontend
npm install
npm run dev

### Example Workflow

Upload product image 
AI analyzes lighting, edges, and background 
System enhances image
Download the polished product image!

## 👩‍💻 Author
https://github.com/rishitvithal
Rishita Kulkarni
kulkarnirishita2703@gmail.com
