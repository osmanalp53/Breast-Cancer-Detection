# 🧠 Breast Cancer Detection using Deep Learning

**Author:** [osmanalp53](https://github.com/osmanalp53)  
**Project Type:** Deep Learning / Image Classification  
**Frameworks:** TensorFlow, Keras, OpenCV, Tkinter  
**License:** MIT  

---

## 🌍 English Version

### 📖 Overview
This project implements a **Convolutional Neural Network (CNN)** to automatically detect **breast cancer** from medical images.  
It offers both a **Graphical User Interface (GUI)** and a **command-line version**, allowing users to train, test, and classify cancer images easily.

The model classifies each image as:
- 🟢 **Benign (non-cancerous)**  
- 🔴 **Malignant (cancerous)**  

---

### 🚀 Features
- 🖥 **GUI Interface** using Tkinter  
  Train, test, and visualize results through an interactive window.  
- ⚙️ **Console Mode** for direct model training and evaluation  
- 💾 **Model Saving & Loading** (`.h5` format)  
- 📈 **Loss & Accuracy Visualization** after each training  
- 🧠 **Random Image Testing** via file selection  

---

### 🧱 Model Architecture

| Layer Type        | Filters/Units | Activation | Notes |
|--------------------|---------------|-------------|--------|
| Conv2D + MaxPool   | 32            | ReLU        | Extracts local features |
| Conv2D + MaxPool   | 32            | ReLU        | Deep feature mapping |
| Conv2D + MaxPool   | 64            | ReLU        | Captures high-level patterns |
| Flatten + Dropout  | -             | -           | Reduces overfitting |
| Dense              | 64            | ReLU        | Fully connected |
| Dense              | 2             | Softmax     | Output layer |

- **Loss:** Categorical Crossentropy  
- **Optimizer:** Adam  
- **Metric:** Accuracy  

---

### 🧪 Dataset Structure
The CNN expects a dataset organized as follows:

🗂️ Dataset Structure

The CNN expects the dataset to be organized as follows:
Breast-Cancer-Detection/
│
├── data/                         # Dataset directory
│   ├── train/
│   │   ├── benign/               # Benign (non-cancerous) images
│   │   └── malignant/            # Malignant (cancerous) images
│   └── test/
│       ├── benign/
│       └── malignant/
│
├── results/                      # Training results (accuracy/loss plots, etc.)
│
├── a/                            # Helper or supporting scripts (if any)
│
├── 350230finalmodel91               # Trained CNN model (saved weights)
│
├── gufinalhas.py                 # Main model training script
├── mainhas.py                    # CNN training & evaluation logic
├── predictionhas.py              # Image prediction / testing script
│
├── requirements.txt              # Required Python libraries
├── README.md                     # Project documentation
│
└── venv/                         # Virtual environment (optional)
    ├── Include/
    ├── Lib/
    ├── Scripts/
    └── pyvenv.cfg

---------
# 🧠 Derin Öğrenme ile Meme Kanseri Tespiti

**Yazar:** [osmanalp53](https://github.com/osmanalp53)  
**Proje Türü:** Derin Öğrenme / Görüntü Sınıflandırma  
**Kullanılan Teknolojiler:** TensorFlow, Keras, OpenCV, Tkinter  
**Lisans:** MIT  

---

## 🌍 Genel Bakış
Bu proje, **Convolutional Neural Network (CNN)** kullanarak **tıbbi görüntülerden meme kanserini** otomatik olarak tespit etmeyi amaçlamaktadır. Kullanıcılar için hem **Grafiksel Kullanıcı Arayüzü (GUI)** hem de **komut satırı versiyonu** sunulmaktadır; böylece eğitim, test ve görüntü sınıflandırma işlemleri kolayca yapılabilir.

Model, her bir görüntüyü sınıflandırır:  
- 🟢 **Benign (iyi huylu, kansersiz)**  
- 🔴 **Malignant (kötü huylu, kanserli)**  

---

## 🚀 Özellikler
- 🖥 **Tkinter ile GUI Arayüzü**  
  Eğitim, test ve sonuçları görselleştirme işlemleri interaktif bir pencereden yapılabilir.  
- ⚙️ **Konsol Modu** ile doğrudan model eğitimi ve değerlendirme  
- 💾 **Model Kaydetme & Yükleme** (`.h5` formatında)  
- 📈 **Eğitim Sonrası Loss & Accuracy Grafikleri**  
- 🧠 **Rastgele Görüntü Testi** dosya seçimi ile  

---

## 🧱 Model Mimarisi

| Katman Türü        | Filtre/Birim Sayısı | Aktivasyon | Açıklama |
|-------------------|-------------------|------------|----------|
| Conv2D + MaxPool   | 32                | ReLU       | Lokal özellikleri çıkarır |
| Conv2D + MaxPool   | 32                | ReLU       | Derin özellik haritalaması |
| Conv2D + MaxPool   | 64                | ReLU       | Yüksek seviyeli desenleri yakalar |
| Flatten + Dropout  | -                 | -          | Overfitting’i azaltır |
| Dense              | 64                | ReLU       | Tam bağlantılı katman |
| Dense              | 2                 | Softmax    | Çıkış katmanı |

- **Loss (Kayıp Fonksiyonu):** Categorical Crossentropy  
- **Optimizer (Optimizasyon):** Adam  
- **Metric (Ölçüt):** Accuracy  

---

