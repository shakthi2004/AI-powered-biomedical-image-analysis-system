# BioVision Engine 🔬

An advanced Computer Vision and Quantitative Image Analytics platform for Biomedical/Healthcare applications built using Streamlit, OpenCV, SciPy, and Plotly.

---

## 💻 CS/CV Overview (What this Project Does)
If you come from a **Computer Science / Computer Vision background** and are not familiar with biology, here is how to think of this project:

### 1. Cellular Microscopy Analytics (Instance Segmentation & Feature Extraction)
* **What it simulates:** Finding and counting cells (nuclei) under a microscope.
* **CS/CV Implementation:**
  * **Denoising:** Uses **Gaussian Blur** or Bilateral Filters (matrix convolutions) to remove electronic noise from CCD sensors.
  * **Foreground/Background Separation:** Uses **Otsu’s Thresholding** (calculating the optimal threshold value minimizing intra-class variance) or Local Adaptive Thresholding.
  * **Separating Overlapping Blobs:** Uses the **Watershed Algorithm** (treating distance transform pixel intensities as topographical elevations to segment overlapping objects.
  * **Feature Extraction:** Runs image region labeling (`ndimage.label` / `skimage.measure.regionprops`) to compute coordinate centroids, areas, eccentricity, and aspect ratios of each cell, returning them as a structured tabular dataset (Pandas/CSV).

### 2. 3D Medical Scan Analytics (3D Voxel Array Processing)
* **What it simulates:** Looking at MRI/CT scans (like finding tumors in a brain).
* **CS/CV Implementation:**
  * **Voxel Array Representation:** CT and MRI scans are represented as 3D numpy arrays.
  * **Volume Slicing:** Extracts 2D slice matrices along orthogonal coordinates (axial, coronal, sagittal).
  * **Contrast Enhancement:** Applies **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to optimize contrast between soft tissues.
  * **3D Visualizations:** Plots segmented bounding regions in interactive WebGL coordinates (using Plotly) to visualize tumor locations relative to the skull shape.

### 3. Vision Foundation Engines (Deep Learning Analytics)
* **What it simulates:** Running deep neural networks to automatically identify and outline objects in scans.
* **CS/CV Implementation:**
  * **SAM (Segment Anything Model):** A ViT (Vision Transformer) foundation model executing feature extraction and prompt-based mask decoding.
  * **UNet:** A convolutional neural network with symmetric encoder-decoder structures and skip connections to maintain spatial structural details.
  * **Simulation:** Simulates PyTorch model weight updates, showing epochs training progression, validation accuracy, and checkpoint exports.

---

## 🚀 How to Run the Project (Command Prompt Steps)

### Step 1: Open your Command Prompt
Press `Win + R`, type `cmd`, and hit `Enter` (or open PowerShell).

### Step 2: Navigate to the Project Folder
Type `cd` followed by the path of this folder:
```cmd
cd "c:\Users\Shakti\New folder"
```

### Step 3: Install Required Dependencies
Install the required image processing, machine learning, and UI libraries:
```cmd
pip install streamlit opencv-python scipy numpy pandas plotly scikit-image matplotlib
```

### Step 4: Run the Streamlit Application
Start the local server hosting the application:
```cmd
streamlit run app.py
```

### Step 5: View the App in your Browser
Once launched, open your web browser and go to:
```url
http://localhost:8501
```
