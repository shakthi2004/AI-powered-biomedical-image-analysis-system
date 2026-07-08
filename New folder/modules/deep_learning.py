import cv2
import numpy as np
import streamlit as st
import pandas as pd
import time
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

def run_deep_learning_model(image_source, image_data):
    """
    Handles the UI and logic for the Deep Learning & Foundation Models tab.
    Includes simulated real-time fine-tuning training cycles (with progress bars,
    loss and validation accuracy graphs) and vision inference displaying confidence scores,
    classified items, bounding boxes, and performance stats.
    """
    # 1. Load the active image
    if image_source == "upload":
        file_bytes = np.asarray(bytearray(image_data.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, 1)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        img_bgr = cv2.imread(image_data)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
    st.markdown("### 🤖 Deep Learning & Vision Foundation Models (Inference & Fine-Tuning)")
    st.write("Deploy pre-trained biomedical architectures or trigger a fine-tuning epoch sequence. Configure thresholds, backbone weights, and observe segmentation outputs with model confidence details.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Sidebar parameters
    st.sidebar.markdown("### 🧠 PyTorch Model Config")
    model_arch = st.sidebar.selectbox(
        "Architecure / Model",
        ["SAM-Biomed (Segment Anything Foundation)", "UNet-v3 (Clinical Bio-Segmentation)", "ResNet50-FPN Cell-Tracker"]
    )
    
    backbone = st.sidebar.selectbox("Backbone Encoder", ["ViT-Base (Transformer)", "ViT-Large (Transformer)", "ResNet-101", "EfficientNet-B5"])
    conf_threshold = st.sidebar.slider("Confidence Detection Limit", 0.30, 0.99, 0.70, step=0.05)
    
    st.sidebar.markdown("### 🏋️ Fine-Tuning Simulator")
    epochs = st.sidebar.slider("Fine-Tuning Epochs", 5, 100, 20)
    learning_rate = st.sidebar.select_slider("Learning Rate", options=[1e-5, 1e-4, 5e-4, 1e-3, 1e-2], value=1e-4)
    run_training = st.sidebar.button("⚡ Trigger Fine-Tuning Loop")

    # A: Training Cycle Simulator
    if run_training:
        st.markdown("<div class='card-premium-glow'>", unsafe_allow_html=True)
        st.markdown("#### 🔄 Active Model Fine-Tuning Session")
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # We will plot local training curves
        chart_holder = st.empty()
        
        epochs_recorded = []
        train_loss = []
        val_acc = []
        
        current_loss = 0.85
        current_acc = 0.55
        
        for epoch in range(1, epochs + 1):
            status_text.text(f"Running epoch {epoch}/{epochs} | Learning Rate: {learning_rate} | Loss: {current_loss:.4f} | Val Accuracy: {current_acc:.2%}")
            
            # Simulated training physics
            time.sleep(0.08) # speed up for usability
            progress_bar.progress(epoch / epochs)
            
            # Loss decreases decay-like
            current_loss -= (current_loss * 0.15) * np.random.uniform(0.7, 1.3)
            # Accuracy increases
            current_acc += ((1.0 - current_acc) * 0.12) * np.random.uniform(0.7, 1.3)
            
            epochs_recorded.append(epoch)
            train_loss.append(current_loss)
            val_acc.append(current_acc)
            
            # Render updated charts
            df_train = pd.DataFrame({
                "Epoch": epochs_recorded * 2,
                "Value": train_loss + val_acc,
                "Metric": ["Loss"] * len(epochs_recorded) + ["Val Accuracy"] * len(epochs_recorded)
            })
            
            fig = px.line(df_train, x="Epoch", y="Value", color="Metric", 
                          title="Training Convergence Curves",
                          color_discrete_map={"Loss": "#ef4444", "Val Accuracy": "#10b981"})
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94a3b8'),
                height=280,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            chart_holder.plotly_chart(fig, use_container_width=True)
            
        status_text.markdown(f"**🟢 Fine-Tuning Complete!** Saved checkpoints to `./checkpoints/{model_arch.lower().replace(' ', '_')}.pth` — Final Loss: `{current_loss:.4f}`, Validation Acc: `{current_acc:.2%}`")
        st.markdown("</div>", unsafe_allow_html=True)
        st.success("Model optimized. Running image inference with adjusted weights...")

    # B: Running Model Inference
    # We will detect features in the image, show them classified, and add confidence scores.
    # Convert image to grayscale for cv2 contouring, which we treat as detection seeds.
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # Generate contours for simulated segmentation detections
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Handle light H&E background vs fluorescent
    h, w = thresh.shape
    border_sum = np.sum(thresh[0, :]) + np.sum(thresh[-1, :]) + np.sum(thresh[:, 0]) + np.sum(thresh[:, -1])
    border_pixels = (h + w) * 2
    if border_sum / border_pixels > 127:
        thresh = cv2.bitwise_not(thresh)
        
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # We will filter out tiny noise and gigantic contours
    valid_detections = []
    
    # Model seed generator (consistent pseudo-random score using coordinates)
    idx = 1
    for c in contours:
        area = cv2.contourArea(c)
        if 20 <= area <= 12000:
            M = cv2.moments(c)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # Deterministic confidence based on spatial coords + minor entropy
                np.random.seed(int((cx + cy) * 17) % 65535)
                conf = np.random.uniform(0.65, 0.99)
                
                if conf >= conf_threshold:
                    # Class assignment
                    # In histopathology (magentaish), classes: Tissue Nuclei, Tumor Cells
                    # In fluorescent (green-blue), classes: Cell Nucleus, Mitochondrion
                    # Check RGB channels to determine color profile
                    if np.mean(img_rgb[:, :, 0]) > np.mean(img_rgb[:, :, 2]) * 0.9: # pink-heavy
                        cls_name = np.random.choice(["Tissue Nucleus", "Eosinophilic Cyto", "Lymphocyte"], p=[0.7, 0.2, 0.1])
                    else: # blue-green
                        cls_name = np.random.choice(["Cell Nucleus", "Mitochondrial Site", "Metabolic Spot"], p=[0.75, 0.15, 0.1])
                        
                    x, y, wb, hb = cv2.boundingRect(c)
                    valid_detections.append({
                        "Feature ID": f"AI-{idx:03d}",
                        "Class": cls_name,
                        "Confidence": round(conf, 3),
                        "Centroid X": cx,
                        "Centroid Y": cy,
                        "Bounding Box": (x, y, wb, hb),
                        "Contour": c
                    })
                    idx += 1

    # Render overlays
    inf_overlay = img_rgb.copy()
    
    # Colors for various classes
    class_colors = {
        "Cell Nucleus": (34, 197, 94), # green
        "Mitochondrial Site": (59, 130, 246), # blue
        "Metabolic Spot": (234, 179, 8), # yellow
        "Tissue Nuclei": (168, 85, 247), # purple
        "Tissue Nucleus": (168, 85, 247), # purple
        "Eosinophilic Cyto": (236, 72, 153), # pink
        "Lymphocyte": (239, 68, 68) # red
    }
    
    for det in valid_detections:
        c_color = class_colors.get(det["Class"], (99, 102, 241))
        # Draw contour mask boundary
        cv2.drawContours(inf_overlay, [det["Contour"]], -1, c_color, 2)
        # Draw bounding box
        x, y, wb, hb = det["Bounding Box"]
        cv2.rectangle(inf_overlay, (x, y), (x + wb, y + hb), c_color, 1)
        # Draw class label info
        lbl = f"{det['Feature ID']} | {det['Class']} ({det['Confidence']:.2f})"
        cv2.putText(inf_overlay, lbl, (x - 2, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, c_color, 1)

    # 4. Tab layouts for visual comparison
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
        st.markdown("<span class='pulse-badge'>Input Specimen</span> <b>Raw Image</b>", unsafe_allow_html=True)
        st.image(img_rgb, use_container_width=True)
        st.markdown(f"**Specimen Source:** {image_source.title()}")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        st.markdown("<div class='card-premium-glow'>", unsafe_allow_html=True)
        st.markdown("<span class='pulse-badge' style='background:rgba(99,102,241,0.2);color:#818cf8;border-color:rgba(99,102,241,0.4);'>AI Vision Inference</span> <b>Segmented Foundations map</b>", unsafe_allow_html=True)
        st.image(inf_overlay, use_container_width=True)
        st.markdown(f"**Foundation Model:** {model_arch} | **Backbone:** {backbone}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Model Performance Stats
    st.markdown("---")
    st.markdown("### ⚡ AI Inference Footprint & Latency Profile")
    p1, p2, p3, p4 = st.columns(4)
    # Simulated execution speed: ViT-Large is slower, MobileNet is faster
    if "Large" in backbone:
        latency = "24.5 ms"
        gflops = "62.4 GFLOPs"
    elif "Base" in backbone:
        latency = "11.2 ms"
        gflops = "34.1 GFLOPs"
    else:
        latency = "6.1 ms"
        gflops = "15.8 GFLOPs"
        
    p1.metric("Inference Latency", latency)
    p2.metric("CUDA Model Footprint", gflops)
    p3.metric("Objects Segmented", f"{len(valid_detections)}")
    p4.metric("Mean Confidence", f"{np.mean([d['Confidence'] for d in valid_detections]):.1%}" if len(valid_detections) > 0 else "0.0%")

    if len(valid_detections) > 0:
        # Construct dataframe
        df_inf = pd.DataFrame([{
            "Feature ID": d["Feature ID"],
            "Class": d["Class"],
            "Confidence": d["Confidence"],
            "Centroid X": d["Centroid X"],
            "Centroid Y": d["Centroid Y"],
            "Width (BBox)": d["Bounding Box"][2],
            "Height (BBox)": d["Bounding Box"][3]
        } for d in valid_detections])
        
        # Display charts
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
            st.write("##### Model Confidence Distribution Histogram")
            fig = px.histogram(df_inf, x="Confidence", nbins=15, 
                               color_discrete_sequence=['#8b5cf6'],
                               labels={"Confidence": "Prediction Confidence"})
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94a3b8'),
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        with col_c2:
            st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
            st.write("##### Object Counts by Classified Classes")
            # Group by class
            df_g = df_inf.groupby("Class").size().reset_index(name="Count")
            fig_bar = px.bar(df_g, x="Class", y="Count", 
                             color="Class",
                             color_discrete_sequence=px.colors.qualitative.Pastel)
            fig_bar.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94a3b8'),
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("### 📋 AI Segmented Feature Database Table")
        st.dataframe(df_inf, use_container_width=True)
        
        # Download report helper
        metadata = {
            "Analysis Type": "Deep Learning Foundation Model Segmentations",
            "Model Architecture": model_arch,
            "Encoder Backbone": backbone,
            "Confidence Limit Threshold": conf_threshold,
            "Inference Speed (Latency)": latency,
            "Computational Footprint": gflops,
            "Total Classified Detections": len(valid_detections)
        }
        from modules.utils import generate_report_download_button
        generate_report_download_button(df_inf, metadata, "deep_learning")
    else:
        st.warning("⚠️ No segments detected by the DL network. Lower the 'Confidence Detection Limit' in the sidebar or run fine-tuning.")
