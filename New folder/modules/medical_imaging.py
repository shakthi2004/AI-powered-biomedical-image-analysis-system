import cv2
import os
import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from skimage import segmentation, filters, measure

def run_medical_imaging_analysis(sample_type, data_dir):
    """
    Handles the UI and logic for the Medical Imaging (MRI/CT) tab.
    Includes 3D multi-slice visualization, Bilateral/Median denoising,
    CLAHE contrast mapping, 3D volume reconstruction, and tumor/nodule segmentation.
    """
    st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
    st.markdown("### 🧠 3D Medical Scan Interactive Processing Dashboard")
    st.write("Analyze MRI and CT volumes index-by-index. Apply clinical image enhancement filters, segment regions of interest (ROI), and construct a 3D stereotactic density map.")
    st.markdown("</div>", unsafe_allow_html=True)

    # 1. Check if directory exists and fetch slice paths
    if not os.path.exists(data_dir):
        st.error(f"Dataset path {data_dir} not found. Running dataset generator...")
        return
        
    slice_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.png')])
    if not slice_files:
        st.error("No slices found in the dataset directory.")
        return

    num_slices = len(slice_files)

    # Sidebar Parameters
    st.sidebar.markdown("### 🎛️ Medical Analysis Controls")
    
    # Slice selection
    slice_idx = st.sidebar.slider("Select 3D Slice Index", 0, num_slices - 1, int(num_slices/2))
    
    # Image Enhancement Controls
    st.sidebar.markdown("**1. Denoising Filter**")
    filter_type = st.sidebar.selectbox("Filter Type", ["Original (None)", "Gaussian Filter", "Median Filter", "Bilateral Filter (Edge-Preserving)"])
    
    # Filter parameter
    filter_val = 5
    if filter_type != "Original (None)":
        filter_val = st.sidebar.slider("Filter Window Size", 3, 15, 5, step=2)
        
    st.sidebar.markdown("**2. Contrast Enhancement**")
    contrast_type = st.sidebar.selectbox("Contrast Equalization", ["Original (None)", "Global Histogram Equalization", "CLAHE (Local Equalization)"])
    
    clahe_clip = 2.0
    clahe_tile = 8
    if contrast_type == "CLAHE (Local Equalization)":
        clahe_clip = st.sidebar.slider("CLAHE Clip Limit", 0.5, 5.0, 2.0, step=0.5)
        clahe_tile = st.sidebar.slider("CLAHE Grid Size (Tile)", 4, 32, 8, step=4)

    # ROI Segmentation Parameters
    st.sidebar.markdown("**3. Pathology Segmentation (ROI)**")
    run_roi_seg = st.sidebar.checkbox("Isolate Anomaly / Segment Tumor", value=True)
    
    roi_threshold_min = 180
    roi_threshold_max = 255
    
    if "lung_ct" in data_dir:
        # Pulmonary nodules are usually bright regions within dark lungs, but not as bright as bone
        roi_threshold_min = st.sidebar.slider("Nodule Hounsfield Unit Threshold Min", 120, 240, 160)
        roi_threshold_max = st.sidebar.slider("Nodule Hounsfield Unit Threshold Max", 180, 255, 220)
        roi_name = "Pulmonary Nodule"
    else:
        # MRI tumors (hyperintense) are very bright white in T2 scans
        roi_threshold_min = st.sidebar.slider("Lesion Hyperintensity Threshold Min", 150, 250, 195)
        roi_threshold_max = st.sidebar.slider("Lesion Hyperintensity Threshold Max", 200, 255, 255)
        roi_name = "Brain Lesion / Tumor"

    # LOAD THE ACTIVE SLICE
    active_slice_path = os.path.join(data_dir, slice_files[slice_idx])
    img_gray = cv2.imread(active_slice_path, cv2.IMREAD_GRAYSCALE)
    h, w = img_gray.shape
    
    # Process Filter
    enhanced = img_gray.copy()
    if filter_type == "Gaussian Filter":
        enhanced = cv2.GaussianBlur(enhanced, (filter_val, filter_val), 0)
    elif filter_type == "Median Filter":
        enhanced = cv2.medianBlur(enhanced, filter_val)
    elif filter_type == "Bilateral Filter (Edge-Preserving)":
        # diameter, sigmaColor, sigmaSpace
        enhanced = cv2.bilateralFilter(enhanced, filter_val, 75, 75)
        
    # Process Contrast
    if contrast_type == "Global Histogram Equalization":
        enhanced = cv2.equalizeHist(enhanced)
    elif contrast_type == "CLAHE (Local Equalization)":
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_tile, clahe_tile))
        enhanced = clahe.apply(enhanced)

    # PROCESS PATHOLOGY ROI SEGMENTATION
    roi_overlay = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2RGB)
    mask = cv2.inRange(enhanced, roi_threshold_min, roi_threshold_max)
    
    # Clean up mask using morphological opening/closing
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by size and select the one matching pathology position
    # For brain MRI, we look for contours in the left hemisphere (x < 130)
    # For lung CT, we look for contours in right lung zone (x > 140)
    pathology_contour = None
    target_contours = []
    
    for c in contours:
        area = cv2.contourArea(c)
        if 8 <= area <= 600: # Filter out noise and skull bone
            M = cv2.moments(c)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                if "lung_ct" in data_dir:
                    if cx > 140 and cy < 170: # Right lung field zone
                        target_contours.append((area, c, cx, cy))
                else: # Brain MRI
                    if cx < 140 and cy < 152: # Brain tumor zone
                        target_contours.append((area, c, cx, cy))
                        
    # Sort by area descending, choose the largest target contour matching region
    if target_contours:
        target_contours.sort(key=lambda x: x[0], reverse=True)
        pathology_contour = target_contours[0][1]
        p_area = target_contours[0][0]
        p_cx = target_contours[0][2]
        p_cy = target_contours[0][3]
        
        # Calculate features (bounding box, min/max intensity)
        x_b, y_b, w_b, h_b = cv2.boundingRect(pathology_contour)
        cv2.drawContours(roi_overlay, [pathology_contour], -1, (255, 0, 0), 2)
        cv2.rectangle(roi_overlay, (x_b, y_b), (x_b + w_b, y_b + h_b), (0, 255, 0), 1)
        cv2.putText(roi_overlay, roi_name, (x_b - 5, y_b - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        
        # Sub-pixel features info
        mean_intensity = np.mean(img_gray[y_b:y_b+h_b, x_b:x_b+w_b])
        stats_df = pd.DataFrame([{
            "Pathology Name": roi_name,
            "Centroid X": p_cx,
            "Centroid Y": p_cy,
            "Cross-Sec Area (sq px)": int(p_area),
            "BBox Dimensions": f"{w_b} x {h_b} px",
            "Mean Signal Intensity": f"{mean_intensity:.1f}",
            "Position Slice Index": slice_idx
        }])
        has_pathology = True
    else:
        has_pathology = False
        stats_df = pd.DataFrame()

    # LAYOUT COLUMNS
    c_left, c_right = st.columns(2)
    
    with c_left:
        st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
        st.markdown(f"<span class='pulse-badge'>Slice {slice_idx:02d}</span> <b>Filtered / Enhanced Scan</b>", unsafe_allow_html=True)
        st.image(enhanced, use_container_width=True, clamp=True)
        st.markdown(f"**Filter applied:** {filter_type} | **Contrast:** {contrast_type}")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with c_right:
        st.markdown("<div class='card-premium-glow'>", unsafe_allow_html=True)
        st.markdown("<span class='pulse-badge' style='background:rgba(99,102,241,0.2);color:#818cf8;border-color:rgba(99,102,241,0.4);'>ROI Segmenter</span> <b>Clinical Pathology Annotation</b>", unsafe_allow_html=True)
        st.image(roi_overlay, use_container_width=True, clamp=True)
        st.markdown(f"**ROI Threshold Range:** [{roi_threshold_min}, {roi_threshold_max}] HU/Signal")
        st.markdown("</div>", unsafe_allow_html=True)

    # Metics cards
    st.markdown("---")
    st.markdown("### 📊 Clinical Localization & Slicing Diagnostics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active Slice", f"{slice_idx + 1} / {num_slices}")
    m2.metric("Scan Resolution", f"{w}x{h} px")
    m3.metric("Pathology Detected", "POSITIVE ✅" if has_pathology else "NEGATIVE ❌")
    
    if has_pathology:
        m4.metric("Pathology Area", f"{int(stats_df.loc[0, 'Cross-Sec Area (sq px)'])} px²")
    else:
        m4.metric("Pathology Area", "0 px²")

    # Display pathology data
    if has_pathology:
        st.markdown("##### Selected Pathology Statistics")
        st.dataframe(stats_df, use_container_width=True)
        
    # 3D RECONSTRUCTION SECTION (Extremely Wow Visual)
    st.markdown("### 🗺️ 3D Volume Grid Reconstruction (Spatial Density Mapping)")
    st.write("We stack the entire 20-slice clinical imaging sequence to reconstruct a 3D structural mesh volume. Use the interactive Plotly controls to rotate, zoom, and inspect internal voxel densities.")
    
    # Build 3D numpy array from all 20 slices
    volume_3d = np.zeros((num_slices, h, w), dtype=np.uint8)
    for idx in range(num_slices):
        vol_slice_path = os.path.join(data_dir, slice_files[idx])
        volume_3d[idx] = cv2.imread(vol_slice_path, cv2.IMREAD_GRAYSCALE)
        
    # Downsample volume for lightweight rendering in the browser
    # 20 slices x 256 x 256 is 1.3 million points. Let's slice every 2nd pixel in space to speed up Render.
    ds_factor = 4
    vol_ds = volume_3d[:, ::ds_factor, ::ds_factor]
    zs, ys, xs = vol_ds.shape
    
    # Create coordinate grid
    z_g, y_g, x_g = np.meshgrid(np.arange(zs), np.arange(ys), np.arange(xs), indexing='ij')
    
    # Flatten arrays
    z_f = z_g.flatten()
    y_f = y_g.flatten()
    x_f = x_g.flatten()
    val_f = vol_ds.flatten()
    
    # Keep only voxels above a soft threshold to show bone/tissues and empty background
    bg_thresh = 40 if "lung_ct" in data_dir else 35
    mask_active = val_f > bg_thresh
    
    z_plot = z_f[mask_active]
    y_plot = y_f[mask_active] * ds_factor
    x_plot = x_f[mask_active] * ds_factor
    val_plot = val_f[mask_active]
    
    # 3D Scatter with colormap representing tissue density (HU or T2 intensity)
    fig_3d = go.Figure(data=[go.Scatter3d(
        x=x_plot,
        y=y_plot,
        z=z_plot,
        mode='markers',
        marker=dict(
            size=1.5,
            color=val_plot,
            colorscale='Viridis' if "lung_ct" in data_dir else 'Magma',
            opacity=0.25,
            colorbar=dict(title="Voxel Value", thickness=15, x=0.9)
        )
    )])
    
    # Focus bounding box
    fig_3d.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#94a3b8'),
        margin=dict(l=0, r=0, t=0, b=0),
        height=500,
        scene=dict(
            xaxis=dict(title='Lateral (X)', backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)", showbackground=False),
            yaxis=dict(title='Anterior-Posterior (Y)', backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)", showbackground=False),
            zaxis=dict(title='Inferior-Superior (Z)', backgroundcolor="rgba(0,0,0,0)", gridcolor="rgba(255,255,255,0.05)", showbackground=False),
            aspectratio=dict(x=1, y=1, z=0.5)
        )
    )
    
    # Show Plotly
    st.plotly_chart(fig_3d, use_container_width=True)
    
    # Generate download report button
    if has_pathology:
        metadata = {
            "Analysis Type": "3D Medical Scan Localization Diagnostics",
            "Modality / Organ Target": "Lung Chest CT" if "lung_ct" in data_dir else "Brain T2 MRI",
            "Slices Count": num_slices,
            "Enhanced Slice Index": slice_idx,
            "Denoising Filter Used": filter_type,
            "Filter Kernel Size": f"{filter_val}x{filter_val}",
            "Contrast Mapping Type": contrast_type,
            "Pathology Detection State": "POSITIVE",
            "Pathology Area (px)": int(stats_df.loc[0, "Cross-Sec Area (sq px)"]),
            "Pathology Centroid Coordinate": f"({stats_df.loc[0, 'Centroid X']}, {stats_df.loc[0, 'Centroid Y']})"
        }
        from modules.utils import generate_report_download_button
        generate_report_download_button(stats_df, metadata, "medical_3d")
