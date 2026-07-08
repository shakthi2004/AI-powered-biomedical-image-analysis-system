import cv2
import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
from skimage import measure, color
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy import ndimage as ndi

def run_microscopy_analysis(image_source, image_data):
    """
    Handles the UI and logic for the Microscopy tab.
    Contains Custom Cell Segmentation, Feature Extraction, and Quantitative Charts.
    """
    # 1. Load the image
    if image_source == "upload":
        # Convert uploaded file to OpenCV image
        file_bytes = np.asarray(bytearray(image_data.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, 1)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    else:
        # Load sample from path
        img_bgr = cv2.imread(image_data)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
    st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
    st.markdown("### 🔬 Custom Cell Segmentation & Feature Extraction Pipeline")
    st.write("Construct an image analysis pipeline using OpenCV & SciPy. Adjust filtering, thresholding, and watershed parameters to optimize cell separation.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Sidebar parameters
    st.sidebar.markdown("### ⚙️ Segmentation Parameters")
    
    # 1. Denoising/Pre-processing
    st.sidebar.markdown("**1. Pre-Processing / Filter**")
    blur_kernel = st.sidebar.slider("Gaussian Blur Kernel Size", 1, 15, 5, step=2)
    
    # 2. Thresholding technique
    st.sidebar.markdown("**2. Thresholding Method**")
    thresh_method = st.sidebar.selectbox(
        "Thresholding Algorithm",
        ["Automatic Otsu's Threshold", "Local Adaptive Threshold", "Manual Global Threshold"]
    )
    
    manual_thresh_val = 127
    adaptive_block = 25
    adaptive_const = 5
    
    if thresh_method == "Manual Global Threshold":
        manual_thresh_val = st.sidebar.slider("Manual Threshold Intensity Limit", 0, 255, 80)
    elif thresh_method == "Local Adaptive Threshold":
        adaptive_block = st.sidebar.slider("Block Size (Local Neighborhood)", 3, 99, 25, step=2)
        adaptive_const = st.sidebar.slider("Constant (Subtract from Mean)", -20, 20, 5)

    # 3. Morphological Operations
    st.sidebar.markdown("**3. Morphological Post-Processing**")
    morph_op = st.sidebar.selectbox("Morphological Operation", ["None", "Opening (Remove Noise)", "Closing (Fill Holes)", "Dilation", "Erosion"])
    morph_kernel_size = st.sidebar.slider("Morphology Kernel Size", 3, 15, 3, step=2)
    
    # 4. Watershed Partitioning
    st.sidebar.markdown("**4. Touching Cell Separation (Watershed)**")
    enable_watershed = st.sidebar.checkbox("Enable Watershed Segmentation", value=True, help="Separates overlapping nuclei using a distance transform and local maxima marker-controlled watershed.")
    min_dist_watershed = st.sidebar.slider("Minimum Distance (px) between Peaks", 3, 40, 10, disabled=not enable_watershed)

    # 5. Size Exclusion Filters
    st.sidebar.markdown("**5. Quantitative Size Filter**")
    min_cell_area = st.sidebar.number_input("Minimum Cell Area (sq px)", min_value=0, max_value=10000, value=30)
    max_cell_area = st.sidebar.number_input("Maximum Cell Area (sq px)", min_value=10, max_value=100000, value=8000)

    # PROCESS THE PIPELINE
    # Step A: Grayscale conversion and channel extraction
    # If the image is fluorescent (often blue-rich for DAPI nuclei), let's inspect channel dominance
    # Check if the blue channel has the highest mean. If so, let's use the blue channel for DAPI segmentation.
    ch_mean = np.mean(img_rgb, axis=(0,1))
    # If blue channel has high contrast, highlight DAPI staining channel
    if ch_mean[2] > ch_mean[0] and ch_mean[2] > ch_mean[1]:
        gray = img_rgb[:, :, 2] # Use DAPI channel
        channel_used = "Blue (DAPI)"
    else:
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        channel_used = "Luminance (Grayscale)"
        
    # Step B: Apply Gaussian Blur Denoising
    blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    
    # Step C: Thresholding
    if thresh_method == "Automatic Otsu's Threshold":
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif thresh_method == "Local Adaptive Threshold":
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, adaptive_block, adaptive_const)
        # Invert if looking at bright nuclei on black background (typically adaptiveThreshold detects contours)
        # Check background. If it's bright background (H&E tissue), adaptiveThreshold keeps tissue black.
        # Let's check mean corners of the image to decide if we need to invert.
        corner_mean = (float(blurred[0,0]) + float(blurred[0,-1]) + float(blurred[-1,0]) + float(blurred[-1,-1])) / 4.0
        if corner_mean < 80: # Dark background (Fluorescent)
            # We want white nuclei on black bg. If adaptive thinks dark is background, it might needs inversion
            # In fluorescence, nuclei are bright. For adaptive threshold on dark background, we actually need to invert the default output.
            pass
        else:
            # H&E is dark cells on light background. We want cells to be binary white (255) for object detection
            thresh = cv2.bitwise_not(thresh)
    else: # Manual
        _, thresh = cv2.threshold(blurred, manual_thresh_val, 255, cv2.THRESH_BINARY)
        
    # Correct polarities: we ALWAYS want cells represented as white (255) on black (0) for skimage regionprops
    # Let's check the corners of the thresholded image. If white dominates the boundary, invert it.
    h, w = thresh.shape
    border_sum = (np.sum(thresh[0, :]) + np.sum(thresh[-1, :]) + np.sum(thresh[:, 0]) + np.sum(thresh[:, -1]))
    border_pixel_count = (h + w) * 2
    if (border_sum / border_pixel_count) > 127:
        thresh = cv2.bitwise_not(thresh)

    # Step D: Apply Morphological operations
    if morph_op != "None":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_kernel_size, morph_kernel_size))
        if morph_op == "Opening (Remove Noise)":
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        elif morph_op == "Closing (Fill Holes)":
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        elif morph_op == "Dilation":
            thresh = cv2.dilate(thresh, kernel, iterations=1)
        elif morph_op == "Erosion":
            thresh = cv2.erode(thresh, kernel, iterations=1)

    # Step E: Touched cells / Watershed segmentation
    labeled_img = None
    num_cells = 0
    df_metrics = pd.DataFrame()
    
    if enable_watershed:
        # Distance transform
        distance = ndi.distance_transform_edt(thresh)
        # Find local peaks of distance transform
        local_maxi = peak_local_max(distance, min_distance=min_dist_watershed, labels=thresh)
        
        # Create markers from peaks
        mask = np.zeros(distance.shape, dtype=bool)
        mask[tuple(local_maxi.T)] = True
        markers, num_markers = ndi.label(mask)
        
        # Apply Watershed
        labels = watershed(-distance, markers, mask=thresh)
    else:
        # Simple connected component labeling
        labels, num_markers = ndi.label(thresh)
        
    # Step F: Extract Quantitative Cellular Features & Filter by scan parameters
    properties = measure.regionprops(labels, intensity_image=gray)
    
    # Store measurements in a list
    cell_data = []
    cell_idx = 1
    
    # Create label overlay image
    # Generate random colored labels overlay
    color_labeled = color.label2rgb(labels, image=img_rgb, bg_label=0, alpha=0.3)
    # Output labels as individual segments
    overlay_img = img_rgb.copy()
    
    for prop in properties:
        # Size filtration
        if prop.area < min_cell_area or prop.area > max_cell_area:
            continue
            
        cy, cx = prop.centroid
        
        # Extract features
        eccentricity = prop.eccentricity
        perimeter = prop.perimeter
        mean_intensity = prop.mean_intensity
        # Aspect Ratio of bounding box
        minr, minc, maxr, maxc = prop.bbox
        bbox_height = maxr - minr
        bbox_width = maxc - minc
        aspect_ratio = float(bbox_width) / float(bbox_height) if bbox_height > 0 else 1.0
        
        # Round values
        cell_data.append({
            "Cell ID": cell_idx,
            "Centroid Y (px)": round(cy, 1),
            "Centroid X (px)": round(cx, 1),
            "Area (sq px)": int(prop.area),
            "Perimeter (px)": round(perimeter, 1),
            "Eccentricity": round(eccentricity, 3),
            "Aspect Ratio": round(aspect_ratio, 2),
            "Mean Intensity": round(mean_intensity, 1)
        })
        
        # Draw cell IDs and red boundaries on overlay image
        cv2.circle(overlay_img, (int(cx), int(cy)), 3, (255, 0, 0), -1)
        # Put ID tag text on cell centroid
        cv2.putText(overlay_img, str(cell_idx), (int(cx) + 4, int(cy) + 4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
        
        cell_idx += 1
        
    df_metrics = pd.DataFrame(cell_data)
    num_cells = len(df_metrics)

    # 2. Tab layouts for visual comparison
    col_left, col_right = st.columns(2)
    
    with col_left:
        st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
        st.markdown("<span class='pulse-badge'>Raw Data</span> <b>Input Micrograph</b>", unsafe_allow_html=True)
        st.image(img_rgb, use_container_width=True)
        st.markdown(f"**Imaging Channel:** {channel_used} | **Resolution:** {w}x{h} px")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_right:
        st.markdown("<div class='card-premium-glow'>", unsafe_allow_html=True)
        st.markdown("<span class='pulse-badge' style='background:rgba(99,102,241,0.2);color:#818cf8;border-color:rgba(99,102,241,0.4);'>Computer Vision Processed</span> <b>Labeled Output Segmentations</b>", unsafe_allow_html=True)
        st.image(overlay_img, use_container_width=True)
        st.markdown(f"**Active Algorithm:** {thresh_method} + {"Watershed" if enable_watershed else "CCA"}")
        st.markdown("</div>", unsafe_allow_html=True)

    # Display Metrics Cards
    st.markdown("---")
    st.markdown("### 📊 Live Quantitative Metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cell Count Detected", f"{num_cells} cells")
    c2.metric("Mean Cell Area", f"{int(df_metrics['Area (sq px)'].mean()) if num_cells > 0 else 0} px²")
    c3.metric("Avg Cell Intensity", f"{df_metrics['Mean Intensity'].mean():.1f}" if num_cells > 0 else "0.0")
    c4.metric("Mean Elongation", f"{df_metrics['Eccentricity'].mean():.2f}" if num_cells > 0 else "0.00")

    # Plotly Analysis Charts
    if num_cells > 0:
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
            st.write("##### Cell Size Area Distribution")
            fig = px.histogram(df_metrics, x="Area (sq px)", nbins=20, 
                               color_discrete_sequence=['#6366f1'],
                               labels={"Area (sq px)": "Area (pixels)"})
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
            
        with col_chart2:
            st.markdown("<div class='card-premium'>", unsafe_allow_html=True)
            st.write("##### Morphological Shape: Area vs. Eccentricity")
            # Eccentricity has value 0 for circular, 1 for linear.
            fig_scat = px.scatter(df_metrics, x="Area (sq px)", y="Eccentricity", 
                                  hover_name="Cell ID",
                                  color="Mean Intensity",
                                  color_continuous_scale=px.colors.sequential.Plasma,
                                  labels={"Area (sq px)": "Cell Area (px)", "Eccentricity": "Eccentricity (Elongation)"})
            fig_scat.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#94a3b8'),
                margin=dict(l=10, r=10, t=10, b=10),
                height=260,
                xaxis=dict(showgrid=False),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_scat, use_container_width=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Data View & Download Report
        st.markdown("### 📋 Extracted Feature Database Table")
        st.dataframe(df_metrics, use_container_width=True)
        
        # Report download helper
        metadata = {
            "Analysis Type": "Microscopy Quantitative Cell Analysis",
            "Thresholding Method": thresh_method,
            "Gaussian Blur Kernel": f"{blur_kernel}x{blur_kernel}",
            "Morphological Operation": morph_op,
            "Morphology Kernel": f"{morph_kernel_size}x{morph_kernel_size}",
            "Watershed Segmentation Enabled": str(enable_watershed),
            "Watershed Min Distance Peak": f"{min_dist_watershed}px",
            "Minimum Cell Area Filter": f"{min_cell_area} px",
            "Maximum Cell Area Filter": f"{max_cell_area} px",
            "Total Cells Counted": num_cells
        }
        
        from modules.utils import generate_report_download_button
        generate_report_download_button(df_metrics, metadata, "microscopy")
    else:
        st.warning("⚠️ No cells detected. Adjust threshold and sizing parameters on the sidebar control panel.")
