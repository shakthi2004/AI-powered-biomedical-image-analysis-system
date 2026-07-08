import streamlit as st
import base64
import pandas as pd
from datetime import datetime

def inject_custom_css():
    """Injects premium, custom styling with dark-mode glassmorphism and modern fonts."""
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
        
        /* Apply fonts */
        html, body, [class*="css"], .stApp {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
            color: #f1f5f9 !important;
        }

        /* App Background - subtle dark mesh gradient */
        .stApp {
            background-color: #0b0c10;
            background-image: 
                radial-gradient(at 0% 0%, rgba(31, 38, 135, 0.15) 0px, transparent 50%),
                radial-gradient(at 50% 0%, rgba(99, 102, 241, 0.1) 0px, transparent 50%),
                radial-gradient(at 100% 100%, rgba(139, 92, 246, 0.15) 0px, transparent 50%);
            background-attachment: fixed;
        }

        /* Universal high-contrast text and paragraph sizing */
        .stApp p, .stApp li, .stApp td, .stApp th {
            color: #e2e8f0 !important;
            font-size: 0.975rem !important;
            line-height: 1.6 !important;
        }

        /* Headers and title elements */
        h1, h2, h3, h4, h5, h6 {
            color: #ffffff !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em !important;
        }

        /* Bolds and emphases */
        strong, b {
            color: #ffffff !important;
            font-weight: 700 !important;
        }

        /* Glassmorphism sidebar */
        [data-testid="stSidebar"] {
            background: rgba(15, 23, 42, 0.8) !important;
            backdrop-filter: blur(16px) !important;
            -webkit-backdrop-filter: blur(16px) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.08) !important;
        }

        /* High-contrast widget labels for inputs, selectboxes, sliders */
        label, [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, .stRadio label p {
            color: #ffffff !important;
            font-weight: 600 !important;
            font-size: 0.975rem !important;
            opacity: 1 !important;
        }

        /* Sidebar specific typography highlights */
        [data-testid="stSidebar"] p, 
        [data-testid="stSidebar"] span, 
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #ffffff !important;
            text-shadow: 0 1px 2px rgba(0, 0, 0, 0.4) !important;
        }

        /* Custom top header style */
        .header-title-container {
            padding: 1.5rem 0rem;
            text-align: center;
        }
        
        .header-title-text {
            background: linear-gradient(135deg, #a78bfa 0%, #6366f1 50%, #3b82f6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 3rem;
            font-weight: 800;
            letter-spacing: -0.05em;
            margin-bottom: 0.25rem;
        }
        
        .header-subtitle-text {
            color: #cbd5e1 !important;
            font-size: 1.1rem;
            font-weight: 500;
        }

        /* Metric Cards styling - Glowing Glassmorphic Cards */
        div[data-testid="metric-container"] {
            background: rgba(30, 41, 59, 0.55) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 12px !important;
            padding: 16px 20px !important;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.3) !important;
            backdrop-filter: blur(8px) !important;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        }

        div[data-testid="metric-container"]:hover {
            border-color: rgba(99, 102, 241, 0.5) !important;
            box-shadow: 0 8px 30px rgba(99, 102, 241, 0.25) !important;
            transform: translateY(-2px) !important;
        }

        /* Label Color */
        label[data-testid="stMetricLabel"] p {
            color: #cbd5e1 !important;
            font-size: 0.9rem !important;
            font-weight: 600 !important;
            letter-spacing: 0.05em !important;
            text-transform: uppercase !important;
        }

        /* Value Color */
        div[data-testid="stMetricValue"] div {
            color: #ffffff !important;
            font-size: 2rem !important;
            font-weight: 800 !important;
        }

        /* Custom CSS Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(15, 23, 42, 0.55) !important;
            padding: 6px;
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.08);
        }

        .stTabs [data-baseweb="tab"] {
            height: 42px !important;
            white-space: pre-wrap;
            background-color: transparent !important;
            border-radius: 8px !important;
            border: none !important;
            color: #cbd5e1 !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            padding: 0px 20px !important;
            transition: all 0.2s ease-in-out !important;
        }

        .stTabs [aria-selected="true"] {
            background-color: rgba(99, 102, 241, 0.25) !important;
            color: #ffffff !important;
            border: 1px solid rgba(99, 102, 241, 0.45) !important;
            font-weight: 700 !important;
            box-shadow: 0 0 12px rgba(99, 102, 241, 0.15) !important;
        }

        /* Buttons styling */
        .stButton>button {
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 10px 24px !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
            transition: all 0.2s ease-in-out !important;
            width: 100% !important;
        }

        .stButton>button:hover {
            background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%) !important;
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
            transform: translateY(-1px) !important;
        }

        .stButton>button:active {
            transform: translateY(1px) !important;
        }

        /* Select box, text input, number input etc. styling */
        div[data-baseweb="select"], .stNumberInput input, .stTextInput input {
            background-color: rgba(15, 23, 42, 0.85) !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
            color: #ffffff !important;
            border-radius: 8px !important;
        }

        /* Dropdown options rendering */
        div[role="listbox"] ul li, div[role="listbox"] div {
            color: #ffffff !important;
            background-color: #1e293b !important;
        }

        div[role="listbox"] div:hover, div[role="listbox"] ul li:hover {
            background-color: #334155 !important;
        }

        /* Card custom elements */
        .card-premium {
            background: rgba(30, 41, 59, 0.55);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
            backdrop-filter: blur(12px);
        }

        .card-premium-glow {
            background: rgba(30, 41, 59, 0.6);
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 4px 24px rgba(99, 102, 241, 0.2);
            backdrop-filter: blur(12px);
        }

        .card-premium p, .card-premium-glow p, .card-premium li, .card-premium-glow li {
            color: #f1f5f9 !important;
        }

        .pulse-badge {
            background: rgba(16, 185, 129, 0.2);
            color: #34d399;
            border: 1px solid rgba(16, 185, 129, 0.45);
            border-radius: 9999px;
            padding: 4px 12px;
            font-size: 0.75rem;
            font-weight: 700;
            display: inline-block;
            animation: pulse-animation 2s infinite;
        }

        @keyframes pulse-animation {
            0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
            70% { box-shadow: 0 0 0 8px rgba(16, 185, 129, 0); }
            100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
        }
        
        /* Custom image comparison grid */
        .image-compare-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
            margin-top: 10px;
        }
        </style>
        """, unsafe_allow_html=True)

def select_input_image(dataset_key):
    """Allows user to select sample dataset or upload their own image."""
    st.sidebar.markdown("### 📥 Input Source Selection")
    source_type = st.sidebar.radio(
        "Choose Image Source",
        ["Use Preloaded Sample Dataset", "Upload Custom Image"],
        key=f"{dataset_key}_source"
    )
    
    uploaded_file = None
    sample_selected = None
    
    if source_type == "Upload Custom Image":
        uploaded_file = st.sidebar.file_uploader(
            "Upload Image (PNG, JPG, TIFF)",
            type=["png", "jpg", "jpeg", "tif", "tiff"],
            key=f"{dataset_key}_uploader"
        )
    else:
        if dataset_key == "microscopy":
            samples = {
                "Fluorescent Nuclei Staining (DAPI/GFP)": "datasets/microscopy_fluorescence.png",
                "Tissue Histopathology Staining (H&E)": "datasets/microscopy_he_tissue.png"
            }
            sample_selected = st.sidebar.selectbox("Choose microscopy sample", list(samples.keys()), key=f"{dataset_key}_sample")
            sample_path = samples[sample_selected]
        elif dataset_key == "medical":
            samples = {
                "Brain MRI 3D Scan (Hyperintense Lesion)": "datasets/brain_mri",
                "Chest CT 3D Scan (Pulmonary Nodule)": "datasets/lung_ct"
            }
            sample_selected = st.sidebar.selectbox("Choose medical scan sample", list(samples.keys()), key=f"{dataset_key}_sample")
            sample_path = samples[sample_selected]
        else: # deep learning
            samples = {
                "Fluorescent Tissue Cell Culture": "datasets/microscopy_fluorescence.png",
                "Histological Biopsy Sample": "datasets/microscopy_he_tissue.png"
            }
            sample_selected = st.sidebar.selectbox("Choose model sample", list(samples.keys()), key=f"{dataset_key}_sample")
            sample_path = samples[sample_selected]
            
        return "sample", sample_path, sample_selected

    if uploaded_file is not None:
        return "upload", uploaded_file, uploaded_file.name
    return "none", None, None

def generate_report_download_button(df_analysis, metadata, key_prefix):
    """Generates a downloadable CSV analysis report file."""
    # Convert dataframe to CSV
    csv = df_analysis.to_csv(index=False)
    
    # Create descriptive summary text
    summary = f"""======================================================
BIOMEDICAL IMAGING QUANTITATIVE ANALYSIS REPORT
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
======================================================
ANALYSIS RUN METADATA:
"""
    for k, v in metadata.items():
        summary += f"- {k}: {v}\n"
    
    summary += "\nSUMMARY METRICS:\n"
    summary += f"- Total Features Detected: {len(df_analysis)}\n"
    
    if len(df_analysis) > 0 and 'area' in df_analysis.columns:
        summary += f"- Average Area (pixels): {df_analysis['area'].mean():.2f}\n"
        summary += f"- Std Dev of Area: {df_analysis['area'].std():.2f}\n"
    if len(df_analysis) > 0 and 'mean_intensity' in df_analysis.columns:
        summary += f"- Average Intensity: {df_analysis['mean_intensity'].mean():.2f}\n"
    
    summary += "\nDETAILED EXPORT DATA (CSV follows below):\n"
    summary += csv
    
    # Encode as Base64 for download
    b64 = base64.b64encode(summary.encode()).decode()
    filename = f"biomedical_analysis_{key_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    href = f'<a href="data:file/txt;base64,{b64}" download="{filename}" style="text-decoration:none;"><button style="background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important; color: white; border: none; border-radius: 8px; padding: 12px 24px; font-weight: 600; width: 100%; box-shadow: 0 4px 14px rgba(16, 185, 129, 0.4); cursor: pointer;">📥 Download Diagnostic Report</button></a>'
    
    st.markdown(href, unsafe_allow_html=True)
