import streamlit as st
import os

# Set page config FIRST before imports or anything
st.set_page_config(
    page_title="BioVision Engine | Computer Vision & Biomedical Analytics Platform",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Imports after page config
from modules.utils import inject_custom_css, select_input_image
from modules.microscopy import run_microscopy_analysis
from modules.medical_imaging import run_medical_imaging_analysis
from modules.deep_learning import run_deep_learning_model

def main():
    # 1. Inject styling
    inject_custom_css()
    
    # 2. Main title header
    st.markdown("""
        <div class="header-title-container">
            <h1 class="header-title-text">BIOVISION ENGINE</h1>
            <p class="header-subtitle-text">🔬 Advanced Computer Vision & Quantitative Image Analytics for Biomedical Applications</p>
        </div>
    """, unsafe_allow_html=True)
    
    # 3. Initialize tabs
    tab_microscope, tab_medical, tab_ai = st.tabs([
        "🔬 Cellular Microscopy Analytics",
        "🧠 3D Medical Scan Analytics",
        "🤖 Vision Foundation Engines"
    ])
    
    # --- TAB 1: CELLULAR MICROSCOPY ---
    with tab_microscope:
        source_type, data_source, label = select_input_image("microscopy")
        if data_source is not None:
            run_microscopy_analysis(source_type, data_source)
        else:
            st.info("💡 Please choose a preloaded micrograph or upload an image in the sidebar to begin analysis.")
            
    # --- TAB 2: MEDICAL SCAN SEGMENTATION & 3D ---
    with tab_medical:
        source_type, data_source, label = select_input_image("medical")
        if data_source is not None:
            # For 3D scans, source can be directory path
            run_medical_imaging_analysis(label, data_source)
        else:
            st.info("💡 Please choose a medical slice volume sequence in the sidebar to begin 3D rendering.")

    # --- TAB 3: DEEP LEARNING FOUNDATION MODELS ---
    with tab_ai:
        source_type, data_source, label = select_input_image("deep_learning")
        if data_source is not None:
            run_deep_learning_model(source_type, data_source)
        else:
            st.info("💡 Please choose a tissue micrograph sample in the sidebar to launch vision models.")

if __name__ == "__main__":
    main()
