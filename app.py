"""
3D Auto System - Simplified UI
Clean architecture with easy-to-use interface
"""
import streamlit as st
import cv2
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.application.drowsiness_service import DrowsinessDetectionService


def configure_page():
    """Configure Streamlit page"""
    st.set_page_config(
        page_title="3D Auto System",
        page_icon="🚗",
        layout="centered"
    )
    
    st.markdown("""
        <style>
        .main { padding: 2rem; }
        .stButton>button {
            width: 100%;
            padding: 1rem;
            font-size: 18px;
        }
        </style>
    """, unsafe_allow_html=True)


def main():
    """Main application"""
    configure_page()
    
    # Header
    st.title("🚗 3D Auto System")
    st.subheader("Drowsiness Detection")
    st.markdown("---")
    
    # Instructions
    st.info("""
    **How to Use:**
    1. Upload an image with a face to test the detection
    2. The system will analyze eye closure patterns
    3. Results will show if drowsiness is detected
    """)
    
    # Detection parameters
    with st.expander("⚙️ Detection Settings"):
        threshold = st.slider(
            "Alert Threshold (consecutive frames)", 
            1, 50, 20,
            help="Number of consecutive drowsy frames before alerting"
        )
        st.caption("Lower values = more sensitive detection")
    
    st.markdown("---")
    
    # Image upload
    st.subheader("📸 Upload Test Image")
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear face image for testing"
    )
    
    if uploaded_file:
        # Read and process image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if image is None:
            st.error("❌ Failed to load image. Please try another file.")
            return
        
        # Create detection service
        service = DrowsinessDetectionService(threshold_frames=threshold)
        
        # Process image
        with st.spinner("Processing..."):
            processed_image = service.process_frame(image)
        
        # Display results side by side
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Original**")
            st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), use_column_width=True)
        
        with col2:
            st.markdown("**Detection Result**")
            st.image(cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB), use_column_width=True)
        
        # Show status
        st.markdown("---")
        if service.is_drowsy:
            st.error("⚠️ **DROWSINESS DETECTED**")
            st.warning("Eyes appear closed - driver may be drowsy")
        else:
            st.success("✅ **DRIVER ALERT**")
            st.info("Eyes are open - driver appears alert")
    
    else:
        st.markdown("👆 **Upload an image to begin testing**")
    
    # Footer with info
    st.markdown("---")
    with st.expander("ℹ️ About This System"):
        st.markdown("""
        ### Detection Method
        Uses **Eye Aspect Ratio (EAR)** algorithm:
        - Detects facial landmarks with MediaPipe
        - Calculates eye openness ratio
        - Tracks consecutive closed-eye frames
        - Triggers alert when threshold exceeded
        
        ### For Real-Time Detection
        Run the desktop application for live webcam monitoring:
        ```bash
        python run_detection.py
        ```
        
        ### Architecture
        Built with Clean Architecture principles:
        - **Domain Layer**: Core detection algorithms
        - **Application Layer**: Service orchestration  
        - **Infrastructure Layer**: MediaPipe/OpenCV integration
        - **Presentation Layer**: Streamlit UI
        """)


if __name__ == "__main__":
    main()
