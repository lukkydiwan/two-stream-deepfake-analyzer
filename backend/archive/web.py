import streamlit as st
import cv2
import torch
import numpy as np
from PIL import Image
from scripts.srm import SRMLayer # Using your existing srm.py
# from scripts.pipeline import TwoStreamNet # Assuming your model class is here

st.set_page_config(page_title="Forensic-Net UI", layout="wide")

st.title("🛡️ Forensic-Net: Two-Stream Deepfake Analyzer")
st.sidebar.info("Engineering Project: IIIT Manipur")

uploaded_video = st.file_uploader("Upload a video for forensic analysis", type=['mp4', 'avi'])

if uploaded_video:
    # Save to raw_videos folder
    save_path = f"raw_videos/{uploaded_video.name}"
    with open(save_path, "wb") as f:
        f.write(uploaded_video.read())
    
    st.video(save_path)
    
    if st.button("🔍 Run Forensic Analysis"):
        # 1. Logic to extract frames (calling your frame.ipynb logic)
        st.write("Extracting and Aligning ROI via MTCNN...")
        
        # 2. Run Inference
        # (Placeholder for your model logic)
        prob = 0.992 # Replace with model(frame)
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Probability of Manipulation", f"{prob*100:.1f}%")
            if prob > 0.5:
                st.error("Verdict: SYNTHETIC (FAKE)")
            else:
                st.success("Verdict: AUTHENTIC (REAL)")
        
        with col2:
            st.write("Grad-CAM Forensic Heatmap")
            # Show a sample plot from your plots/ folder
            st.image("plots/sample_heatmap.png", caption="Localized Manipulation Artifacts")