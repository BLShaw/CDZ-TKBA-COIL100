import streamlit as st
import time
import numpy as np
import os
import cv2
import librosa
import torch
from PIL import Image
from processing import load_system, process_image, process_audio, dream_audio, dream_visual
from src.config import Config

# --- 1. Page Config ---
st.set_page_config(
    page_title="CDZ-TKBA Simulator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. CSS Injection ---
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

css_path = os.path.join(os.path.dirname(__file__), 'style.css')
if os.path.exists(css_path):
    local_css(css_path)

# --- 3. Sidebar & System Load ---
st.sidebar.title("CDZ-TKBA Simulator")
st.sidebar.markdown("---")

# Load Brain (Cached)
with st.spinner("Initializing Cognitive Architecture..."):
    brain, visual_ae, audio_ae, memory_bank = load_system()

if brain is None:
    st.error("CRITICAL ERROR: Neural Weights Missing. Check configuration.")
    st.stop()

# System Stats
st.sidebar.header("Network Topology")
col_s1, col_s2 = st.sidebar.columns(2)
with col_s1:
    st.metric("Cortical Nodes", len(brain.get_cortex('visual').node_manager.nodes) + len(brain.get_cortex('audio').node_manager.nodes))
with col_s2:
    st.metric("Concept Clusters", len(brain.get_cortex('visual').node_manager.get_clusters()))

st.sidebar.success("● NETWORK OPERATIONAL")
st.sidebar.markdown("---")
st.sidebar.markdown("**Architecture Config:**")
st.sidebar.code(f"""
Backend: {Config.DEVICE.upper()}
Precision: FP32
Logic: CDZ-TKBA
Memory: Dynamic
""", language="yaml")

# --- 4. Main Interface ---
st.title("CDZ-TKBA: Cross-Modal Convergent Zone Simulator")
st.markdown("### Decoupled Multimodal Unsupervised Learning for Real World Agents")
st.markdown("---")

tab1, tab2 = st.tabs(["👁️ Visual Cortex (V1)", "👂 Auditory Cortex (A1)"])

# --- TAB 1: VISION ---
with tab1:
    col1, col2 = st.columns([1, 2], gap="large")
    
    with col1:
        st.subheader("Sensory Input")
        uploaded_img = st.file_uploader("Upload an image (PNG, JPG)", type=['png', 'jpg', 'jpeg'], label_visibility="collapsed")
        
        if uploaded_img:
            st.image(uploaded_img, caption="Raw Input Signal", width="stretch")
            
            with st.expander("Preprocessing configuration", expanded=True):
                enhance = st.checkbox("Apply Domain Adaptation", value=False, help="Enable background segregation and noise reduction.")
    
    with col2:
        st.subheader("Cognitive Processing")
        if uploaded_img:
            if st.button("Execute Visual Pathway", type="primary", width="stretch"):
                
                # --- Preprocessing ---
                with st.status("Propagating signals...", expanded=True) as status:
                    st.write("Encoding sensory data...")
                    
                    # Load and resize for faster processing
                    pil_img = Image.open(uploaded_img)
                    
                    # Resize large images to max 500px for faster GrabCut processing
                    MAX_DIM = 500
                    orig_w, orig_h = pil_img.size
                    if orig_w > MAX_DIM or orig_h > MAX_DIM:
                        if orig_w > orig_h:
                            # Landscape
                            new_w = MAX_DIM
                            new_h = int(orig_h * (MAX_DIM / orig_w))
                        else:
                            # Portrait or square
                            new_h = MAX_DIM
                            new_w = int(orig_w * (MAX_DIM / orig_h))
                        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
                        status.write(f"Resized: {orig_w}x{orig_h} → {new_w}x{new_h}")
                    
                    img_to_process = pil_img
                    
                    if enhance:
                        status.write("Applying Domain Adaptation (Background Segregation)...")
                        
                        mask = None
                        open_cv_image = None

                        # 1. Check Transparency (RGBA)
                        if pil_img.mode == 'RGBA':
                            # Use Alpha Channel as Mask
                            np_img = np.array(pil_img)
                            rgb = np_img[:,:,:3]
                            alpha = np_img[:,:,3]
                            mask = (alpha > 10).astype(np.uint8) * 255
                            
                            # Convert RGB to OpenCV BGR
                            open_cv_image = rgb[:, :, ::-1].copy() 
                        else:
                            # 2. GrabCut-based Segmentation (more robust than Otsu)
                            open_cv_image = np.array(pil_img.convert('RGB'))[:, :, ::-1].copy()
                            h, w = open_cv_image.shape[:2]
                            
                            # Initialize mask for GrabCut
                            gc_mask = np.zeros((h, w), np.uint8)
                            
                            # Define rectangle covering center 80% of image (assume object is centered)
                            margin_x = int(w * 0.05)
                            margin_y = int(h * 0.05)
                            rect = (margin_x, margin_y, w - 2*margin_x, h - 2*margin_y)
                            
                            # GrabCut models
                            bgd_model = np.zeros((1, 65), np.float64)
                            fgd_model = np.zeros((1, 65), np.float64)
                            
                            try:
                                # Run GrabCut (5 iterations is usually enough)
                                cv2.grabCut(open_cv_image, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
                                
                                # Convert GrabCut mask to binary (0,2 = background, 1,3 = foreground)
                                mask = np.where((gc_mask == 2) | (gc_mask == 0), 0, 255).astype('uint8')
                            except Exception:
                                # Fallback to simple color-based detection if GrabCut fails
                                # Detect near-white pixels as background
                                hsv = cv2.cvtColor(open_cv_image, cv2.COLOR_BGR2HSV)
                                # White/light gray: low saturation, high value
                                lower_bg = np.array([0, 0, 200])
                                upper_bg = np.array([180, 30, 255])
                                bg_mask = cv2.inRange(hsv, lower_bg, upper_bg)
                                mask = cv2.bitwise_not(bg_mask)
                            
                            # Clean up mask with morphological operations
                            kernel = np.ones((5, 5), np.uint8)
                            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
                            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
                            
                            # Fill holes - find contours and fill
                            contours_fill, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                            if contours_fill:
                                cv2.drawContours(mask, contours_fill, -1, 255, cv2.FILLED)

                        # 3. Background Replacement
                        bg_color = (26, 26, 26)
                        bg_img = np.full_like(open_cv_image, bg_color)
                        
                        final_img = np.where(mask[..., None] > 0, open_cv_image, bg_img)
                        
                        # Assign thresh for contour logic below
                        thresh = mask

                        # 4. Find Contours & Crop
                        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        if contours:
                            c = max(contours, key=cv2.contourArea)
                            x, y, w, h = cv2.boundingRect(c)
                            if w > 20 and h > 20:
                                crop = final_img[y:y+h, x:x+w]
                                h_c, w_c = crop.shape[:2]
                                dim = max(h_c, w_c)
                                square = np.full((dim, dim, 3), bg_color, dtype=np.uint8)
                                y_off = (dim - h_c) // 2
                                x_off = (dim - w_c) // 2
                                square[y_off:y_off+h_c, x_off:x_off+w_c] = crop
                                img_to_process = Image.fromarray(cv2.cvtColor(square, cv2.COLOR_BGR2RGB))
                    
                    # 1. Encode
                    z_visual, _ = process_image(img_to_process, visual_ae)
                    status.write("Latent vector extracted.")
                    
                    # 2. Recognition
                    visual_cluster = brain.get_cortex('visual').receive_sensory_input(z_visual, learn=False)
                    status.update(label="Processing Complete", state="complete")
                    
                # --- Results Grid ---
                r1, r2, r3 = st.columns(3)
                
                with r1:
                    st.markdown("**Processed Input**")
                    st.image(img_to_process, width="stretch")
                
                with r2:
                    st.markdown("**Classification Result**")
                    if visual_cluster:
                        # Extract friendly cluster ID from internal name
                        cluster_id = visual_cluster.name.split('_')[-1]
                        st.metric("Cluster ID", f"#{cluster_id}")
                        st.caption(f"Full: {visual_cluster.name}")
                    else:
                        st.warning("Unrecognized Pattern")
                
                with r3:
                    st.markdown("**Cross-Modal Association**")
                    if visual_cluster:
                        linked = brain.cdz.get_linked_clusters(visual_cluster)
                        if linked:
                            best_audio_cluster = max(linked, key=linked.get)
                            st.info(f"Auditory Link: {best_audio_cluster.name}")
                            st.progress(linked[best_audio_cluster])
                            
                            # Dreaming
                            z_audio_dream = best_audio_cluster.get_centroid()
                            with st.spinner("Generating audio hallucination..."):
                                waveform, sr = dream_audio(z_audio_dream, audio_ae)
                            st.audio(waveform, sample_rate=sr)
                        else:
                            st.caption("No strong multimodal links")

# --- TAB 2: AUDIO ---
with tab2:
    col_a, col_b = st.columns([1, 2], gap="large")
    
    with col_a:
        st.subheader("Auditory Input")
        uploaded_audio = st.file_uploader("Upload audio (WAV)", type=['wav'], label_visibility="collapsed")
        
        if uploaded_audio:
            st.audio(uploaded_audio)
            with st.expander("Analysis Configuration", expanded=True):
                enable_robust = st.checkbox("Multi-Pass Ensemble", value=True, help="Temporal augmentation for robust classification.")
            
    with col_b:
        st.subheader("Cortical Analysis")
        if uploaded_audio:
            if st.button("Execute Auditory Pathway", type="primary", width="stretch"):
                final_candidates = []
                
                with st.status("Analyzing temporal features...", expanded=True) as status:
                    # 1. Encode Main
                    status.write("Generating Spectrogram...")
                    try:
                        z_audio, spec = process_audio(uploaded_audio, audio_ae)
                    except Exception as e:
                        st.error(f"Audio processing failed: {e}")
                        st.info("Tip: Ensure the audio is a valid WAV file with sufficient duration.")
                        st.stop()
                    
                    # 2. Robustness Logic
                    if enable_robust:
                        status.write("Running Time-Stretch Augmentation (x0.9, x1.0, x1.1)...")
                        uploaded_audio.seek(0)
                        y, sr = librosa.load(uploaded_audio, sr=None)
                        speeds = [0.9, 1.0, 1.1]
                        votes = {}
                        c_objs = {}
                        
                        with torch.no_grad():  # Prevent gradient computation for memory efficiency
                            for speed in speeds:
                                y_stretched = librosa.effects.time_stretch(y, rate=speed)
                                y_trim, _ = librosa.effects.trim(y_stretched)
                                mel_spec = librosa.feature.melspectrogram(y=y_trim, sr=sr, n_mels=Config.AUDIO_SPEC_SIZE, fmax=8000)
                                mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
                                spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
                                # Use from_numpy for zero-copy tensor creation
                                spec_t = torch.from_numpy(spec_norm.astype(np.float32)).unsqueeze(0).unsqueeze(0)
                                spec_resized = torch.nn.functional.interpolate(spec_t, size=(Config.AUDIO_SPEC_SIZE, Config.AUDIO_SPEC_SIZE))
                                z_p = audio_ae.get_encoding(spec_resized.to(Config.DEVICE)).cpu().numpy()[0]
                                top_k = brain.get_cortex('audio').node_manager.get_top_k_clusters(z_p, k=3)
                                for rank, (clus, dist) in enumerate(top_k):
                                    weight = (3 - rank) * (1.0 - dist)
                                    votes[clus.name] = votes.get(clus.name, 0) + weight
                                    c_objs[clus.name] = clus
                        
                        # Clear CUDA cache after batch processing
                        if Config.DEVICE == 'cuda':
                            torch.cuda.empty_cache()
                        
                        sorted_votes = sorted(votes.items(), key=lambda x: x[1], reverse=True)
                        final_candidates = [(c_objs[name], 1.0 - (score/10.0)) for name, score in sorted_votes[:3]]
                        status.write("Consolidation complete.")
                    else:
                        final_candidates = brain.get_cortex('audio').node_manager.get_top_k_clusters(z_audio, k=3)
                    
                    # PERSIST RESULTS
                    st.session_state['audio_res'] = {
                        'z': z_audio,
                        'spec': spec,
                        'cands': final_candidates
                    }
                    status.update(label="Analysis Complete", state="complete")

            # RENDER RESULTS FROM STATE
            if 'audio_res' in st.session_state:
                res = st.session_state['audio_res']
                z_audio = res['z']
                spec = res['spec']
                final_candidates = res['cands']

                # --- Results Grid ---
                ar1, ar2, ar3 = st.columns(3)
                
                with ar1:
                    st.markdown("**Cochlear Spectrogram**")
                    st.image(spec, width="stretch")
                    # Reconstruct
                    rec_wave, rec_sr = dream_audio(z_audio, audio_ae)
                    st.audio(rec_wave, sample_rate=rec_sr)
                    st.caption("Reconstruction")

                with ar2:
                    st.markdown("**Recognition Candidates**")
                    selected_cluster = None
                    if final_candidates:
                        # Create mapping for selection
                        options = []
                        c_map = {}
                        for i, (cand, score) in enumerate(final_candidates):
                            label = f"{cand.name} (Score: {score:.2f})" 
                            options.append(label)
                            c_map[label] = cand
                        
                        sel_label = st.radio("Select to Visualize:", options, label_visibility="collapsed")
                        selected_cluster = c_map.get(sel_label) if sel_label else None
                    else:
                        st.warning("No matches found.")

                with ar3:
                    st.markdown("**Visual Hallucination**")
                    if selected_cluster:
                        linked = brain.cdz.get_linked_clusters(selected_cluster)
                        if linked:
                            best_visual_cluster = max(linked, key=linked.get)
                            z_visual_dream = best_visual_cluster.get_centroid()
                            dream_img = dream_visual(z_visual_dream, visual_ae, memory_bank)
                            st.image(dream_img, caption=f"Imagined '{selected_cluster.name}'", width="stretch")
                        else:
                            st.caption("No visual memory linked.")
                            st.info("Tip: This Audio concept hasn't been associated with a Visual concept yet.")
                    else:
                        st.write("Waiting for selection...")

# --- Footer ---
st.markdown("---")
st.caption(f"**System Backend:** {Config.DEVICE} | **Architecture:** CDZ-TKBA")
