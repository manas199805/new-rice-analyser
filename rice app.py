import cv2
import numpy as np
import streamlit as st
from PIL import Image

# -------------------------------------------------------------------------
# 1. CORE ANALYTICAL LOGIC (GRAINMASTER COMPUTER VISION ENGINE)
# -------------------------------------------------------------------------
def analyze_rice_backend(opencv_image, pixel_to_mm_ratio):
    """
    Backend processing engine. Computes grain dimensions via distance matrix, 
    categorizes them under BIS rules, and returns metrics with a color-coded image.
    """
    gray = cv2.cvtColor(opencv_image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    total_length = 0.0
    total_lb_ratio = 0.0
    valid_grain_count = 0
    
    counts = {"sound": 0, "big": 0, "medium": 0, "small": 0, "fragments": 0}
    weights = {"sound": 0.0, "big": 0.0, "medium": 0.0, "small": 0.0, "fragments": 0.0}
    RICE_DENSITY = 1.25 # mg/mm^3
    
    output_img = opencv_image.copy()
    
    for contour in contours:
        if cv2.contourArea(contour) < 45:
            continue
            
        rect = cv2.minAreaRect(contour)
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        
        # --- Rotation Flip Resolved via Point-to-Point Distance Matrix ---
        try:
            pts = contour.reshape(-1, 2)
            dist_matrix = np.sqrt(np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1))
            actual_length = np.max(dist_matrix) * pixel_to_mm_ratio
        except:
            (_, _), (w, l) = rect
            actual_length = max(w, l) * pixel_to_mm_ratio

        # Calculate accurate width using Area / Length ratio mapping
        area_mm = cv2.contourArea(contour) * (pixel_to_mm_ratio ** 2)
        actual_width = area_mm / actual_length if actual_length > 0 else 1.0
        lb_ratio = actual_length / actual_width
        
        # Ignore anomalous structural data artifacts
        if lb_ratio > 5.0 or actual_length > 15.0:
            continue
            
        # 3D Volume Spheroid Equation: V = (pi / 6) * Length * Width^2
        estimated_volume_mm3 = (np.pi / 6.0) * actual_length * (actual_width ** 2)
        estimated_weight_mg = estimated_volume_mm3 * RICE_DENSITY
        
        total_length += actual_length
        total_lb_ratio += lb_ratio
        valid_grain_count += 1
        
        # --- Strict Government BIS Sorting Rules ---
        if actual_length >= 4.0:
            counts["sound"] += 1
            weights["sound"] += estimated_weight_mg
            color = (0, 255, 0)       # Green
        elif 3.5 <= actual_length < 4.0:
            counts["big"] += 1
            weights["big"] += estimated_weight_mg
            color = (255, 255, 0)     # Yellow
        elif 2.5 <= actual_length < 3.5:
            counts["medium"] += 1
            weights["medium"] += estimated_weight_mg
            color = (255, 165, 0)     # Orange
        elif 1.5 <= actual_length < 2.5:
            counts["small"] += 1
            weights["small"] += estimated_weight_mg
            color = (255, 0, 255)     # Purple
        else:
            counts["fragments"] += 1
            weights["fragments"] += estimated_weight_mg
            color = (255, 0, 0)       # Red
            
        cv2.drawContours(output_img, [box], 0, color, 1)
        
    total_sample_weight_mg = sum(weights.values())
    
    metrics = {
        "valid_count": valid_grain_count,
        "avg_length": total_length / valid_grain_count if valid_grain_count > 0 else 0,
        "avg_lb": total_lb_ratio / valid_grain_count if valid_grain_count > 0 else 0,
        "total_mass_g": total_sample_weight_mg / 1000.0,
        "counts": counts,
        "weights": weights,
        "total_weight_mg": total_sample_weight_mg
    }
    
    return output_img, metrics

# -------------------------------------------------------------------------
# 2. STREAMLIT USER INTERFACE DESIGN (GRAINMASTER HOME PANELS)
# -------------------------------------------------------------------------
st.set_page_config(page_title="GrainMaster AI Analyzer Workspace", layout="wide")

st.title("🌾 GrainMaster Custom AI Quality Workspace")
st.markdown("Upload your sample profile image to generate dynamic physical classification metrics.")

# Sidebar Controls
st.sidebar.header("⚙️ Analyzer Configurations")
ratio_input = st.sidebar.slider("Sensor Calibration Factor (pixel_to_mm)", 0.05, 0.30, 0.184, step=0.001)

st.sidebar.markdown("""
### 📊 Classification Legend:
* 🟩 **Sound Kernels**: $\ge$ 4.0 mm
* 🟨 **Big Broken**: 3.5 - 4.0 mm
* 🟧 **Medium Broken**: 2.5 - 3.5 mm
* 🟪 **Small Broken**: 1.5 - 2.5 mm
* 🟥 **Fragments**: $<$ 1.5 mm
""")

# File Uploader Interface
uploaded_file = st.file_uploader("Drop your sample photograph here (JPG, PNG, JPEG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file)
    opencv_img = np.array(pil_image)
    opencv_img = cv2.cvtColor(opencv_img, cv2.COLOR_RGB2BGR)
    
    with st.spinner("Executing Computer Vision Classification Models..."):
        annotated_img, data = analyze_rice_backend(opencv_img, ratio_input)
        
    if data["valid_count"] > 0:
        total_wt = data["total_weight_mg"]
        total_ct = data["valid_count"]
        
        # --- CRITICAL FIX: Explicit namespace generation right before UI cards draw ---
        sound_ct_pct = (data['counts']['sound'] / total_ct) * 100 if total_ct > 0 else 0.0
        sound_wt_pct = (data['weights']['sound'] / total_wt) * 100 if total_wt > 0 else 0.0
        
        broken_count_total = total_ct - data['counts']['sound']
        broken_weight_total = total_wt - data['weights']['sound']
        
        broken_ct_pct = (broken_count_total / total_ct) * 100 if total_ct > 0 else 0.0
        broken_wt_pct = (broken_weight_total / total_wt) * 100 if total_wt > 0 else 0.0

        # Layout metrics display cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Grains Evaluated", f"{data['valid_count']} grains")
        with col2:
            st.metric("Average Length", f"{data['avg_length']:.2f} mm")
        with col3:
            st.metric("L/B Shape Aspect Ratio", f"{data['avg_lb']:.2f}")
        with col4:
            st.metric("Estimated Mass Weight", f"{data['total_mass_g']:.3f} grams")
            
        st.markdown("---")
        
        view_col1, view_col2 = st.columns([1, 1])
        
        with view_col1:
            st.subheader("🖼️ Computer Vision Target Mapping")
            st.image(cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB), use_container_width=True)
            
        with view_col2:
            st.subheader("📋 Comprehensive Quality Grading Report")
            
            # Summary Metrics Info Blocks using guaranteed local namespace references
            st.info(f"**Good Head Rice Yield:** {sound_ct_pct:.1f}% by Count | **{sound_wt_pct:.1f}% by Weight**")
            st.warning(f"**Total Damaged/Broken Yield:** {broken_ct_pct:.1f}% by Count | **{broken_wt_pct:.1f}% by Weight**")
            
            st.markdown("### Government BIS Mass Breakdown")
            
            breakdown_data = {
                "Category Class": ["Big Broken", "Medium Broken", "Small Broken", "Fragments"],
                "Count Share %": [
                    f"{(data['counts']['big']/total_ct)*100:.1f}%" if total_ct > 0 else "0.0%",
                    f"{(data['counts']['medium']/total_ct)*100:.1f}%" if total_ct > 0 else "0.0%",
                    f"{(data['counts']['small']/total_ct)*100:.1f}%" if total_ct > 0 else "0.0%",
                    f"{(data['counts']['fragments']/total_ct)*100:.1f}%" if total_ct > 0 else "0.0%"
                ],
                "Commercial Mass Share % (By Weight)": [
                    f"{(data['weights']['big']/total_wt)*100:.1f}%" if total_wt > 0 else "0.0%",
                    f"{(data['weights']['medium']/total_wt)*100:.1f}%" if total_wt > 0 else "0.0%",
                    f"{(data['weights']['small']/total_wt)*100:.1f}%" if total_wt > 0 else "0.0%",
                    f"{(data['weights']['fragments']/total_wt)*100:.1f}%" if total_wt > 0 else "0.0%"
                ]
            }
            st.table(breakdown_data)
            
            st.markdown("### 📝 Text Report Generated")
            
            # Single-line string concatenation safely avoiding multi-line parsing errors
            text_report = (
                "```text\n"
                "==================================================\n"
                "              GRAINMASTER LAB REPORT               \n"
                "==================================================\n"
                f"Average Length : {data['avg_length']:.2f} mm\n"
                f"L/B Ratio Avg  : {data['avg_lb']:.2f}\n"
                f"No of Grains   : {data['valid_count']}\n"
                f"Estimated Mass : {data['total_mass_g']:.3f} grams\n"
                "--------------------------------------------------\n"
                f"Broken Metrics : {broken_ct_pct:.1f}% (by Count) | {broken_wt_pct:.1f}% (by Weight)\n"
                f"Good Kernel    : {sound_ct_pct:.1f}% (by Count) | {sound_wt_pct:.1f}% (by Weight)\n"
                "--------------------------------------------------\n"
                "Regards,\n"
                "GrainMaster Pvt. Ltd.\n"
                "```"
            )
            st.markdown(text_report)
    else:
        st.error("Processing Flag Error: No valid grain contours could be isolated. Verify background contrast profiles.")