import os
import numpy as np
import cv2
from PIL import Image

def generate_fluescent_nuclei():
    # Size 512x512
    img = np.zeros((512, 512, 3), dtype=np.float32)
    np.random.seed(42)
    
    # Generate ~45 nuclei
    num_nuclei = 45
    for _ in range(num_nuclei):
        # Position
        cx = np.random.randint(40, 472)
        cy = np.random.randint(40, 472)
        
        # Radii (nuclei are slightly elliptical)
        rx = np.random.randint(12, 28)
        ry = np.random.randint(12, 28)
        angle = np.random.randint(0, 180)
        
        # Intensity
        intensity_blue = np.random.uniform(0.6, 1.0)
        intensity_green = np.random.uniform(0.1, 0.4) # slight overlap/co-staining
        
        # Draw on a temp canvas for smooth Gaussian blur
        canvas = np.zeros((512, 512), dtype=np.float32)
        cv2.ellipse(canvas, (cx, cy), (rx, ry), angle, 0, 360, 1.0, -1)
        
        # Apply Gaussian blur to simulate fluorescent glow out-of-focus light
        blur_k = rx | 1 # must be odd
        canvas = cv2.GaussianBlur(canvas, (blur_k * 2 + 1, blur_k * 2 + 1), rx / 3.0)
        
        img[:, :, 2] += canvas * intensity_blue  # Blue channel (DAPI staining)
        img[:, :, 1] += canvas * intensity_green # Green channel (GFP staining)

    # Add background noise and scale to 0-255
    noise = np.random.normal(0.02, 0.015, (512, 512, 3)).astype(np.float32)
    img = np.clip(img + noise, 0, 1)
    
    # Scale to uint8
    img_uint8 = (img * 255).astype(np.uint8)
    return img_uint8

def generate_he_histopathology():
    # 512x512, white background
    img = np.ones((512, 512, 3), dtype=np.uint8) * 240
    np.random.seed(24)
    
    # Tissue matrix background (light pink cytoplasm)
    cytoplasm_mask = np.zeros((512, 512), dtype=np.uint8)
    for _ in range(12):
        cx = np.random.randint(100, 412)
        cy = np.random.randint(100, 412)
        r = np.random.randint(60, 150)
        cv2.circle(cytoplasm_mask, (cx, cy), r, 255, -1)
    
    cytoplasm_mask = cv2.GaussianBlur(cytoplasm_mask, (81, 81), 25)
    
    # Apply soft pink staining to cytoplasm regions
    # Cytoplasm is typically eosin (pink: R~225, G~160, B~195)
    for c in range(3):
        color = [190, 160, 225][c] # BGR
        img[:, :, c] = np.where(cytoplasm_mask > 20, 
                                (img[:, :, c].astype(float) - (img[:, :, c].astype(float) - color) * (cytoplasm_mask/255.0)).astype(np.uint8),
                                img[:, :, c])

    # Draw individual cells with nuclei (dark blue/purple Hematoxylin stain: R~80, G~50, B~110)
    num_cells = 60
    for _ in range(num_cells):
        # Sample cellular center within cytoplasm mask
        cx, cy = 0, 0
        for _ in range(50):
            test_x = np.random.randint(50, 462)
            test_y = np.random.randint(50, 462)
            if cytoplasm_mask[test_y, test_x] > 50:
                cx, cy = test_x, test_y
                break
        if cx == 0:
            cx, cy = np.random.randint(100, 412), np.random.randint(100, 412)
            
        rx = np.random.randint(8, 16)
        ry = np.random.randint(8, 16)
        angle = np.random.randint(0, 180)
        
        # Nucleus color (purple-blue BGR: 130, 40, 80)
        nuc_color = (np.random.randint(110, 150), np.random.randint(30, 60), np.random.randint(60, 95))
        
        # Cytoplasm border colored slightly more eosinophilic
        cv2.ellipse(img, (cx, cy), (rx + np.random.randint(10, 20), ry + np.random.randint(10, 20)), angle, 0, 360, (200, 130, 210), -1)
        # Nucleus
        cv2.ellipse(img, (cx, cy), (rx, ry), angle, 0, 360, nuc_color, -1)
        
    # Apply soft blur to represent microscopy depth-of-field
    img = cv2.GaussianBlur(img, (3, 3), 0.5)
    return img

def generate_brain_mri_slice(slice_idx=10, total_slices=20, with_lesion=True):
    # Generates a synthetic brain MRI T2-weighted slice
    # Size 256x256
    img = np.zeros((256, 256), dtype=np.float32)
    np.random.seed(1337)
    
    center = (128, 128)
    
    # Scale based on slice index to simulate 3D volume
    dist_from_mid = abs(slice_idx - total_slices/2)
    scale = 1.0 - (dist_from_mid / (total_slices/2)) * 0.7
    if scale <= 0.1:
        return np.random.normal(0.01, 0.005, (256, 256)).astype(np.float32)
    
    # Skull (outer ellipse)
    rx = int(85 * scale)
    ry = int(105 * scale)
    cv2.ellipse(img, center, (rx, ry), 0, 0, 360, 0.15, -1)
    
    # Inner brain matter boundary
    rx_inner = idx_rx = int(78 * scale)
    ry_inner = idx_ry = int(98 * scale)
    cv2.ellipse(img, center, (rx_inner, ry_inner), 0, 0, 360, 0.45, -1)
    
    # Ventricles (cerebrospinal fluid - bright in T2)
    vent_scale = 1.0 - (dist_from_mid / (total_slices/2)) * 0.3
    if vent_scale > 0.3:
        v_h = int(25 * vent_scale)
        v_w = int(10 * vent_scale)
        # Left ventricle
        cv2.ellipse(img, (115, 120), (v_w, v_h), 10, 0, 360, 0.85, -1)
        # Right ventricle
        cv2.ellipse(img, (141, 120), (v_w, v_h), -10, 0, 360, 0.85, -1)
        
    # Generate brain convolutions (gyri and sulci) using procedural noise
    x = np.linspace(-1, 1, 256)
    y = np.linspace(-1, 1, 256)
    xv, yv = np.meshgrid(x, y)
    
    brain_mask = np.zeros((256, 256), dtype=np.float32)
    cv2.ellipse(brain_mask, center, (rx_inner, ry_inner), 0, 0, 360, 1.0, -1)
    
    # Fractal noise simulation
    noise = np.sin(xv * 35) * np.cos(yv * 35) * 0.18 + np.cos(xv * 15) * np.sin(yv * 15) * 0.12
    img += noise * brain_mask
    
    # Re-apply ventricle outlines
    if vent_scale > 0.3:
        v_h = int(25 * vent_scale)
        v_w = int(10 * vent_scale)
        cv2.ellipse(img, (115, 120), (v_w, v_h), 10, 0, 360, 0.85, -1)
        cv2.ellipse(img, (141, 120), (v_w, v_h), -10, 0, 360, 0.85, -1)
        
    # Tissue types differentiation (Grey/White Matter)
    subcortical_mask = np.zeros((256, 256), dtype=np.float32)
    cv2.ellipse(subcortical_mask, center, (int(rx_inner * 0.75), int(ry_inner * 0.75)), 0, 0, 360, 1.0, -1)
    img += subcortical_mask * 0.15
    
    # Normalize brain intensity
    img = np.clip(img, 0, 1.0)
    
    # Add lesion/anomaly (say slice 7 to 13)
    if with_lesion and (7 <= slice_idx <= 14):
        # Lesion parameters
        lesion_center = (95, 100)
        # Size grows and shrinks across slices
        l_rad = int(14 * (1.0 - abs(slice_idx - 10.5) / 4.0))
        if l_rad > 2:
            lesion_mask = np.zeros((256, 256), dtype=np.float32)
            cv2.circle(lesion_mask, lesion_center, l_rad, 1.0, -1)
            # Add some roughness to lesion boundary
            lesion_noise = (np.sin(xv * 80) * np.cos(yv * 80) * 0.25).astype(np.float32)
            lesion_mask = np.clip(lesion_mask + lesion_mask * lesion_noise, 0, 1)
            # T2 lesion is usually hyperintense (bright white) and surrounded by vasogenic edema
            # Edema ring (slightly dim outer ring)
            edema_mask = np.zeros((256, 256), dtype=np.float32)
            cv2.circle(edema_mask, lesion_center, int(l_rad * 1.8), 0.45, -1)
            # Overlay edema and lesion core
            img = np.where(edema_mask > 0, np.maximum(img, 0.5), img)
            img = np.where(lesion_mask > 0.1, np.clip(img + lesion_mask * 0.4, 0, 0.95), img)
            
    # Add noise & sensor artifact lines (typical in MRI)
    r_noise = np.random.normal(0, 0.02, (256, 256)).astype(np.float32)
    img = np.clip(img + r_noise, 0, 1)
    
    # Convert to uint8 (0-255)
    img_uint8 = (img * 255).astype(np.uint8)
    return img_uint8

def generate_lung_ct_slice(slice_idx=10, total_slices=20, with_nodule=True):
    # Generates a synthetic lung CT scan slice
    # Size 256x256
    img = np.zeros((256, 256), dtype=np.float32)
    np.random.seed(84)
    
    center = (128, 128)
    dist_from_mid = abs(slice_idx - total_slices/2)
    scale = 1.0 - (dist_from_mid / (total_slices/2)) * 0.5
    
    # 1. Body Outline (very dark grey in CT chest windows, soft tissue around 0.3)
    cv2.circle(img, center, int(110 * scale), 0.35, -1)
    
    # 2. Chest Cavity/Rib Cage boundary (slightly brighter bone ring)
    # Rib cage is a thin bone circle or segments
    bone_mask = np.zeros((256, 256), dtype=np.float32)
    cv2.circle(bone_mask, center, int(103 * scale), 1.0, 3)
    # Make ribs segmented instead of a continuous ring
    for angle_deg in range(0, 360, 20):
        # Delete small segments of the circle
        cv2.ellipse(bone_mask, center, (int(103*scale), int(103*scale)), 0, angle_deg - 5, angle_deg + 5, 0, 3)
    img = np.maximum(img, bone_mask * 0.9)
    
    # 3. Lungs (very dark/black inside chest cavity - filled with air - CT attenuation is low)
    lung_mask = np.zeros((256, 256), dtype=np.float32)
    # Left Lung
    cv2.ellipse(lung_mask, (95, 128), (int(35 * scale), int(70 * scale)), -5, 0, 360, 1.0, -1)
    # Right Lung (slightly different shape, anterior indentation for heart)
    cv2.ellipse(lung_mask, (160, 128), (int(33 * scale), int(70 * scale)), 5, 0, 360, 1.0, -1)
    # Cardiac notch (indentation on left lung, which is right side of image)
    cv2.circle(lung_mask, (128, 140), int(22 * scale), 0, -1)
    
    # Air attenuation: representing lungs as low intensity (0.05) inside body (0.35)
    img = np.where(lung_mask > 0, 0.05, img)
    
    # Spine bone (dorsal bone, bright)
    cv2.rectangle(img, (122, 212), (134, 224), 0.9, -1)
    cv2.circle(img, (128, 218), int(8 * scale), 0.8, -1)
    
    # 4. Lung Vasculature (fine branching white trees inside the lungs)
    vasc_canvas = np.zeros((256, 256), dtype=np.float32)
    # Generate random branching lines or spots
    for side in [95, 160]:
        num_branches = 12
        for _ in range(num_branches):
            bx = np.random.randint(side - int(25*scale), side + int(25*scale))
            by = np.random.randint(128 - int(50*scale), 128 + int(50*scale))
            if lung_mask[by, bx] > 0.5:
                cv2.circle(vasc_canvas, (bx, by), np.random.randint(1, 4), np.random.uniform(0.3, 0.65), -1)
                # Small branch line
                end_x = bx + np.random.randint(-10, 10)
                end_y = by + np.random.randint(-15, 15)
                if lung_mask[end_y, end_x] > 0.5:
                    cv2.line(vasc_canvas, (bx, by), (end_x, end_y), np.random.uniform(0.2, 0.4), 1)
                    
    img = np.where((lung_mask > 0) & (vasc_canvas > 0), np.maximum(img, vasc_canvas), img)
    
    # 5. Heart (mediastinal outline, soft tissue density ~0.35 in center)
    heart_mask = np.zeros((256, 256), dtype=np.float32)
    cv2.ellipse(heart_mask, (126, 130), (int(25*scale), int(35*scale)), -15, 0, 360, 0.35, -1)
    img = np.maximum(img, heart_mask)
    
    # 6. Pulmonary nodule (small solid cancer nodule in left lung field - right of image)
    if with_nodule and (8 <= slice_idx <= 13):
        # Spiculated or solid nodule
        nodule_center = (165, 115)
        n_rad = int(6 * (1.0 - abs(slice_idx - 10.5) / 3.0))
        if n_rad > 1:
            nodule_mask = np.zeros((256, 256), dtype=np.float32)
            cv2.circle(nodule_mask, nodule_center, n_rad, 0.75, -1)
            # Spiculation (star-like spikes)
            for angle_deg in range(0, 360, 45):
                rad_rad = angle_deg * np.pi / 180.0
                spike_len = n_rad + np.random.randint(2, 5)
                ex = int(nodule_center[0] + spike_len * np.cos(rad_rad))
                ey = int(nodule_center[1] + spike_len * np.sin(rad_rad))
                cv2.line(nodule_mask, nodule_center, (ex, ey), 0.65, 1)
            img = np.where(nodule_mask > 0, np.maximum(img, nodule_mask), img)
            
    # Add CT scanner noise
    ct_noise = np.random.normal(0.0, 0.015, (256, 256)).astype(np.float32)
    img = np.clip(img + ct_noise, 0, 1.0)
    
    return (img * 255).astype(np.uint8)

def main():
    # Make directory
    os.makedirs("datasets", exist_ok=True)
    
    print("Generating sample microscopy fluorescence nuclei...")
    fluo = generate_fluescent_nuclei()
    Image.fromarray(fluo).save("datasets/microscopy_fluorescence.png")
    
    print("Generating sample histopathology (H&E)...")
    he = generate_he_histopathology()
    Image.fromarray(he).save("datasets/microscopy_he_tissue.png")
    
    print("Generating 3D volumes directory...")
    os.makedirs("datasets/brain_mri", exist_ok=True)
    os.makedirs("datasets/lung_ct", exist_ok=True)
    
    print("Generating Brain MRI 3D slice volume (20 slices)...")
    for i in range(20):
        slice_img = generate_brain_mri_slice(i, 20, with_lesion=True)
        Image.fromarray(slice_img).save(f"datasets/brain_mri/slice_{i:02d}.png")
        
    print("Generating Lung CT 3D slice volume (20 slices)...")
    for i in range(20):
        slice_img = generate_lung_ct_slice(i, 20, with_nodule=True)
        Image.fromarray(slice_img).save(f"datasets/lung_ct/slice_{i:02d}.png")
        
    print("Sample datasets generated successfully!")

if __name__ == "__main__":
    main()
