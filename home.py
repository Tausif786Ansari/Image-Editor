import numpy as np
import cv2
import streamlit as st
from PIL import Image
from io import BytesIO


class EditImage:
    
    def __init__(self, image: np.ndarray):
        self.original = image
        self.image = image.astype(np.float32)  # RGB, 0-255, float32
    
    def adjust_exposure(self, exposure: float):
        alpha = 2 ** (exposure / 50.0)
        self.image = cv2.convertScaleAbs(self.image, alpha=alpha, beta=0).astype(np.float32)
        
    def adjust_brilliance(self, brilliance: float):
        alpha1 = (brilliance / 100.0) + 1
        self.image = cv2.convertScaleAbs(self.image, alpha=alpha1, beta=brilliance).astype(np.float32)
        
    def adjust_highlight(self, highlight: float):
        # Normalize to 0-1 for processing
        self.image = self.image.astype(np.float32) / 255.0
        hsv = cv2.cvtColor(self.image, cv2.COLOR_RGB2HSV)  # Fixed: Use RGB
        h, s, v = cv2.split(hsv)
        mask = np.clip((v - 0.5) * 4.0, 0, 1)  # Mask for bright regions
        intensity = highlight / 50.0
        if intensity > 0:
            v = v + mask * intensity * (1.0 - v)
            s = s * (1.0 - mask * intensity * 0.8)
        else:
            v = v * (1.0 + mask * intensity * 0.6)
            s = s * (1.0 - mask * intensity * 0.5)
        hsv_adj = cv2.merge([h, np.clip(s, 0, 1), np.clip(v, 0, 1)])
        # Convert back to RGB, scale to 0-255, keep as float32
        self.image = np.clip(cv2.cvtColor(hsv_adj, cv2.COLOR_HSV2RGB) * 255, 0, 255).astype(np.float32)
        
    def adjust_shadows(self, shadow: float):
        hsv = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        mask = v < 80
        v[mask] = np.clip(v[mask] + shadow / 6, 0, 255)
        s = np.clip(s + shadow / 5, 0, 255)
        self.image = cv2.cvtColor(cv2.merge([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        self.image = cv2.convertScaleAbs(self.image, alpha=1, beta=shadow / 2.5).astype(np.float32)

    def adjust_contrast(self, contrast: float):
        lab = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2LAB)
        L, A, B = cv2.split(lab)
        L = L.astype(np.float32) / 255.0
        factor = (contrast / 50.0) * 1.2
        mean = 0.35
        L = (np.clip((L - mean) * (1 + factor) + mean, 0, 1) * 255.0).astype(np.uint8)
        self.image = cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2RGB).astype(np.float32)
     
    def adjust_brightness(self, bright: float):
        lab = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        l = np.clip(l + bright / 1.5, 0, 225)
        rgb = cv2.cvtColor(cv2.merge([l, a, b]).astype(np.uint8), cv2.COLOR_LAB2RGB)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        s = np.clip(s - bright / 2, 0, 255)
        v = np.clip(v + bright / 1.8, 0, 255)
        self.image = cv2.cvtColor(cv2.merge([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    
    def adjust_blackPoint(self, black: float):
        hsv = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        mask = v < 80
        v[mask] = np.clip(v[mask] - black / 1.2, 0, 255)
        self.image = cv2.cvtColor(cv2.merge([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
               
    def adjust_saturation(self, saturation: float):
        hsv = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        saturation = saturation * 1.9 if saturation > 0 else saturation * 4.8
        s = np.clip(s + saturation, 0, 255)  
        self.image = cv2.cvtColor(cv2.merge([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    
    def adjust_vibrance(self, vibrance: float):
        lab = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        a_real = a - 128.0
        b_real = b - 128.0
        chroma = np.sqrt(a_real**2 + b_real**2)
        max_chroma = 180.0
        normalized_chroma = np.clip(chroma / max_chroma, 0, 1)
        strength = vibrance / 40.0
        boost = 1 + strength * (1 - normalized_chroma)
        new_chroma = np.clip(chroma * boost, 0, max_chroma)
        scale = np.where(chroma > 0, new_chroma / chroma, 1)
        a_real_new = a_real * scale
        b_real_new = b_real * scale
        a_new = np.clip(a_real_new + 128.0, 0, 255)
        b_new = np.clip(b_real_new + 128.0, 0, 255)
        self.image = cv2.cvtColor(cv2.merge([l, a_new, b_new]).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    def adjust_warmth(self, temp: float):
        lab = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        factor = temp / 50.0
        a = np.clip(a + (factor * 30.0), 0, 255)
        b = np.clip(b + (factor * 25.0), 0, 255)
        self.image = cv2.cvtColor(cv2.merge([l, a, b]).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    
    def adjust_tint(self, tint: float):
        lab = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        l, a, b = cv2.split(lab)
        factor = tint / 50.0
        a = np.clip(a + (factor * 25.0), 0, 255)
        b = np.clip(b - (factor * 15.0), 0, 255)
        self.image = cv2.cvtColor(cv2.merge([l, a, b]).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
    
    def adjust_sharpness(self, sharp: float):
        image = self.image.astype(np.uint8)
        if sharp >= 0:
            factor = sharp / 10.0
        else:
            factor = sharp / 30.0
        Blurring = cv2.GaussianBlur(image, (0, 0), 3)
        self.image = cv2.addWeighted(image, 1 + factor, Blurring, -factor, 0).astype(np.float32)
    
    def adjust_noiseReduction(self, noise: float):
        if noise < 0:
            strength = abs(noise) / 50.0
            diameter = int(5 + strength * 10)
            sigma_color = 20 + strength * 60
            sigma_space = 20 + strength * 60
            self.image = cv2.bilateralFilter(self.image.astype(np.uint8), diameter, sigma_color, sigma_space).astype(np.float32)
        elif noise > 0:
            strength = noise / 50.0
            noise_intensity = strength * 30
            gauss = np.random.normal(0, noise_intensity, self.image.shape).astype(np.float32)
            noisy_img = self.image + gauss
            self.image = np.clip(noisy_img, 0, 255).astype(np.float32)
    
    def adjust_hue(self, hueShift):
        if hueShift == 0:
            return
        hsv = cv2.cvtColor(self.image.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        h, s, v = cv2.split(hsv)
        h = (h + hueShift) % 180
        self.image = cv2.cvtColor(cv2.merge([h, s, v]).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        
    def get_image(self):
        return np.clip(self.image, 0, 255).astype(np.uint8)
   
def resize_to_fit(img, max_width=1280, max_height=720):
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized        

def reset_controls():
    for key in ["Expo", "Bril", "High", "Shad", "Cont", "Brig", "Satu", "Black", "vibra", "Warm", "Tint", "Sharp", "Noise", "ColorScale"]:
        if st.session_state[key] in st.session_state:
            st.session_state[key] = "⚪ Neutral" if key == "ColorScale" else 0
    
# def slider(label, key, min_val=-50, max_val=50, step=1):
#     return st.slider(label, min_val, max_val, st.session_state.get(key, 0), step, key=key)

st.set_page_config("Image Editor",page_icon=r"C:\Users\Tausif Ansari\Downloads\picsart.webp")
st.title(":rainbow[Image Editor]")
file = st.file_uploader("Select Image",type=['jpg','jpeg','png'],on_change=reset_controls)
COLORS = {"⚪ Neutral":0,"🔴 Red": 3,"🟢 Green": 60,"🔵 Blue": 120,"🟡 Yellow": 30,"🟣 Cyan": 90,
          "🟣 Magenta": 150,"🟠 Orange": 15,"🟣 Purple": 135,"🩷 Pink": 165}

for key in ["Expo", "Bril", "High", "Shad", "Cont", "Brig", "Satu", "Black", "vibra", "Warm", "Tint", "Sharp", "Noise", "ColorScale"]:
    if key not in st.session_state:
        st.session_state[key] = "⚪ Neutral" if key == "ColorScale" else 0

    
if file:
    array = np.frombuffer(file.read(), np.uint8)
    img_rgb = cv2.imdecode(array, cv2.IMREAD_COLOR_RGB)

    original_image = resize_to_fit(img_rgb)
    working_image = original_image.copy()
    
    #sidebar controls
    with st.sidebar:
        st.button("RESET",icon="🔄",type='secondary',width='stretch',on_click=reset_controls)
            
        st.header("Controls")
        exposure = st.slider("EXPOSURE",-50,50,0,key="Expo")
        brilliance = st.slider("BRILLIANCE",-50,50,0,key="Bril")
        highlight = st.slider("HIGHLIGHT",-50,50,0,key="High")
        shadow = st.slider("SHADOW",-50,50,0,key="Shad")
        contrast = st.slider("CONTRAST",-50,50,0,key="Cont")
        brightness = st.slider("BRIGHTNESS",-50,50,0,key="Brig")
        blackPoint = st.slider("BLACK POINT",-50,50,0,key="Black")
        saturation = st.slider("SATURATION",-50,50,0,key="Satu")
        vibrance = st.slider("VIBRANCE",-50,50,0,key="vibra")
        temp = st.slider("WARMTH",-50,50,0,key="Warm")
        tint = st.slider("TINT",-50,50,0,key="Tint")
        sharpness = st.slider("SHARPNESS",-50,50,0,key="Sharp")
        noise = st.slider("NOISE REDUCTION",-50,50,0,key="Noise")
        color_options = list(COLORS.keys())
        colorSelected = st.selectbox("COLOR SCALE", options=color_options, key="ColorScale")  # No index/default
        hue_shift = COLORS[colorSelected]
    
    
    editor = EditImage(working_image)
    editor.adjust_exposure(exposure)
    editor.adjust_brilliance(brilliance)
    editor.adjust_highlight(highlight)
    editor.adjust_shadows(shadow)
    editor.adjust_contrast(contrast)
    editor.adjust_brightness(brightness)
    editor.adjust_blackPoint(blackPoint)
    editor.adjust_saturation(saturation)
    editor.adjust_vibrance(vibrance)
    editor.adjust_warmth(temp)
    editor.adjust_tint(tint)
    editor.adjust_sharpness(sharpness)
    editor.adjust_noiseReduction(noise)
    editor.adjust_hue(hue_shift)
    edited_img = editor.get_image().copy()

        # Display
    cols = st.columns(2)
    with cols[0]:
        show_org_img = st.toggle("Original Image")
      
    if show_org_img:
        st.image(original_image, 'Original Image')  # Always show untouched original
    else:
        st.image(edited_img, 'Edited Image')  
        
    # 💾 DOWNLOAD BUTTON
    # ==========================
    export_img = Image.fromarray(edited_img.astype(np.uint8))
    buf = BytesIO()
    export_img.save(buf, format="PNG")
    byte_im = buf.getvalue()

    st.download_button(
        label="💾 EXPORT",
        data=byte_im,
        file_name="EXPORT.png",
        mime="image/png",
        use_container_width=True
    )