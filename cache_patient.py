
import os
import sys
import json
import copy
import torch
import gc
import numpy as np
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, 
    ScaleIntensityRanged, NormalizeIntensityd, ToTensord,
    Resized 
)

TARGET_SIZE_2D = (128, 128) 
CT_WINDOW_MIN = -150.0
CT_WINDOW_MAX = 250.0

def get_ct_transforms():
    return Compose([
        LoadImaged(keys=["image"]), 
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RPS"),
        # 🛑 Resized MONAI
        Resized(keys=["image"], spatial_size=(-1, TARGET_SIZE_2D[0], TARGET_SIZE_2D[1]), mode="bilinear"),
        ScaleIntensityRanged(keys="image", a_min=CT_WINDOW_MIN, a_max=CT_WINDOW_MAX, b_min=0.0, b_max=1.0, clip=True),
        ToTensord(keys=["image"])
    ])

def get_suv_transforms():
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RPS"),
        # 🛑 Resized MONAI
        Resized(keys=["image"], spatial_size=(-1, TARGET_SIZE_2D[0], TARGET_SIZE_2D[1]), mode="bilinear"),
        NormalizeIntensityd(keys="image", nonzero=True, channel_wise=True), 
        ToTensord(keys=["image"])
    ])

def get_label_transforms():
    return Compose([
        LoadImaged(keys=["image"]),
        EnsureChannelFirstd(keys=["image"]),
        Orientationd(keys=["image"], axcodes="RPS"),
        Resized(keys=["image"], spatial_size=(-1, TARGET_SIZE_2D[0], TARGET_SIZE_2D[1]), mode="nearest"),
        ToTensord(keys=["image"])
    ])

def process_single_patient(patient_data_str, cache_dir):
    data = None
    patient_id = 'Unknown'
    
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    try:
        data = json.loads(patient_data_str)
        patient_id = data['patient_id']
        patient_cache_dir = os.path.join(cache_dir, patient_id)
        
        if os.path.exists(os.path.join(patient_cache_dir, 'label_000.npy')):
            return 0
            
        os.makedirs(patient_cache_dir, exist_ok=True)
        
        ct_tensor = get_ct_transforms()({"image": data['image_ctres']})['image'] 
        suv_tensor = get_suv_transforms()({"image": data['image_suv']})['image']
        label_tensor = get_label_transforms()({"image": data['label']})['image']
        

        combined_image = torch.cat([ct_tensor, suv_tensor], dim=0) # Shape: (2, D, 128, 128)
        
        D = combined_image.shape[1] 
        
        if combined_image.shape[2] != TARGET_SIZE_2D[0]:
             print(f"DEBUG_FAIL: Final shape H is {combined_image.shape[2]} not {TARGET_SIZE_2D[0]}", file=sys.stderr)
             raise RuntimeError("MONAI Resized failed to set the correct size before concatenation.")
        
        print(f"Patient {patient_id} processed. Slices to save: {D}. Resized 3D Shape: {combined_image.shape}")
        
        for z in range(D):
            image_slice = combined_image[:, z, :, :].cpu().numpy() 
            label_slice = label_tensor[0, z, :, :].cpu().numpy() 
            
            np.save(os.path.join(patient_cache_dir, f'image_{z:03d}.npy'), image_slice)
            np.save(os.path.join(patient_cache_dir, f'label_{z:03d}.npy'), label_slice)
            
        print(f"Patient {patient_id} saved {D} slices successfully.")

        del ct_tensor, suv_tensor, label_tensor, combined_image
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        
        return 0

    except Exception as e:
        error_msg = f"Error processing patient {patient_id}: {type(e).__name__}: {e}"
        print(error_msg, file=sys.stderr) 
        return 1
    finally:
        del data
        gc.collect()

if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit(1)
        
    patient_data_json = sys.argv[1]
    cache_dir = sys.argv[2]
    
    sys.exit(process_single_patient(patient_data_json, cache_dir))