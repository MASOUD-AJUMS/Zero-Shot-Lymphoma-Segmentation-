
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.losses import DiceLoss
from monai.metrics import DiceMetric
from torch.optim import Adam
from tqdm import tqdm
import numpy as np
import random
import os
import json
import pandas as pd


SAM_CHECKPOINT = "path/to/sam_vit_b_01ec64.pth"
MEDSAM_CHECKPOINT = "path/to/medsam_vit_b.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

try:
    from segment_anything import sam_model_registry
except ImportError:
    print("Error: The 'segment-anything' library is not installed.")
    exit()

def preprocess_for_sam(image_tensor, target_size=1024):
    
    resized_image = F.interpolate(
        image_tensor, 
        size=(target_size, target_size), 
        mode='bilinear', 
        align_corners=False
    )
    
    return resized_image

class FoundationModelWrapper(nn.Module):
    def __init__(self, checkpoint_path, model_type="vit_b", zero_shot=False):
        super().__init__()
        
        self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
        self.zero_shot = zero_shot
        
        if not zero_shot:
            for param in self.sam.image_encoder.parameters():
                param.requires_grad = False
            
            for param in self.sam.mask_decoder.parameters():
                param.requires_grad = True
            for param in self.sam.prompt_encoder.parameters():
                 param.requires_grad = True

    def forward(self, inputs, labels=None):
        B, C, H, W = inputs.shape
        
        resized_inputs = preprocess_for_sam(inputs)
        
        # 2. Embeddings
        input_images = self.sam.preprocess(resized_inputs)
        image_embeddings = self.sam.image_encoder(input_images)
        
        boxes_list = []
        if self.training and not self.zero_shot and labels is not None:
            for i in range(B):
                boxes_list.append(self._get_random_bbox(labels[i].unsqueeze(0))) 
            boxes = torch.cat(boxes_list, dim=0) # [B, 4]
            
        elif self.zero_shot:
            boxes = torch.tensor([[0, 0, 1024, 1024]], dtype=torch.float32).repeat(B, 1).to(DEVICE)

        else: # 
             
            boxes = torch.tensor([[0, 0, 1024, 1024]], dtype=torch.float32).repeat(B, 1).to(DEVICE)
            
        # 4. Prompt Encoding
        sparse_embeddings, dense_embeddings = self.sam.prompt_encoder(
            points=None,
            boxes=boxes,
            masks=None,
        )
        
        # 5. Mask Decoding
        low_res_masks, iou_predictions = self.sam.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        
        original_size_masks = self.sam.postprocess_masks(
            low_res_masks, 
            input_size=resized_inputs.shape[-2:], 
            original_size=(H, W)
        )
        
        return original_size_masks # L

    def _get_random_bbox(self, mask):
        mask = mask.squeeze() # [H, W]
        if not torch.any(mask > 0):
            return torch.tensor([[0, 0, 0, 0]], dtype=torch.float32).to(DEVICE)

        coords = torch.where(mask > 0)
        y_min, y_max = coords[0].min().item(), coords[0].max().item()
        x_min, x_max = coords[1].min().item(), coords[1].max().item()
        
        y_min = max(0, y_min - random.randint(0, 5))
        y_max = min(mask.shape[0], y_max + random.randint(0, 5))
        x_min = max(0, x_min - random.randint(0, 5))
        x_max = min(mask.shape[1], x_max + random.randint(0, 5))

        return torch.tensor([[x_min, y_min, x_max, y_max]], dtype=torch.float32).to(DEVICE)
def run_foundation_model_ft(model_name, checkpoint_path, all_train_val_files, epochs=50):
    
    
    final_results = []
    
    for fold_idx in range(N_FOLDS):
        
        train_loader, val_loader = get_train_val_loaders(fold_idx, batch_size=4) 
        
        model_instance = FoundationModelWrapper(
            checkpoint_path=checkpoint_path, 
            zero_shot=False #
        ).to(DEVICE)
        
        # 3. 
        history, best_dice = train_model(
            model=model_instance, 
            train_loader=train_loader, 
            val_loader=val_loader, 
            fold_num=fold_idx, 
            epochs=epochs,
            model_name=model_name,
            device=DEVICE
        )
        
        final_results.append({
            'Model': model_name,
            'Fold': fold_idx,
            'Best_Val_Dice': best_dice,
            'History': history
        })
        
    return pd.DataFrame(final_results)


if __name__ == '__main__':
    print("\n\n--- Starting Training: MedSAM Fine-Tuning (Model 1 - FT) ---")
    medsam_ft_results = run_foundation_model_ft(
        model_name="MedSAM_FT",
        checkpoint_path=MEDSAM_CHECKPOINT,
        all_train_val_files=all_train_val_files,
        epochs=50 # E
    )
    medsam_ft_results.to_csv(os.path.join(OUTPUT_DIR, "medsam_ft_5fold_results.csv"), index=False)
    print("\nMedSAM FT 5-Fold Results:")
    print(medsam_ft_results[['Model', 'Fold', 'Best_Val_Dice']].groupby('Model').agg(['mean', 'std']))
    
    print("\n\n--- Starting Training: SAM Fine-Tuning (Model 2 - FT) ---")
    sam_ft_results = run_foundation_model_ft(
        model_name="SAM_FT",
        checkpoint_path=SAM_CHECKPOINT,
        all_train_val_files=all_train_val_files,
        epochs=50
    )
    sam_ft_results.to_csv(os.path.join(OUTPUT_DIR, "sam_ft_5fold_results.csv"), index=False)
    print("\nSAM FT 5-Fold Results:")
    print(sam_ft_results[['Model', 'Fold', 'Best_Val_Dice']].groupby('Model').agg(['mean', 'std']))
    
        