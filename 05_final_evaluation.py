
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import json
import os
from monai.metrics import DiceMetric, ConfusionMatrixMetric, compute_hausdorff_distance
from monai.data import DataLoader, Dataset
from tqdm import tqdm
from scipy.stats import friedmanchisquare, wilcoxon

OUTPUT_DIR = "project_outputs"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_FOLDS = 5

with open(os.path.join(OUTPUT_DIR, 'test_files.json'), 'r') as f:
    test_files = json.load(f)
with open(os.path.join(OUTPUT_DIR, 'train_val_files.json'), 'r') as f:
    all_train_val_files = json.load(f)

class TestSliceDataset(Dataset):
    def __init__(self, data_list_3d, transform_3d):
        self.all_slices = []
        
        for data_3d in tqdm(data_list_3d, desc="Slicing Test Patients"):
            transformed_data = preprocessing_transforms_3d(data_3d)
            
            ct_img = transformed_data['image_ct']
            suv_img = transformed_data['image_suv']
            labels = transformed_data['label']
            
            D = ct_img.shape[1] 
            
            for z in range(D):
                label_slice = labels[0, z, :, :]
                
                image_slice = torch.cat([ct_img[0, z, :, :].unsqueeze(0), 
                                         suv_img[0, z, :, :].unsqueeze(0), 
                                         torch.zeros_like(ct_img[0, z, :, :]).unsqueeze(0)], dim=0) 
                
                self.all_slices.append({
                    "image": image_slice.float(),
                    "label": label_slice.unsqueeze(0).float(),
                    "patient_id": data_3d['patient_id'],
                    "slice_idx": z
                })
        
    def __len__(self):
        return len(self.all_slices)
    
    def __getitem__(self, idx):
        return self.all_slices[idx]

test_ds = TestSliceDataset(test_files, preprocessing_transforms_3d) 
test_loader = DataLoader(test_ds, batch_size=4, shuffle=False, num_workers=4)

print(f"Total Test Slices: {len(test_ds)}")

dice_metric = DiceMetric(include_background=False, reduction="none")
cm_metric = ConfusionMatrixMetric(include_background=False, metric_name=["sensitivity", "specificity"])

def compute_hd95(y_pred, y_true):
    """محاسبه 95th Percentile Hausdorff Distance"""
    hd_list = []
    
    for i in range(y_pred.shape[0]):
        if torch.any(y_true[i] > 0):
            hd = compute_hausdorff_distance(y_pred[i].unsqueeze(0), y_true[i].unsqueeze(0), percentile=95.0)
            hd_list.append(hd.item())
    
    return hd_list

def evaluate_test_set(model, data_loader, device):
    model.eval()
    all_metrics = []
    
    dice_metric.reset()
    cm_metric.reset()
    
    with torch.no_grad():
        for batch_data in tqdm(data_loader, desc="Testing"):
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)
            
            if isinstance(model, FoundationModelWrapper):
                outputs_logits = model(inputs, labels) 
            else:
                outputs_logits = model(inputs) 
                
            outputs_binary = (torch.sigmoid(outputs_logits) > 0.5).float()
            
            dice_metric(y_pred=outputs_binary, y=labels)
            cm_metric(y_pred=outputs_binary, y=labels)
            
            hd95_batch = compute_hd95(outputs_binary, labels)
            
            for i in range(outputs_binary.shape[0]):
                all_metrics.append({
                    "patient_id": batch_data["patient_id"][i],
                    "slice_idx": batch_data["slice_idx"][i].item(),
                    "Dice": dice_metric.get_buffer()[0][i].item(), #
                    "HD95": hd95_batch[i] if i < len(hd95_batch) else np.nan,
                })
                
    cm_results = cm_metric.aggregate()
    mean_sens = cm_results[0].item()
    mean_spec = cm_results[1].item()
    
    df_metrics = pd.DataFrame(all_metrics)
    
    return df_metrics, mean_sens, mean_spec

MODEL_SPECS = [
    # 3. U-Net
    {"name": "U-Net", "loader": get_model_unet, "checkpoint_prefix": "U-Net"},
    # 4. Swin-UNETR
    {"name": "Swin-UNETR", "loader": lambda: get_model_swin_unetr(img_size=(256, 256)), "checkpoint_prefix": "Swin-UNETR"},
    # 1. MedSAM FT
    {"name": "MedSAM (FT)", "loader": lambda: FoundationModelWrapper(MEDSAM_CHECKPOINT, zero_shot=False), "checkpoint_prefix": "MedSAM_FT"},
    # 2. SAM FT
    {"name": "SAM (FT)", "loader": lambda: FoundationModelWrapper(SAM_CHECKPOINT, zero_shot=False), "checkpoint_prefix": "SAM_FT"},
    {"name": "MedSAM (ZS)", "loader": lambda: FoundationModelWrapper(MEDSAM_CHECKPOINT, zero_shot=True), "checkpoint_prefix": "MedSAM_FT"}, # از همان چک‌پوینت استفاده می‌کنیم
    {"name": "SAM (ZS)", "loader": lambda: FoundationModelWrapper(SAM_CHECKPOINT, zero_shot=True), "checkpoint_prefix": "SAM_FT"},
    {"name": "nnU-Net", "loader": get_model_unet, "checkpoint_prefix": "nnU-Net_dummy"}, 
]

all_patient_results = []
summary_results = []

for spec in MODEL_SPECS:
    model_results = []
    
    
    if not "ZS" in spec["name"]:
        model = spec["loader"]()
        try:
            checkpoint = torch.load(os.path.join(OUTPUT_DIR, f"{spec['checkpoint_prefix']}_fold_0.pth"))
            model.load_state_dict(checkpoint)
        except FileNotFoundError:
            print(f"Warning: Checkpoint not found for {spec['name']}. Skipping.")
            continue
    else:
        model = spec['loader']()
        
    # 2. 
    df_metrics, sens, spec = evaluate_test_set(model, test_loader, DEVICE)
    
    patient_agg = df_metrics.groupby('patient_id').agg(
        Dice=('Dice', 'mean'), 
        HD95=('HD95', lambda x: np.nanmean(x) if x.count() > 0 else np.nan) # میانگین HD95
    ).reset_index()
    
    patient_agg['Model'] = spec['name']
    all_patient_results.append(patient_agg)
    
    summary_results.append({
        "Model": spec['name'],
        "Dice_Mean": patient_agg['Dice'].mean(),
        "Dice_SD": patient_agg['Dice'].std(),
        "IoU_Mean": patient_agg['Dice'].apply(lambda d: d / (2 - d)).mean(), # تبدیل Dice به Jaccard
        "HD95_Mean": patient_agg['HD95'].mean(),
        "Sensitivity": sens,
        "Specificity": spec,
    })

df_final_summary = pd.DataFrame(summary_results)
df_final_patient_level = pd.concat(all_patient_results)

df_final_summary.to_csv(os.path.join(OUTPUT_DIR, "final_summary_results.csv"), index=False)
df_final_patient_level.to_csv(os.path.join(OUTPUT_DIR, "final_patient_level_results.csv"), index=False)

print("\n--- Final Summary Results ---")
print(df_final_summary.sort_values(by='Dice_Mean', ascending=False))


pivot_results = df_final_patient_level.pivot(index='patient_id', columns='Model', values='Dice')
pivot_results = pivot_results.dropna() #


stat, p_friedman = friedmanchisquare(*[pivot_results[col].values for col in pivot_results.columns])

print("\n--- Statistical Analysis ---")
print(f"Friedman Test Statistic: {stat:.2f}, p-value: {p_friedman:.4f}")

if p_friedman < 0.05:
    print("-> Significant difference found among models (p < 0.05). Proceeding with post-hoc test.")
    

    baseline_model = 'U-Net'
    if baseline_model in pivot_results.columns:
        print(f"\nWilcoxon Signed-Rank Test vs. {baseline_model}:")
        for model in pivot_results.columns:
            if model != baseline_model:
                data_base = pivot_results[baseline_model].values
                data_model = pivot_results[model].values
                
                # Wilcoxon (two-sided)
                stat_w, p_wilcoxon = wilcoxon(data_base, data_model) 
                
                mean_diff = np.mean(data_model - data_base)
                
                print(f"  {model.ljust(15)} vs. {baseline_model}: p={p_wilcoxon:.4f} (Mean Diff: {mean_diff:.3f})")

else:
    print("-> No significant difference found among models (p >= 0.05).")