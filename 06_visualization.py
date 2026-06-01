
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import numpy as np

OUTPUT_DIR = "project_outputs"
sns.set_theme(style="whitegrid")

try:
    df_patient_level = pd.read_csv(os.path.join(OUTPUT_DIR, "final_patient_level_results.csv"))
    df_summary = pd.read_csv(os.path.join(OUTPUT_DIR, "final_summary_results.csv"))
except FileNotFoundError:
    print("Error: Could not find final result files. Please ensure 05_final_evaluation.py ran successfully.")
    exit()




def plot_dice_boxplot(df):
    plt.figure(figsize=(10, 6))
    
    order = df.groupby('Model')['Dice'].mean().sort_values(ascending=False).index
    
    sns.boxplot(x='Model', y='Dice', data=df, order=order, palette="viridis")
    sns.swarmplot(x='Model', y='Dice', data=df, order=order, color='black', size=3, alpha=0.5)
    
    plt.title()
    plt.xlabel()
    plt.ylabel()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '01_Dice_BoxPlot.png'))
    plt.show()

# plot_dice_boxplot(df_patient_level)


def plot_radar_chart(df_summary):
    
    df_radar = df_summary[['Model', 'Dice_Mean', 'IoU_Mean', 'Sensitivity', 'Specificity']].set_index('Model')
    
    df_normalized = (df_radar - df_radar.min()) / (df_radar.max() - df_radar.min())
    
    categories = df_normalized.columns.tolist()
    N = len(categories)
    
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    for model in df_normalized.index:
        values = df_normalized.loc[model].values.flatten().tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=model)
        ax.fill(angles, values, alpha=0.1)
    
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.set_yticklabels([f"{val:.1f}" for val in np.arange(0, 1.1, 0.2)])
    
    ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.savefig(os.path.join(OUTPUT_DIR, '02_RadarChart.png'))
    plt.show()

# plot_radar_chart(df_summary)

def plot_hd95_comparison(df_summary):
    plt.figure(figsize=(10, 6))
    
    df_sorted = df_summary.sort_values(by='HD95_Mean', ascending=True)
    
    sns.barplot(x='Model', y='HD95_Mean', data=df_sorted, palette="Set2")
    
    plt.errorbar(
        x=df_sorted['Model'], 
        y=df_sorted['HD95_Mean'], 
        yerr=df_patient_level.groupby('Model')['HD95'].std().loc[df_sorted['Model']].values, 
        fmt='none', 
        capsize=5, 
        color='black'
    )
    
    plt.xlabel()
    plt.ylabel()
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '03_HD95_Comparison.png'))
    plt.show()

# plot_hd95_comparison(df_summary)


if __name__ == '__main__':
    print("\n--- Generating Final Visualizations ---")
    
    plot_dice_boxplot(df_patient_level)
    
    plot_radar_chart(df_summary)
    
    plot_hd95_comparison(df_summary)
    
    print(f"All final charts saved to {OUTPUT_DIR}.")







