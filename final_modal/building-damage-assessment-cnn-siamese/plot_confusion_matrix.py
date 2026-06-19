import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

EVALS_DIR = r"E:\Data Science Project\final_modal\building-damage-assessment-cnn-siamese\my_outputs\infer\evals"
VIZ_DIR   = r"E:\Data Science Project\final_modal\my_visualizations"
os.makedirs(VIZ_DIR, exist_ok=True)

def build_confusion_matrix(csv_path, class_names, out_path, title):
    df = pd.read_csv(csv_path, header=None, low_memory=False)
    df.columns = ['img_idx', 'class', 'true_pos', 'true_neg', 'false_pos', 'false_neg', 'total']

    # Drop header row if it got read as data
    df = df[df['class'] != 'class'].copy()
    df['class']     = pd.to_numeric(df['class'],     errors='coerce')
    df['true_pos']  = pd.to_numeric(df['true_pos'],  errors='coerce')
    df['true_neg']  = pd.to_numeric(df['true_neg'],  errors='coerce')
    df['false_pos'] = pd.to_numeric(df['false_pos'], errors='coerce')
    df['false_neg'] = pd.to_numeric(df['false_neg'], errors='coerce')
    df = df.dropna()

    classes = sorted(df['class'].unique())
    print(f"\n{title}")
    print(f"  Classes found: {classes}")

    # Build 2x2 per-class confusion matrix aggregated
    n = len(class_names)
    matrix = np.zeros((n, n), dtype=float)

    for i, cls in enumerate(classes):
        subset = df[df['class'] == cls]
        tp = subset['true_pos'].sum()
        tn = subset['true_neg'].sum()
        fp = subset['false_pos'].sum()
        fn = subset['false_neg'].sum()

        # For multi-class: diagonal = TP, off-diagonal = FP+FN split
        if n == 2:  # Binary (building detection)
            matrix[0][0] = tn
            matrix[0][1] = fp
            matrix[1][0] = fn
            matrix[1][1] = tp
        else:  # Multi-class damage
            matrix[i][i] = tp
            # Distribute FP/FN evenly across other classes (approximate)
            for j in range(n):
                if j != i:
                    matrix[i][j] += fn / (n - 1)
                    matrix[j][i] += fp / (n - 1)

        print(f"  Class {cls}: TP={tp:.0f}, TN={tn:.0f}, FP={fp:.0f}, FN={fn:.0f}")

    # Normalize
    row_sums   = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, where=row_sums != 0)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    sns.heatmap(matrix, annot=True, fmt='.0f', cmap='YlOrRd',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], linewidths=0.5)
    axes[0].set_title('Raw Counts', fontweight='bold')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    sns.heatmap(normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], linewidths=0.5, vmin=0, vmax=1)
    axes[1].set_title('Normalized (Recall per Class)', fontweight='bold')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


# --- Per-class bar chart (more accurate for this data format) ---
def plot_per_class_metrics(csv_path, class_names, out_path, title):
    df = pd.read_csv(csv_path, header=None, low_memory=False)
    df.columns = ['img_idx', 'class', 'true_pos', 'true_neg', 'false_pos', 'false_neg', 'total']
    df = df[df['class'] != 'class'].copy()
    for col in ['class','true_pos','true_neg','false_pos','false_neg']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna()

    classes    = sorted(df['class'].unique())
    precisions, recalls, f1s = [], [], []

    for cls in classes:
        s  = df[df['class'] == cls]
        tp = s['true_pos'].sum()
        fp = s['false_pos'].sum()
        fn = s['false_neg'].sum()
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0
        r  = tp / (tp + fn) if (tp + fn) > 0 else 0
        f  = 2*p*r / (p+r)  if (p + r)  > 0 else 0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    x   = np.arange(len(class_names))
    w   = 0.25
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - w,   precisions, w, label='Precision', color='steelblue')
    ax.bar(x,       recalls,    w, label='Recall',    color='darkorange')
    ax.bar(x + w,   f1s,        w, label='F1 Score',  color='green')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score')
    ax.set_title(title, fontweight='bold')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    for i, (p, r, f) in enumerate(zip(precisions, recalls, f1s)):
        ax.text(i-w,   p+0.02, f'{p:.2f}', ha='center', fontsize=8)
        ax.text(i,     r+0.02, f'{r:.2f}', ha='center', fontsize=8)
        ax.text(i+w,   f+0.02, f'{f:.2f}', ha='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {out_path}")


# --- Run all ---
build_confusion_matrix(
    os.path.join(EVALS_DIR, 'confusion_mtrx_bld.csv'),
    ['Background', 'Building'],
    os.path.join(VIZ_DIR, 'confusion_matrix_building.png'),
    'Building Detection Confusion Matrix'
)

build_confusion_matrix(
    os.path.join(EVALS_DIR, 'confusion_mtrx_dmg.csv'),
    ['No Damage', 'Minor', 'Major', 'Destroyed'],
    os.path.join(VIZ_DIR, 'confusion_matrix_damage_pixel.png'),
    'Damage Classification - Pixel Level'
)

build_confusion_matrix(
    os.path.join(EVALS_DIR, 'confusion_mtrx_dmg_building_level.csv'),
    ['No Damage', 'Minor', 'Major', 'Destroyed'],
    os.path.join(VIZ_DIR, 'confusion_matrix_damage_building.png'),
    'Damage Classification - Building Level'
)

plot_per_class_metrics(
    os.path.join(EVALS_DIR, 'confusion_mtrx_dmg.csv'),
    ['No Damage', 'Minor', 'Major', 'Destroyed'],
    os.path.join(VIZ_DIR, 'metrics_bar_chart_pixel.png'),
    'Per-Class Metrics - Damage (Pixel Level)'
)

plot_per_class_metrics(
    os.path.join(EVALS_DIR, 'confusion_mtrx_bld.csv'),
    ['Background', 'Building'],
    os.path.join(VIZ_DIR, 'metrics_bar_chart_building.png'),
    'Per-Class Metrics - Building Detection'
)

print("\nAll done! Check:", VIZ_DIR)