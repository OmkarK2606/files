# Cell 1: Setup and Imports
import sys
sys.path.append('..')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from pathlib import Path

from src.utils.helpers import load_config

# Load config
config = load_config('../config.yaml')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11

print("="*60)
print("FAKE NEWS DETECTION - MODEL COMPARISON & SELECTION")
print("="*60)

# Cell 2: Load Results from Previous Experiments

# You'll need to manually input your actual results here
# Or load from saved JSON files if you saved them during training

# Example structure - REPLACE WITH YOUR ACTUAL RESULTS
baseline_results = {
    'logistic_regression': {
        'accuracy': 0.6234,
        'precision': 0.6189,
        'recall': 0.6234,
        'f1_score': 0.6198,
        'training_time_minutes': 2.3,
        'inference_time_seconds': 0.15
    },
    'svm': {
        'accuracy': 0.6145,
        'precision': 0.6098,
        'recall': 0.6145,
        'f1_score': 0.6109,
        'training_time_minutes': 15.7,
        'inference_time_seconds': 2.34
    },
    'random_forest': {
        'accuracy': 0.6523,
        'precision': 0.6478,
        'recall': 0.6523,
        'f1_score': 0.6489,
        'training_time_minutes': 8.4,
        'inference_time_seconds': 0.89
    },
    'naive_bayes': {
        'accuracy': 0.5834,
        'precision': 0.5789,
        'recall': 0.5834,
        'f1_score': 0.5798,
        'training_time_minutes': 0.8,
        'inference_time_seconds': 0.12
    }
}

bert_results = {
    'accuracy': 0.7245,
    'precision': 0.7198,
    'recall': 0.7245,
    'f1_score': 0.7212,
    'training_time_minutes': 45.6,
    'inference_time_seconds': 8.23
}

print("✓ Results loaded successfully")
print(f"Baseline models: {len(baseline_results)}")
print(f"Deep learning models: 1 (BERT)")

# Cell 3: Create Comprehensive Comparison DataFrame

# Combine all results
all_models = []

# Add baseline models
for model_name, metrics in baseline_results.items():
    all_models.append({
        'Model': model_name.replace('_', ' ').title(),
        'Type': 'Traditional ML',
        'Accuracy': metrics['accuracy'],
        'Precision': metrics['precision'],
        'Recall': metrics['recall'],
        'F1-Score': metrics['f1_score'],
        'Training Time (min)': metrics['training_time_minutes'],
        'Inference Time (sec)': metrics['inference_time_seconds'],
        'Model Size': 'Small (<10MB)',
        'Complexity': 'Low'
    })

# Add BERT
all_models.append({
    'Model': 'BERT',
    'Type': 'Deep Learning',
    'Accuracy': bert_results['accuracy'],
    'Precision': bert_results['precision'],
    'Recall': bert_results['recall'],
    'F1-Score': bert_results['f1_score'],
    'Training Time (min)': bert_results['training_time_minutes'],
    'Inference Time (sec)': bert_results['inference_time_seconds'],
    'Model Size': 'Large (~400MB)',
    'Complexity': 'High'
})

# Create DataFrame
comparison_df = pd.DataFrame(all_models)

# Sort by F1-Score
comparison_df = comparison_df.sort_values('F1-Score', ascending=False).reset_index(drop=True)

print("\n" + "="*100)
print("COMPREHENSIVE MODEL COMPARISON")
print("="*100)
print(comparison_df.to_string(index=False))
print("="*100)

# Cell 4: Performance Metrics Visualization

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

for idx, metric in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    
    # Create bar plot
    bars = ax.barh(comparison_df['Model'], comparison_df[metric], color=colors)
    
    # Customize
    ax.set_xlabel(metric, fontsize=12, fontweight='bold')
    ax.set_ylabel('Model', fontsize=12, fontweight='bold')
    ax.set_title(f'{metric} Comparison Across Models', fontsize=14, fontweight='bold')
    ax.set_xlim([0, 1])
    
    # Add reference line at 0.7
    ax.axvline(x=0.7, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Target: 0.70')
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width + 0.01, bar.get_y() + bar.get_height()/2,
                f'{width:.3f}', ha='left', va='center', fontsize=10, fontweight='bold')
    
    # Highlight best model
    best_idx = comparison_df[metric].idxmax()
    bars[best_idx].set_color('#27ae60')
    bars[best_idx].set_edgecolor('black')
    bars[best_idx].set_linewidth(2)
    
    ax.legend(loc='lower right')
    ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(f"{config['paths']['results']}/performance_metrics_comparison.png", 
            dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Performance metrics visualization saved")

# Cell 5: Efficiency Analysis (Training Time vs Performance)

fig, ax = plt.subplots(figsize=(12, 8))

# Scatter plot: Training time vs F1-Score
scatter = ax.scatter(
    comparison_df['Training Time (min)'],
    comparison_df['F1-Score'],
    s=300,
    c=range(len(comparison_df)),
    cmap='viridis',
    alpha=0.6,
    edgecolors='black',
    linewidth=2
)

# Add model labels
for idx, row in comparison_df.iterrows():
    ax.annotate(
        row['Model'],
        (row['Training Time (min)'], row['F1-Score']),
        xytext=(10, 10),
        textcoords='offset points',
        fontsize=11,
        fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.5),
        arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0', color='black')
    )

# Customize
ax.set_xlabel('Training Time (minutes)', fontsize=13, fontweight='bold')
ax.set_ylabel('F1-Score', fontsize=13, fontweight='bold')
ax.set_title('Model Efficiency: Training Time vs Performance', fontsize=15, fontweight='bold')
ax.grid(True, alpha=0.3)
ax.set_ylim([0.55, 0.75])

# Add quadrants
median_time = comparison_df['Training Time (min)'].median()
median_f1 = comparison_df['F1-Score'].median()

ax.axvline(x=median_time, color='red', linestyle='--', alpha=0.5)
ax.axhline(y=median_f1, color='red', linestyle='--', alpha=0.5)

# Add quadrant labels
ax.text(0.02, 0.98, 'Fast & Accurate\n(Best)', transform=ax.transAxes,
        fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
ax.text(0.98, 0.98, 'Slow & Accurate', transform=ax.transAxes,
        fontsize=10, verticalalignment='top', horizontalalignment='right',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.5))
ax.text(0.02, 0.02, 'Fast & Inaccurate', transform=ax.transAxes,
        fontsize=10, verticalalignment='bottom', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

plt.tight_layout()
plt.savefig(f"{config['paths']['results']}/efficiency_analysis.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Efficiency analysis visualization saved")

# Cell 6: Inference Time Comparison

fig, ax = plt.subplots(figsize=(12, 7))

# Create bar plot
bars = ax.bar(comparison_df['Model'], comparison_df['Inference Time (sec)'], 
              color=colors, edgecolor='black', linewidth=1.5)

# Customize
ax.set_ylabel('Inference Time (seconds)', fontsize=12, fontweight='bold')
ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_title('Model Inference Time Comparison\n(Lower is Better)', fontsize=14, fontweight='bold')
ax.tick_params(axis='x', rotation=45)
ax.grid(axis='y', alpha=0.3)

# Add value labels
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')

# Highlight fastest model
fastest_idx = comparison_df['Inference Time (sec)'].idxmin()
bars[fastest_idx].set_color('#27ae60')
bars[fastest_idx].set_edgecolor('black')
bars[fastest_idx].set_linewidth(3)

plt.tight_layout()
plt.savefig(f"{config['paths']['results']}/inference_time_comparison.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Inference time comparison saved")

# Cell 7: Radar Chart for Multi-Dimensional Comparison

from math import pi

# Normalize metrics to 0-1 scale for radar chart
def normalize_metric(values):
    min_val = min(values)
    max_val = max(values)
    if max_val == min_val:
        return [0.5] * len(values)
    return [(v - min_val) / (max_val - min_val) for v in values]

# Prepare data (invert time metrics since lower is better)
radar_metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Speed']

fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))

# Angles for each metric
angles = [n / float(len(radar_metrics)) * 2 * pi for n in range(len(radar_metrics))]
angles += angles[:1]

# Plot each model
for idx, row in comparison_df.iterrows():
    values = [
        row['Accuracy'],
        row['Precision'],
        row['Recall'],
        row['F1-Score'],
        1 - (row['Inference Time (sec)'] / comparison_df['Inference Time (sec)'].max())  # Invert for speed
    ]
    values += values[:1]
    
    ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'], color=colors[idx])
    ax.fill(angles, values, alpha=0.15, color=colors[idx])

# Customize
ax.set_xticks(angles[:-1])
ax.set_xticklabels(radar_metrics, fontsize=11, fontweight='bold')
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=9)
ax.set_title('Multi-Dimensional Model Comparison\n(Radar Chart)', 
             fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
ax.grid(True)

plt.tight_layout()
plt.savefig(f"{config['paths']['results']}/radar_comparison.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Radar chart saved")

# Cell 8: Model Selection Decision Matrix

# Create decision matrix based on multiple criteria
decision_matrix = comparison_df.copy()

# Score each criterion (0-10 scale)
decision_matrix['Performance Score'] = (decision_matrix['F1-Score'] * 10).round(2)
decision_matrix['Speed Score'] = ((1 - decision_matrix['Inference Time (sec)'] / 
                                    decision_matrix['Inference Time (sec)'].max()) * 10).round(2)
decision_matrix['Training Efficiency'] = ((1 - decision_matrix['Training Time (min)'] / 
                                           decision_matrix['Training Time (min)'].max()) * 10).round(2)
decision_matrix['Resource Efficiency'] = decision_matrix.apply(
    lambda x: 8 if x['Model Size'] == 'Small (<10MB)' else 3, axis=1
)

# Weighted overall score
weights = {
    'Performance Score': 0.40,      # 40% weight on performance
    'Speed Score': 0.25,            # 25% weight on inference speed
    'Training Efficiency': 0.15,    # 15% weight on training efficiency
    'Resource Efficiency': 0.20     # 20% weight on resource efficiency
}

decision_matrix['Overall Score'] = (
    decision_matrix['Performance Score'] * weights['Performance Score'] +
    decision_matrix['Speed Score'] * weights['Speed Score'] +
    decision_matrix['Training Efficiency'] * weights['Training Efficiency'] +
    decision_matrix['Resource Efficiency'] * weights['Resource Efficiency']
).round(2)

# Sort by overall score
decision_matrix = decision_matrix.sort_values('Overall Score', ascending=False)

# Display decision matrix
print("\n" + "="*120)
print("MODEL SELECTION DECISION MATRIX")
print("="*120)
print(decision_matrix[['Model', 'Performance Score', 'Speed Score', 
                       'Training Efficiency', 'Resource Efficiency', 'Overall Score']].to_string(index=False))
print("="*120)

# Visualize decision matrix
fig, ax = plt.subplots(figsize=(14, 8))

score_columns = ['Performance Score', 'Speed Score', 'Training Efficiency', 'Resource Efficiency']
x = np.arange(len(decision_matrix))
width = 0.2

for i, col in enumerate(score_columns):
    offset = width * (i - 1.5)
    bars = ax.bar(x + offset, decision_matrix[col], width, label=col, alpha=0.8)

# Add overall score as a line
ax2 = ax.twinx()
ax2.plot(x, decision_matrix['Overall Score'], color='red', marker='o', 
         linewidth=3, markersize=10, label='Overall Score')

# Customize
ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_ylabel('Individual Scores', fontsize=12, fontweight='bold')
ax2.set_ylabel('Overall Score', fontsize=12, fontweight='bold', color='red')
ax.set_title('Model Selection Decision Matrix', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(decision_matrix['Model'], rotation=45, ha='right')
ax.legend(loc='upper left')
ax2.legend(loc='upper right')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(f"{config['paths']['results']}/decision_matrix.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Decision matrix visualization saved")

# Cell 9: Final Model Selection & Recommendations

best_overall = decision_matrix.iloc[0]
best_performance = comparison_df.loc[comparison_df['F1-Score'].idxmax()]
best_speed = comparison_df.loc[comparison_df['Inference Time (sec)'].idxmin()]
best_efficiency = comparison_df.loc[comparison_df['Training Time (min)'].idxmin()]

print("\n" + "="*80)
print("FINAL MODEL SELECTION & RECOMMENDATIONS")
print("="*80)

print(f"\n🏆 BEST OVERALL MODEL: {best_overall['Model']}")
print(f"   Overall Score: {best_overall['Overall Score']:.2f}/10")
print(f"   F1-Score: {best_overall['F1-Score']:.4f}")
print(f"   Inference Time: {best_overall['Inference Time (sec)']:.2f}s")

print(f"\n📊 BEST PERFORMANCE: {best_performance['Model']}")
print(f"   F1-Score: {best_performance['F1-Score']:.4f}")

print(f"\n⚡ FASTEST INFERENCE: {best_speed['Model']}")
print(f"   Inference Time: {best_speed['Inference Time (sec)']:.2f}s")

print(f"\n🚀 FASTEST TRAINING: {best_efficiency['Model']}")
print(f"   Training Time: {best_efficiency['Training Time (min)']:.2f} min")

print("\n" + "="*80)
print("RECOMMENDATIONS BY USE CASE")
print("="*80)

print("\n1. PRODUCTION DEPLOYMENT (Real-time API):")
print(f"   → Use: {best_speed['Model']}")
print(f"   Reason: Fastest inference ({best_speed['Inference Time (sec)']:.2f}s)")
print(f"   Trade-off: Slightly lower accuracy ({best_speed['F1-Score']:.4f})")

print("\n2. RESEARCH & MAXIMUM ACCURACY:")
print(f"   → Use: {best_performance['Model']}")
print(f"   Reason: Highest F1-Score ({best_performance['F1-Score']:.4f})")
print(f"   Trade-off: Longer inference time ({best_performance['Inference Time (sec)']:.2f}s)")

print("\n3. RESOURCE-CONSTRAINED ENVIRONMENTS:")
print(f"   → Use: {best_efficiency['Model']}")
print(f"   Reason: Quick training ({best_efficiency['Training Time (min)']:.2f} min), small size")

print("\n4. BALANCED APPROACH (RECOMMENDED FOR THIS PROJECT):")
print(f"   → Use: {best_overall['Model']}")
print(f"   Reason: Best trade-off between performance, speed, and resources")

print("\n" + "="*80)

# Cell 10: Save Final Selection Report

# Create comprehensive report
report = {
    'comparison_summary': comparison_df.to_dict('records'),
    'decision_matrix': decision_matrix.to_dict('records'),
    'best_models': {
        'overall': best_overall['Model'],
        'performance': best_performance['Model'],
        'speed': best_speed['Model'],
        'efficiency': best_efficiency['Model']
    },
    'selected_model': best_overall['Model'],
    'selection_justification': f"{best_overall['Model']} selected based on overall score of {best_overall['Overall Score']:.2f}/10, balancing performance (F1: {best_overall['F1-Score']:.4f}), speed, and resource efficiency.",
    'weights_used': weights
}

# Save report as JSON
report_path = f"{config['paths']['results']}/model_selection_report.json"
with open(report_path, 'w') as f:
    json.dump(report, f, indent=4)

print(f"✓ Model selection report saved to: {report_path}")

# Also save as readable text
text_report_path = f"{config['paths']['results']}/model_selection_report.txt"
with open(text_report_path, 'w') as f:
    f.write("="*80 + "\n")
    f.write("FAKE NEWS DETECTION - MODEL SELECTION REPORT\n")
    f.write("="*80 + "\n\n")
    
    f.write("SELECTED MODEL: " + best_overall['Model'] + "\n")
    f.write(f"Overall Score: {best_overall['Overall Score']:.2f}/10\n")
    f.write(f"F1-Score: {best_overall['F1-Score']:.4f}\n")
    f.write(f"Accuracy: {best_overall['Accuracy']:.4f}\n")
    f.write(f"Inference Time: {best_overall['Inference Time (sec)']:.2f}s\n\n")
    
    f.write("COMPARISON TABLE:\n")
    f.write(comparison_df.to_string(index=False))
    f.write("\n\n")
    
    f.write("DECISION MATRIX:\n")
    f.write(decision_matrix[['Model', 'Performance Score', 'Speed Score', 
                             'Training Efficiency', 'Resource Efficiency', 
                             'Overall Score']].to_string(index=False))

print(f"✓ Text report saved to: {text_report_path}")

print("\n" + "="*80)
print("✅ MODEL COMPARISON & SELECTION COMPLETE!")
print("="*80)
print(f"\nAll visualizations saved to: {config['paths']['results']}/")
print("Files generated:")
print("  - performance_metrics_comparison.png")
print("  - efficiency_analysis.png")
print("  - inference_time_comparison.png")
print("  - radar_comparison.png")
print("  - decision_matrix.png")
print("  - model_selection_report.json")
print("  - model_selection_report.txt")
