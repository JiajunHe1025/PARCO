import matplotlib.pyplot as plt
import numpy as np

# 设置字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'

# Data from the table
methods = ["Anti-context", "Original", "+ 1000", "+ 2000", "+ 3000", "+ 4000", "+ 5000"]
copyne_cer = [11.59, 8.41, 9.21, 9.16, 9.86, 9.32, 10.60]
copyne_necer = [31.39, 10.84, 12.48, 14.16, 14.26, 15.09, 16.00]
parco_cer = [11.25, 7.37, 7.58, 8.22, 8.28, 8.40, 8.65]
parco_necer = [30.25, 8.40, 9.07, 9.81, 10.94, 11.14, 12.65]

# Baseline values
baseline_cer = 11.57
baseline_necer = 31.12

parco_cer = [4.86, 4.10, 4.22, 4.28, 4.34, 4.41, 4.45]
parco_necer = [9.47, 2.74, 2.92, 3.11, 3.26, 3.41, 3.52]
baseline_cer = 4.94
baseline_necer = 9.60

# Create the plot
# fig, ax = plt.subplots(figsize=(10, 6))
fig, ax = plt.subplots(figsize=(10, 4))


# Plotting the data with thicker lines and different markers
# ax.plot(methods, copyne_cer, label='CopyNE CER', marker='s', linestyle='-', color='blue', linewidth=2)
# ax.plot(methods, copyne_necer, label='CopyNE NE-CER', marker='o', linestyle='--', color='blue', linewidth=2)
# ax.plot(methods, parco_cer, label='PARCO CER', marker='D', linestyle='-', color='green', linewidth=2)
# ax.plot(methods, parco_necer, label='PARCO NE-CER', marker='v', linestyle='--', color='green', linewidth=2)
# ax.plot(methods, copyne_cer, label='CopyNE CER', marker='s', linestyle='-', color='#87CEEB', linewidth=2)
# ax.plot(methods, copyne_necer, label='CopyNE NE-CER', marker='o', linestyle='--', color='#87CEEB', linewidth=2)
ax.plot(methods, parco_cer, label='PARCO CER', marker='D', linestyle='-', color='#90EE90', linewidth=2)
ax.plot(methods, parco_necer, label='PARCO NE-CER', marker='v', linestyle='--', color='#90EE98', linewidth=2)

# Adding baseline lines with thicker lines
# ax.axhline(y=baseline_cer, color='red', linestyle=':', label='CTC-Transformer CER', linewidth=5)
# ax.axhline(y=baseline_necer, color='orange', linestyle=':', label='CTC-Transformer NE-CER', linewidth=5)
ax.axhline(y=baseline_cer, color='#FFC0CB', linestyle='-', label='Conformer CER', linewidth=5)
ax.axhline(y=baseline_necer, color='#F08080', linestyle=':', label='Conformer NE-CER', linewidth=5)

# Customize the plot
# ax.set_title('Comparison of CopyNE and PARCO Methods', fontsize=16)
ax.set_xlabel('The size of the biasing list', fontsize=20, fontweight='bold', fontname='Times New Roman')
ax.set_ylabel('CER / NE-CER (%)', fontsize=20, fontweight='bold', fontname='Times New Roman')
ax.legend()
ax.grid(True)

# Alternatively, set weight explicitly on axis labels
ax.xaxis.label.set_fontsize(20)
ax.xaxis.label.set_weight('bold')
ax.yaxis.label.set_fontsize(20)
ax.yaxis.label.set_weight('bold')

# Increase the font size of the ticks on both axes
ax.tick_params(axis='both', labelsize=16)

# Adjust the legend with a custom font size
ax.legend(fontsize=16, loc='upper right')  # 设置图例字体大小
ax.grid(True)

# Save the plot with high resolution
plt.tight_layout()
plt.savefig('/data/PARCO_CN/scripts/fig_hjj/biasing_size_anal/CopyNE_vs_PARCO_comparison.png', dpi=300)
plt.savefig('/data/PARCO_CN/scripts/fig_hjj/biasing_size_anal/CopyNE_vs_PARCO_comparison.pdf', dpi=300, format='pdf', bbox_inches='tight')


# Show the plot
plt.show()


# import matplotlib.pyplot as plt
# import numpy as np

# # 设置字体为 Times New Roman
# plt.rcParams['font.family'] = 'Times New Roman'

# # Data from the table
# methods = ["Anti-context", "Original", "+ 1000", "+ 2000", "+ 3000", "+ 4000", "+ 5000"]
# copyne_cer = [11.59, 8.41, 9.21, 9.16, 9.86, 9.32, 10.60]
# copyne_necer = [31.39, 10.84, 12.48, 14.16, 14.26, 15.09, 16.00]
# parco_cer = [11.25, 7.37, 7.58, 8.22, 8.28, 8.40, 8.65]
# parco_necer = [30.25, 8.40, 9.07, 9.81, 10.94, 11.14, 12.65]
# # Baseline values
# baseline_cer = 11.57
# baseline_necer = 31.12

# parco_cer = [4.86, 4.10, 4.22, 4.28, 4.34, 4.41, 4.45]
# parco_necer = [9.47, 2.74, 2.92, 3.11, 3.26, 3.41, 3.52]
# baseline_cer = 4.94
# baseline_necer = 9.60

# # Create the subplots (2 plots side by side)
# fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))  # 1 row, 2 columns

# # Plotting CER in the first subplot
# ax1.plot(methods, parco_cer, label='PARCO', marker='D', linestyle='-', color='#90EE90', linewidth=2)
# ax1.axhline(y=baseline_cer, color='#FFC0CB', linestyle='-', label='Conformer', linewidth=5)
# ax1.set_xlabel('The size of the biasing list', fontsize=20, fontweight='bold', fontname='Times New Roman')
# ax1.set_ylabel('CER (%)', fontsize=20, fontweight='bold', fontname='Times New Roman')
# ax1.tick_params(axis='both', labelsize=16)
# ax1.legend(fontsize=16, loc='upper right')
# ax1.grid(True)

# # Plotting NE-CER in the second subplot
# ax2.plot(methods, parco_necer, label='PARCO', marker='v', linestyle='--', color='#90EE98', linewidth=2)
# ax2.axhline(y=baseline_necer, color='#F08080', linestyle=':', label='Conformer', linewidth=5)
# ax2.set_xlabel('The size of the biasing list', fontsize=20, fontweight='bold', fontname='Times New Roman')
# ax2.set_ylabel('NE-CER (%)', fontsize=20, fontweight='bold', fontname='Times New Roman')
# ax2.tick_params(axis='both', labelsize=16)
# ax2.legend(fontsize=16, loc='upper right')
# ax2.grid(True)

# # Adjust layout to ensure labels are not cut off
# plt.tight_layout()

# # Save the plot with high resolution
# plt.savefig('/data/PARCO_CN/scripts/fig_hjj/biasing_size_anal/CopyNE_vs_PARCO_comparison_side_by_side.png', dpi=300)
# plt.savefig('/data/PARCO_CN/scripts/fig_hjj/biasing_size_anal/CopyNE_vs_PARCO_comparison_side_by_side.pdf', dpi=300, format='pdf', bbox_inches='tight')

# # Show the plot
# plt.show()