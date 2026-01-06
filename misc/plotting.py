import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("/home/nick/Documents/Beyond-DinoV2/Imagenet1K.csv")
df_filtered = df.dropna(subset=['F1Micro', 'F1Macro']).copy()
df_filtered['Size'] = pd.to_numeric(df_filtered['Size'], errors='coerce').fillna(10)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

size_scale = 3
scatter_sizes = np.sqrt(df_filtered['Size']*10)

ax1.scatter(df_filtered['Label'], df_filtered['Y'], s=scatter_sizes, alpha=0.7, c='skyblue', edgecolors='b')
ax1.set_title('ImageNet1K Accuracy (Size = Param Size)')
ax1.set_xlabel('Architecture')
ax1.set_ylabel('Accuracy (%)')
ax1.tick_params(axis='x', rotation=45)
ax1.grid(True, linestyle='--', alpha=0.5)

ax2.scatter(df_filtered['Label'], df_filtered['F1Micro'], s=scatter_sizes, label='F1 Micro', alpha=0.7, c='lightgreen', edgecolors='g')
ax2.scatter(df_filtered['Label'], df_filtered['F1Macro'], s=scatter_sizes, label='F1 Macro', alpha=0.7, c='salmon', edgecolors='r')

ax2.set_title('Plankton F1 Micro and Macro Scores (Size = Param Size)')
ax2.set_xlabel('Architecture')
ax2.set_ylabel('Score')
ax2.tick_params(axis='x', rotation=45)
#ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('architecture_scatter_comparison.png')
plt.show()