import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

train_path = './dataset/train'
test_path = './dataset/test'

def count_images(folder_path):
    cows = len([f for f in os.listdir(f"{folder_path}/cows") if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    horses = len([f for f in os.listdir(f"{folder_path}/horses") if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    return cows, horses

train_cows, train_horses = count_images(train_path)
test_cows, test_horses = count_images(test_path)

# Create the data for plotting
data = {
    'Dataset': ['TRAIN', 'TRAIN', 'TEST', 'TEST'],
    'Class': ['Cows', 'Horses', 'Cows', 'Horses'],
    'Count': [train_cows, train_horses, test_cows, test_horses]
}

df = pd.DataFrame(data)

# Plot
plt.figure(figsize=(10, 6))
colors = {'Cows': '#8B6F47', 'Horses': '#D4A574'}
ax = sns.barplot(data=df, x='Dataset', y='Count', hue='Class', palette=colors)

# Add counts on top of bars
for p in ax.patches:
    height = p.get_height()
    ax.text(p.get_x() + p.get_width()/2., height,
            f'{int(height)}',
            ha="center", va="bottom", fontsize=11, fontweight='bold')

plt.title('Distribution of Images Between Train and Test Sets', fontsize=14, fontweight='bold')
plt.ylabel('Number of Images', fontsize=12)
plt.xlabel('Dataset', fontsize=12)
plt.legend(title='Class', fontsize=11)
plt.tight_layout()
plt.show()
