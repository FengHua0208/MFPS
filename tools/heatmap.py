# import cv2
# import matplotlib.pyplot as plt
# import numpy as np

# # Load the image
# image_path = 'images/7113.jpg'
# image = cv2.imread(image_path)
# image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# # Example attention weights (normalized)
# attention_weights = np.random.rand(image.shape[0] // 4, image.shape[1] // 4)
# attention_weights = cv2.resize(attention_weights, (image.shape[1], image.shape[0]))

# # Normalize the attention weights
# attention_weights = (attention_weights - attention_weights.min()) / (attention_weights.max() - attention_weights.min())

# # Create a heatmap
# heatmap = cv2.applyColorMap((attention_weights * 255).astype(np.uint8), cv2.COLORMAP_JET)

# # Overlay the heatmap on the image
# overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)

# # Plot the image
# plt.figure(figsize=(8, 6))
# plt.imshow(overlay)

# # Define bounding boxes and labels
# boxes = [
#     (50, 50, 200, 150),  # Example box coordinates (x, y, width, height)
# ]
# labels = ['shirt']

# # Add bounding boxes and labels
# for (x, y, w, h), label in zip(boxes, labels):
#     plt.gca().add_patch(plt.Rectangle((x, y), w, h, linewidth=2, edgecolor='yellow', facecolor='none'))
#     plt.text(x, y - 10, label, color='blue', fontsize=12, weight='bold', backgroundcolor='white')

# plt.axis('off')
# plt.show()
import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load and convert image to RGB format
image_path = './image.jpg'
image = cv2.imread(image_path)

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Get the dimensions of the image
height, width, _ = image.shape

# Initialize a heatmap filled with the minimum (coldest) value
heatmap = np.ones((height, width), dtype=np.float32)

# Define custom rectangles and their intensity levels (0.0 to 1.0)
# Each tuple represents (x, y, width, height, start_intensity, end_intensity)
rectangles = [
    (282, 185, 260, 340, 0, 0.6),  # Example: Rectangle with a gradient from 0.2 to 0.8
    (315, 336, 360, 500, 0.2, 0.6),
    (643, 413, 250, 233, 0.1, 0.6),
    (610, 550, 260, 234, 0, 1),
    (445, 911, 260, 234, 0.5, 0.9),  # Another rectangle with a gradient from 0.5 to 1.0
]


# Function to apply a gradient within a rectangle
def apply_radial_gradient_with_large_cold_area(heatmap, x, y, w, h, center_intensity, edge_intensity):
    # 确保矩形范围不超出 heatmap 的大小
    x_end = min(x + w, heatmap.shape[1])
    y_end = min(y + h, heatmap.shape[0])
    x = max(x, 0)
    y = max(y, 0)

    # 修正宽度和高度
    w = x_end - x
    h = y_end - y

    # 创建中心点和网格
    center_x, center_y = w // 2, h // 2
    yy, xx = np.ogrid[:h, :w]
    yy = yy - center_y
    xx = xx - center_x

    # 计算到中心点的距离
    distance = np.sqrt(xx ** 2 + yy ** 2)
    max_distance = np.sqrt(center_x ** 2 + center_y ** 2)

    # 归一化距离并应用平方权重
    distance_normalized = (distance / max_distance) ** 2

    # 创建梯度
    gradient = center_intensity + (edge_intensity - center_intensity) * distance_normalized

    # 应用梯度到热力图
    heatmap[y:y + h, x:x + w] = gradient



# Apply each rectangle with its corresponding radial gradient to the heatmap
for x, y, w, h, center_intensity, edge_intensity in rectangles:
    apply_radial_gradient_with_large_cold_area(heatmap, x, y, w, h, center_intensity, edge_intensity)

# Normalize heatmap to the range [0, 1]
heatmap = np.clip(heatmap, 0, 1)

# Convert heatmap to color map
heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)

# Overlay the heatmap on the original image
overlay = cv2.addWeighted(image, 0.5, heatmap_color, 0.5, 1)

# Display the result
plt.figure(figsize=(8, 6))
plt.imshow(overlay)
plt.axis('off')
plt.show()
