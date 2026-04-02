import numpy as np

# 加载 .npz 文件
labels_data = np.load('/home/cylunbu/occ/gts/scene-0001/1e19d0a5189b46f4b62aa47508f2983e/labels.npz')

# 打印文件的所有键
#print(labels_data.files)

# 通过键访问单独的数组（例如 'mask_camera'）
mask_camera = labels_data['mask_camera']

# 打印 'mask_camera' 的形状和部分内容
print(f"mask_camera shape: {mask_camera.shape}")
print("mask_camera values:")
print(mask_camera)

# 检查是否只有 0 或 1 的值
unique_values = np.unique(mask_camera)
print(f"Unique values in mask_camera: {unique_values}")
#n0 = (mask_camera == 0).sum()
#n1 = (mask_camera == 1).sum()
#print(f"number of 0: {n0}")
#print(f"number of 1: {n1}")

bev_visible = mask_camera.any(axis=-1)
n0 = (bev_visible == 0).sum()
n1 = (bev_visible == 1).sum()
print(f"number of 0: {n0}")
print(f"number of 1: {n1}")