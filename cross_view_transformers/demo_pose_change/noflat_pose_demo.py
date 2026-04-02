import json
import math
import time
import torch
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
import torch.nn.functional as F
import numpy as np
from skimage.transform import EuclideanTransform, warp, rotate
from PIL import Image, ImageChops
import torchvision
import torchvision.transforms.functional as TF
from scipy.spatial.transform import Rotation as R


with open('no_flat_json_folder/scene-0001.json', 'r') as f:
    data=f.read()
    data = json.loads(data)

data = data[0]
r = R.from_matrix(np.array(data['pose'])[:3, :3])
_, pitch_ego_real, roll_ego_real = r.as_euler('ZYX', degrees=True)
print('pitch_ego_real, roll_ego_real', pitch_ego_real, roll_ego_real)




cam_channels = data['cam_channels']
img_files = data['images']
img_idx = 4
E = np.array(data['extrinsics'][img_idx])
I = np.array(data['intrinsics'][img_idx])


image = Image.open(img_files[img_idx].split('/')[-1])
# image.show('prev')
image_npy = np.array(image)
h, w, c = image_npy.shape

# X axis rotation roll (roll) if is +, then vehicle is rolling to the right, front image should rolling to the left
# Y axis rotation pitch (pitch) if is +, then vehicle is braking, front image should shift up
# Z axis rotation None
roll = np.pi/180*0
pitch = np.pi/180*-1.3

T_W_to_V = np.array([[np.cos(pitch), np.sin(pitch)*np.sin(roll), np.sin(pitch)*np.cos(roll), 0],
                     [0, np.cos(roll), -np.sin(roll), 0],
                     [-np.sin(pitch), np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll), 0],
                     [0, 0, 0, 1]])
T_V_to_W = np.linalg.inv(T_W_to_V)
E_new = E @ T_V_to_W

r = R.from_matrix(T_W_to_V[:3,:3])
yaw_pitch_roll = r.as_euler('ZYX', degrees=True)
print(yaw_pitch_roll)
input()

print('E', E)
print('E_new', E_new)

P_in_W = np.linalg.inv(E) @ np.array([[0, 0, 10000, 1],
                                       [10000, 0, 10000, 1],
                                       [-10000, 0, 10000, 1]]).T
P_in_C_new = E @ T_V_to_W @ P_in_W
P_new_in_Img = I @ P_in_C_new[:-1, :1]
P_new_in_Img = P_new_in_Img / P_new_in_Img[2, 0]
P_old_in_Img = I @ np.array([[0, 0, 10000, 1]]).T[:-1, :1]
P_old_in_Img = P_old_in_Img / P_old_in_Img[2, 0]
print('P_old_in_Img, P_new_in_Img', P_old_in_Img, P_new_in_Img)
input()
pix_trans = P_new_in_Img - P_old_in_Img
print('pix_trans', pix_trans)

rot_deg = math.degrees(math.atan((P_in_C_new[1, 2] - P_in_C_new[1, 1]) / (P_in_C_new[0, 2] - P_in_C_new[0, 1])))
print('rotation', rot_deg)

# rotated = image.rotate(-rot_deg) # must add '-'
# offseted = ImageChops.offset(rotated, int(pix_trans[0]), int(pix_trans[1]))
time_check = time.time()
image_npy = rotate(image_npy, -rot_deg, mode='symmetric', preserve_range=True)
print("--- %s seconds ---" % (time.time() - time_check))
time_check = time.time()
transform = EuclideanTransform(translation=(-int(pix_trans[0]), -int(pix_trans[1])))
print("--- %s seconds ---" % (time.time() - time_check))
time_check = time.time()
# offset = AffineTransform(translation=(int(pix_trans[0]), int(pix_trans[1])))
transformed = warp(image_npy, transform, mode='symmetric', preserve_range=True)
print("--- %s seconds ---" % (time.time() - time_check))
print(transformed.shape)

Image.fromarray(transformed.astype(np.uint8)).show('new')

# use pth as backbone
# image_pth = torch.from_numpy(image_npy)


# time_check = time.time()
# transformed_pth = TF.affine(image, angle=rot_deg, translate=[int(pix_trans[0]), int(pix_trans[1])], scale=1.0, shear=0.)
# print("--- %s seconds ---" % (time.time() - time_check))
# transformed_pth.show('new')
# transformed = transformed_pth.numpy()
# Image.fromarray(transformed.astype(np.uint8)).show('new')


