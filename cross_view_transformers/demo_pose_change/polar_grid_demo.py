import json
import numpy as np
import matplotlib.pyplot as plt
import torch
from glob import glob
from PIL import Image, ImageChops
from einops import rearrange
from torchvision.ops import roi_align


def bbox_gen(ins, exs, N_polar_grids, feat_w):

    fake_distance = 50

    fake_points_polar = np.arange(0, 360+1, 360/N_polar_grids) - 90
    fake_points_polar = fake_points_polar / 180. * np.pi
    x = fake_distance * np.cos(fake_points_polar)
    y = fake_distance * np.sin(fake_points_polar)
    z = np.zeros_like(x)
    zz = np.ones_like(x)
    # print(x, y, z)
    points = np.vstack((x, y, z, zz)).T

    cams_hit_matrix = []
    p_in_i_norm_matrix = []

    for i in range(6):
        cam_hit_list = []
        p_in_c = np.einsum('ij,kj->ki', exs[i], points)
        p_in_i = np.einsum('ij,kj->ki', ins[i], p_in_c[:, :-1])
        # print('point', points[0])
        # print('point in image', p_in_i[0])
        p_in_i_norm = p_in_i[:, :2] / p_in_c[:, 2:3]
        p_front_flag = p_in_c[:, 2:3] > 0
        # print('point in image normalized', p_in_i_norm)
        p_in_i_norm_matrix.append(p_in_i_norm)

        # for each grid, find valid slices, by thresholding
        for point_idx in range(N_polar_grids+1):
            if 0 < p_in_i_norm[point_idx][0] < 1600 and 0 < p_in_i_norm[point_idx][1] < 900 and p_front_flag[point_idx]:
                cam_hit_list.append(1)
            else:
                cam_hit_list.append(0)
        cams_hit_matrix.append(cam_hit_list)

    cams_hit_matrix = np.array(cams_hit_matrix)
    p_in_i_norm_matrix = np.array(p_in_i_norm_matrix)
    # print(cams_hit_matrix.shape)
    # print(p_in_i_norm_matrix.shape)
    grid_count = np.sum(cams_hit_matrix, axis=0)
    # print(grid_count)

    # generate bboxes for roi pooling, this can be saved as a template in real networks
    # boxes (Tensor[K, 5]), K is the index of batch in (b c h w)
    enlarge_offset = 0.
    boxes = []
    for i in range(N_polar_grids):
        # print('grid no.', i)
        start_line = cams_hit_matrix[:, i]
        end_line = cams_hit_matrix[:, i + 1]
        grid_lr_add = start_line + end_line
        # print(start_line, end_line)
        # print(grid_lr_add)
        for cam_idx in range(len(grid_lr_add)):
            if grid_lr_add[cam_idx] == 2:
                # this camera is valid for this polar grid
                boxes.append([cam_idx,
                              max(p_in_i_norm_matrix[cam_idx, i+1, 0]/feat_w-enlarge_offset, 0), 0,
                              min(p_in_i_norm_matrix[cam_idx, i, 0]/feat_w+enlarge_offset, 1), 1])

    boxes = torch.from_numpy(np.array(boxes)).to(torch.float)

    return boxes, cams_hit_matrix, grid_count


# load images
img_list = [
    'n015-2018-07-18-11-07-57+0800__CAM_FRONT_LEFT__1531883530404844.jpg',
    'n015-2018-07-18-11-07-57+0800__CAM_FRONT__1531883530412470.jpg',
    'n015-2018-07-18-11-07-57+0800__CAM_FRONT_RIGHT__1531883530420339.jpg',
    'n015-2018-07-18-11-07-57+0800__CAM_BACK_LEFT__1531883530447423.jpg',
    'n015-2018-07-18-11-07-57+0800__CAM_BACK__1531883530437525.jpg',
    'n015-2018-07-18-11-07-57+0800__CAM_BACK_RIGHT__1531883530427893.jpg',
]

images = []
for idx in range(len(img_list)):
    image = Image.open(img_list[idx])
    image = torch.from_numpy(np.array(image))
    image = rearrange(image, 'h w c-> c h w')
    images.append(image)
images = torch.stack(images).unsqueeze(0).to(torch.float)
images = rearrange(images, 'b n c h w -> (b n) c h w')
_, feat_dim, feat_h, feat_w = images.shape


# extrinsics and intrinsics
json_list = sorted(glob('json_folder/*.json'))
sample_list = []
for json_file in json_list:
    with open(json_file) as json_data:
        d = json.load(json_data)
        for i in range(len(d)):
            sample_list.append(d[i])
ins_all = []
exs_all = []
for i in range(len(sample_list)):
    ins = np.array(sample_list[i]['intrinsics'])
    exs = np.array(sample_list[i]['extrinsics'])
    ins_all.append(ins)
    exs_all.append(exs)


ins_all = np.stack(ins_all)
exs_all = np.stack(exs_all)
ins_mean = np.mean(ins_all, axis=0)
exs_mean = np.mean(exs_all, axis=0)

N_polar_grids = 72

boxes, cam_hit_matrix, grid_count = bbox_gen(ins_mean, exs_mean, N_polar_grids, feat_w)
boxes = torch.from_numpy(np.array(boxes)).to(torch.float)
torch.save(boxes, 'boxes_from_mean_calib_virtual50m_72grid.pth')
print(boxes)

# load and validate  the saved bboxes.
boxes_loaded = torch.load('boxes_from_mean_calib_virtual50m_72grid.pth')
print(boxes_loaded)
boxes = boxes_loaded

roi_output_width = int(np.average(boxes[:, 3] - boxes[:, 1]) * feat_w)
# rescale box coordinates for roi pooling
boxes[:, 1] = boxes[:, 1] * feat_w
boxes[:, 2] = boxes[:, 2] * feat_h
boxes[:, 3] = boxes[:, 3] * feat_w
boxes[:, 4] = boxes[:, 4] * feat_h

# repeat for multiple scenes in a batch
# the feature size is (b n c h w)
print(images.shape)
images = images.unsqueeze(0).repeat(4, 1, 1, 1, 1)
print(images.shape)
feats_flat = rearrange(images, 'b n c h w -> (b n) c h w')
print(images.shape)

# boxes original size
print(boxes.shape)
boxes_batch = boxes.unsqueeze(0).repeat(4, 1, 1)
print(boxes.shape)
rois = roi_align(images[0], boxes, output_size=(feat_h, roi_output_width))
print(rois.shape)
roi_npy = rearrange(rois[9].numpy(), 'c h w -> h w c').astype(np.uint8)
print(roi_npy.shape)
roi_img = Image.fromarray(roi_npy)
roi_img.show()
# grid_thresh_idx_list = []
# grid_thresh_idx_matrix = []
# grid_thresh_idx_matrix.append(grid_thresh_idx_list)
#
# grid_thresh_idx_matrix = np.array(grid_thresh_idx_matrix)
# print(grid_thresh_idx_matrix.shape)
#




