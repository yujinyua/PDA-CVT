import pathlib
import math
import torch
import torchvision
import numpy as np
import cv2
from PIL import Image
from .common import encode, decode
from .augmentations import StrongAug, GeometricAug
import torchvision.transforms.functional as TF
# 导入 Path 类（用于路径拼接）
from pathlib import Path


class Sample(dict):
    def __init__(
        self,
        token,
        scene,
        intrinsics,
        extrinsics,
        images,
        view,
        bev,
        **kwargs
    ):
        super().__init__(**kwargs)

        # Used to create path in save/load
        self.token = token
        self.scene = scene

        self.view = view
        self.bev = bev

        self.images = images
        self.intrinsics = intrinsics
        self.extrinsics = extrinsics

    def __getattr__(self, key):
        return super().__getitem__(key)

    def __setattr__(self, key, val):
        self[key] = val

        return super().__setattr__(key, val)


class SaveDataTransform:
    """
    All data to be saved to .json must be passed in as native Python lists
    """

    def __init__(self, labels_dir, occ_dir = '/home/cylunbu/occ'):
        self.labels_dir = pathlib.Path(labels_dir)
        self.occ_dir = occ_dir
    def get_cameras(self, batch: Sample):
        return {
            'images': batch.images,
            'intrinsics': batch.intrinsics,
            'extrinsics': batch.extrinsics
        }

    def get_bev(self, batch: Sample):
        result = {
            'view': batch.view,
        }

        scene_dir = self.labels_dir / batch.scene

        bev_path = f'bev_{batch.token}.png'
        Image.fromarray(encode(batch.bev)).save(scene_dir / bev_path)

        result['bev'] = bev_path
        #occ_file = self.occ_dir / batch.scene / f'{batch.token}' / 'labels.npz' / 'mask_camera.npy'
        occ_path = f'occ_{batch.token}.npy'
        #result['occ'] = occ_path
        npz_file = Path(self.occ_dir) / batch.scene / f'{batch.token}' / 'labels.npz'
        with np.load(npz_file) as data:
            mask_camera = data['mask_camera']  # (H,W) 或 (H,W,C)

        if mask_camera.ndim == 16:
            mask = (mask_camera > 0).any(axis=-1).astype(np.uint8)  # (H,W)
        else:
            mask = (mask_camera > 0).astype(np.uint8)

        occ_path = f'occ_{batch.token}.npy'
        np.save(scene_dir / occ_path, mask)
        result['occ'] = occ_path  # ← 确保写入

        bev = batch.bev  # batch.bev 是一个 NumPy 数组
        # print(bev.shape)
        channels_slice = slice(4, 12)
        selected_channels = bev[:, :, channels_slice]
        road_channels = bev[:, :, [0, 1]]
        lane_diver = bev[:, :, [2, 3]]
        lane_diver = lane_diver.mean(axis=-1)
        road_channels = road_channels.mean(axis=-1)
        land_diver = (lane_diver > 0.001).astype(np.uint8)  # jianjia
        land_diver = land_diver * 255  # tianjia
        road_binary = (road_channels > 0.01).astype(np.uint8)
        kernel = np.ones((12, 12), np.uint8)  # 根据空洞的大小调整卷积核的大小
        road_binary = cv2.morphologyEx(road_binary, cv2.MORPH_CLOSE, kernel)
        # height, width = road_binary.shape
        # extra_row = np.ones((1, width), dtype=np.uint8) * 255  # 添加白色（255）的像素行
        # road_binary = np.vstack([road_binary, extra_row])
        contours, _ = cv2.findContours(road_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # 创建一个与 road_binary 同样大小的空白蒙版
        mask = np.zeros_like(road_binary)

        # 填充所有轮廓，将它们变为白色
        cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)

        # 将蒙版应用到原始图像上，将黑色区域填充为白色
        road_binary = cv2.bitwise_or(road_binary, mask)
        # road_binary = road_binary[:-1, :]

        road_binary = (road_binary > 0).astype(np.uint8)
        roader = road_binary * 255
        # road_binary[road_edges_mask == 1] = road[road_edges_mask == 1]
        road_mask = (road_binary == 1)
        # white_pix_mask = (land_diver == 255)
        # road_binary[white_pix_mask] = 1
        road_binary = self.apply_occlusion_mask_from_binary(road_binary)
        road = road_binary * 255
        # road_binary[road_binary == 0] =

        # print(road_binary)

        average_channels = selected_channels.mean(axis=-1)

        # 将平均值扩展到0-255的范围（如果平均值已经在0-1之间则不需要乘以255）
        average_channels = (average_channels * 255).astype(np.uint8)
        average_channels[average_channels >= 100] = 255
        average_channels[average_channels < 100] = 0
        # 保#存单通道数据为 PNG 图片
        bev_binary = self.apply_occlusion_mask(average_channels)
        road_binary_bool = road == 255
        bev_binary_bool = bev_binary == 255

        # 逻辑 "与" 运算：只有两个都是 True (255) 时结果才为 True (255)，其他情况为 False (0)
        combined_binary_bool = road_binary_bool & bev_binary_bool

        # 将布尔矩阵转换回二值图像，True -> 255, False -> 0
        bev_binary = np.where(combined_binary_bool, 255, 0).astype(np.uint8)

        # bev_binary = (bev_binary / 255).astype(np.uint8)
        bev_binary[~road_mask] = 128
        unob = np.full((bev_binary.shape[0], bev_binary.shape[1], 3), 5, dtype=np.uint8)
        unob[:, :, 0] = (bev_binary == 255).astype(np.uint8) * 255  # 可观测区域
        unob[:, :, 1] = (bev_binary == 0).astype(np.uint8) * 0  # 不可观测区域
        unob[:, :, 2] = (bev_binary == 128).astype(np.uint8) * 128  # 无效区域

        # print(f"unobdexingzhuang:{unob.shape}")
        b_path = f'unob_{batch.token}.png'
        Image.fromarray(unob).save(scene_dir / b_path)
        result['unob'] = b_path
        path = f'road_{batch.token}.png'
        Image.fromarray(road).save(scene_dir / path)
        result['road'] = path
        l_path = f'lane_{batch.token}.png'
        Image.fromarray(land_diver).save(scene_dir / l_path)
        result['lane'] = l_path

        # Auxilliary labels
        if batch.get('aux') is not None:
            aux_path = f'aux_{batch.token}.npz'
            np.savez_compressed(scene_dir / aux_path, aux=batch.aux)

            result['aux'] = aux_path

        # Visibility mask
        if batch.get('visibility') is not None:
            visibility_path = f'visibility_{batch.token}.png'
            Image.fromarray(batch.visibility).save(scene_dir / visibility_path)

            result['visibility'] = visibility_path
        if batch.get('unobserved') is not None:
            unobserved_path = f'unobserved_{batch.token}.png'
            data = batch['unobserved']

            # 处理 NaN 和无穷大值
            data = np.nan_to_num(data, nan=0.0, posinf=255.0, neginf=0.0)

            # 归一化数据到 0-255 之间，并转换为 uint8 类型
            data_normalized = ((data - data.min()) / (data.max() - data.min()) * 255).astype(np.uint8)

            # 保存为 PNG 图片
            Image.fromarray(data_normalized).save(scene_dir / unobserved_path)
            result['unobserved'] = unobserved_path
        #print(result)
        return result


    def apply_road_mask(self, unobserved, road):
        """
        Applies a road mask to the unobserved area image.

        Args:
            unobserved (numpy.ndarray): The unobserved area image, shape (H, W).
            road (numpy.ndarray): The road area image, shape (H, W).

        Returns:
            numpy.ndarray: The masked unobserved area image, shape (H, W).
        """
        return unobserved & road

    def apply_occlusion_mask(self, bev_height, threshold=192):
        h, w = bev_height.shape
        center = (h // 2, w // 2)
        bev_binary = np.zeros((h, w), dtype=np.float32)  # Initialize as not visible (black)

        angles = np.linspace(0, 2 * np.pi, 3600, endpoint=False)  # Increase angle steps

        for angle in angles:
            x, y = center
            has_white_pixel = False
            last_x, last_y = -1, -1

            while 0 <= int(x) < h and 0 <= int(y) < w:
                if bev_height[int(x), int(y)] == 255:  # Detect white pixel
                    has_white_pixel = True
                    last_x, last_y = int(x), int(y)
                x += np.cos(angle)
                y += np.sin(angle)

            if has_white_pixel:
                # 将最后一个有白色像素的点之前的区域设为可见（白色）
                x, y = center
                while (int(x), int(y)) != (last_x, last_y):
                    bev_binary[int(x), int(y)] = 1  # White
                    x += np.cos(angle)
                    y += np.sin(angle)
                # 包括最后一个白色像素点
                bev_binary[last_x, last_y] = 1
            else:
                # 如果这条线上没有白色像素，则将整条线设为可见区域（白色）
                x, y = center
                while 0 <= int(x) < h and 0 <= int(y) < w:
                    bev_binary[int(x), int(y)] = 1  # White
                    x += np.cos(angle)
                    y += np.sin(angle)

        return (bev_binary * 255).astype(np.uint8)

    import numpy as np

    def apply_occlusion_mask_from_binary(self, road_binary):
        """
        对 road_binary 进行遮挡掩膜应用。
        从图像中心向360度方向发射射线。
        在每条射线上，遇到最后一个1像素后，将该像素之后的所有像素设置为0，之前的设为1。

        Args:
            road_binary (np.ndarray): 2D 二值图，值为0（非道路）和1（道路）。

        Returns:
            np.ndarray: 处理后的二值图，应用遮挡掩膜。
        """
        h, w = road_binary.shape
        center_y, center_x = h // 2, w // 2
        bev_result = road_binary.copy()

        # 定义射线的角度步长，这里使用1000步，相当于每0.0314度一个步长
        angles = np.linspace(0, 2 * np.pi, 3600, endpoint=False)

        for angle in angles:
            x, y = center_x, center_y
            last_road_pixel = None

            while True:
                ix, iy = int(x), int(y)

                # 检查是否超出图像边界
                if ix < 0 or ix >= h or iy < 0 or iy >= w:
                    break

                if road_binary[ix, iy] == 1:
                    last_road_pixel = (ix, iy)
                    x += np.cos(angle)
                    y += np.sin(angle)
                else:
                    if last_road_pixel is not None:
                        # 从最后一个道路像素到图像边界，将像素值设置为0
                        while 0 <= int(x) < h and 0 <= int(y) < w:
                            bev_result[int(x), int(y)] = 0
                            x += np.cos(angle)
                            y += np.sin(angle)
                    break

        return bev_result

    def __call__(self, batch):
        """
        Save sensor/label data and return any additional info to be saved to json
        """
        result = {}
        result.update(self.get_cameras(batch))
        result.update(self.get_bev(batch))
        result.update({k: v for k, v in batch.items() if k not in result})

        return result


class LoadDataTransform(torchvision.transforms.ToTensor):
    def __init__(self, dataset_dir, labels_dir, image_config, num_classes, split, augment='none'):
        super().__init__()

        self.dataset_dir = pathlib.Path(dataset_dir)
        self.labels_dir = pathlib.Path(labels_dir)
        self.image_config = image_config
        self.num_classes = num_classes
        self.split = split
        xform = {
                    'none': [],
                    'strong': [StrongAug()],
                    'geometric': [StrongAug(), GeometricAug()],
                    'only_geometric': [GeometricAug()],
                }[augment] + [torchvision.transforms.ToTensor()]

        self.img_transform = torchvision.transforms.Compose(xform)
        self.to_tensor = super().__call__

    def get_cameras(self, sample: Sample, h, w, top_crop):
        """
        Note: we invert I and E here for convenience.
        """
        images = list()
        intrinsics = list()
        extrinsics = list()
        pitch_ego_real = 0
        roll_ego_real = 0
        roll_in_val = 0
        pitch_in_val = 0
        edit_in_train = False
        # added to edit images assuming the ego-vehicle pose changed
        if self.split == 'train':
            if edit_in_train:
                roll_perturbation = 0
                pitch_perturbation = 0
            else:
                roll_perturbation = 0.
                pitch_perturbation = 0.
        else:
            roll_perturbation = roll_in_val
            pitch_perturbation = pitch_in_val

        roll = roll_ego_real + roll_perturbation
        pitch = pitch_ego_real + pitch_perturbation

        for image_path, I_original, E_original in zip(sample.images, sample.intrinsics, sample.extrinsics):
            h_resize = h + top_crop
            w_resize = w

            image = Image.open(self.dataset_dir / image_path)
            #print(f"Full path: {self.dataset_dir / image_path}")
            image_new = image.resize((w_resize, h_resize), resample=Image.BILINEAR)
            image_new = image_new.crop((0, top_crop, image_new.width, image_new.height))

            I = np.float32(I_original)
            I[0, 0] *= w_resize / image.width
            I[0, 2] *= w_resize / image.width
            I[1, 1] *= h_resize / image.height
            I[1, 2] *= h_resize / image.height
            I[1, 2] -= top_crop

            images.append(self.img_transform(image_new))
            intrinsics.append(torch.tensor(I))
            extrinsics.append(torch.tensor(E_original))  # this should be original E, since later we recompute on nets

        return {
            'cam_idx': torch.LongTensor(sample.cam_ids),
            'image': torch.stack(images, 0),
            'intrinsics': torch.stack(intrinsics, 0),
            'extrinsics': torch.stack(extrinsics, 0),
            'roll': torch.tensor(roll).to(torch.float32),
            'pitch': torch.tensor(pitch).to(torch.float32),
        }

    def get_bev(self, sample: Sample):
        scene_dir = self.labels_dir / sample.scene
        bev = None
        #print(sample)
        if sample.bev is not None:
            bev = Image.open(scene_dir / sample.bev)
            bev = decode(bev, self.num_classes)
            bev = (255 * bev).astype(np.uint8)
            bev = self.to_tensor(bev)

        result = {
            'bev': bev,
            'view': torch.tensor(sample.view),
        }
        # print(f"bev shape:{bev.shape}")
        if 'visibility' in sample:
            visibility = Image.open(scene_dir / sample.visibility)
            result['visibility'] = np.array(visibility, dtype=np.uint8)

        if 'aux' in sample:
            aux = np.load(scene_dir / sample.aux)['aux']
            result['center'] = self.to_tensor(aux[..., 1])

        if 'pose' in sample:
            result['pose'] = np.float32(sample['pose'])

        if 'unobserved' in sample:
            bev_unobserved = Image.open(scene_dir / sample.unobserved)
            unobserved = np.array(bev_unobserved, dtype=np.uint8)
            result['unobserved'] = np.array(unobserved, dtype=np.uint8)
            # 合并 visibility 和 unobserved 信息
        if 'unob' in sample:
            bev_unob = Image.open(scene_dir / sample.unob)
            unob = np.array(bev_unob, dtype=np.uint8)
            result['unob'] = unob

        if 'occ' in sample:
            occ = np.load(scene_dir / sample.occ)  # 直接加载数组
            result['occ'] = occ.astype(np.uint8)


        return result

    def ego_pose_changer(self, image, E, I, roll, pitch):
        # X axis rotation roll (roll) if is +, then vehicle is rolling to the right, front image should rolling to the left
        # Y axis rotation pitch (pitch) if is +, then vehicle is braking, front image should shift up
        # Z axis rotation None
        roll = np.pi/180*roll
        pitch = np.pi/180*pitch
        T_W_to_V = np.array([[np.cos(pitch), np.sin(pitch)*np.sin(roll), np.sin(pitch)*np.cos(roll), 0],
                            [0, np.cos(roll), -np.sin(roll), 0],
                            [-np.sin(pitch), np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll), 0],
                            [0, 0, 0, 1]])
        T_V_to_W = np.linalg.inv(T_W_to_V)
        E_new = E @ T_V_to_W

        P_in_W = np.linalg.inv(E) @ np.array([[0, 0, 10000, 1],
                                            [10000, 0, 10000, 1],
                                            [-10000, 0, 10000, 1]]).T
        P_in_C_new = E @ T_V_to_W @ P_in_W
        P_new_in_Img = I @ P_in_C_new[:-1, :1]
        P_new_in_Img = P_new_in_Img / P_new_in_Img[2, 0]
        P_old_in_Img = I @ np.array([[0, 0, 10000, 1]]).T[:-1, :1]
        P_old_in_Img = P_old_in_Img / P_old_in_Img[2, 0]
        # print(P_old_in_Img, P_new_in_Img)

        pix_trans = P_new_in_Img - P_old_in_Img
        # print('pix_trans', pix_trans)

        rot_deg = math.degrees(math.atan((P_in_C_new[1, 2] - P_in_C_new[1, 1]) / (P_in_C_new[0, 2] - P_in_C_new[0, 1])))
        # print('rotation', rot_deg)

        # image_npy = np.array(image)
        # image_npy = rotate(image_npy, -rot_deg, mode='symmetric', preserve_range=True)# must add '-'
        # transform = EuclideanTransform(translation=(-int(pix_trans[0]), -int(pix_trans[1])))
        # transformed = warp(image_npy, transform, mode='symmetric', preserve_range=True)
        # # print(transformed.shape)
        # image_new = Image.fromarray(transformed.astype(np.uint8))
        #
        image_new = TF.affine(image, angle=rot_deg, translate=[int(pix_trans[0]), int(pix_trans[1])], scale=1.0, shear=0.)

        return image_new, E_new.astype(np.float32)


    def __call__(self, batch):
        if not isinstance(batch, Sample):
            batch = Sample(**batch)

        result = dict()
        result.update(self.get_cameras(batch, **self.image_config))
        result.update(self.get_bev(batch))
        result.update({'token': batch['token']})

        return result
