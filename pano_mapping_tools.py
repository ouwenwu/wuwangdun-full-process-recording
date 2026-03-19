import math
import os

import cv2
import numpy as np
import torch
from tqdm import tqdm
import rasterio
import open3d as o3d


def get_image_id_and_rename_image():
    image_dir = 'F:/wuwangdun_lunwen_code/data/image_mapping/0_-90'
    images = os.listdir(image_dir)
    image_id_dict = {}
    for index, image in enumerate(images):
        image_id_dict[index + 1] = image
        new_image_name = str(index + 1) + '.jpg'
        os.rename(os.path.join(image_dir, image), os.path.join(image_dir, new_image_name))
    np.save(f'{image_dir}/image_id_dict.npy', image_id_dict)

# get_image_id_and_rename_image()


def getPerPointFromPanoPoint(size, Pano_Angle_X, Pano_Angle_Y, i, j):
    rows, cols, c = size
    i = i / cols * 2 * math.pi - math.pi
    j = math.pi / 2 - j / rows * math.pi


    f = rows / math.pi
    browsR = math.floor(f * 2)
    browsC = math.floor(f * 2)
    # 这里保证centerR和centerC为.5，那么在后续不会出现tan不存在的时候
    centerR = (browsR - 1) / 2
    centerC = (browsC - 1) / 2
    Pano_Angle_X = math.radians(Pano_Angle_X)
    Pano_Angle_Y = math.radians(Pano_Angle_Y)

    Xpano = f * math.sin(j)
    Ypano = f * math.cos(j) * math.sin(i)
    Zpano = f * math.cos(j) * math.cos(i)

    # scale = f / Zpano
    # Xw = scale * Xpano
    # Yw = scale * Ypano
    # Zw = f

    R1 = np.array([[1, 0, 0], [0, math.cos(Pano_Angle_X), math.sin(Pano_Angle_X)], [0, -math.sin(Pano_Angle_X), math.cos(Pano_Angle_X)]])
    R2 = np.array([[math.cos(Pano_Angle_Y), 0, math.sin(Pano_Angle_Y)], [0, 1, 0], [-math.sin(Pano_Angle_Y), 0, math.cos(Pano_Angle_Y)]])
    R = np.dot(R1, R2)

    x = np.linalg.inv(R).dot(np.array([Xpano, Ypano, Zpano]))
    scale = f / x[2]
    x = scale * x
    
    x = x[:2]
    x[0] = centerR - x[0]
    x[1] = centerC + x[1]
    x[0] = x[0] if x[0] < browsR else x[0] - 1
    x[1] = x[1] if x[1] < browsC else x[1] - 1
    # x = x + np.array([centerC, centerR])
    # print(x)
    return x
    
def getPerPointFromPanoPointNumpy(size, Pano_Angle_X, Pano_Angle_Y):
    rows, cols, c = size
    # i = np.zeros((rows, cols))
    # j = np.zeros((rows, cols))
    # for c in range(cols):
    #     i[:, c] = c / cols * 2 * math.pi - math.pi
    # for r in range(rows):
    #     j[r :] = math.pi / 2 - r / rows * math.pi\
    i = np.linspace(-np.pi, np.pi, cols, endpoint=False)[None, :]  # 生成列向量并广播
    j = (np.pi / 2 - np.linspace(0, np.pi, rows, endpoint=False)[:, None])  # 生成行向量并广播
    f = rows / math.pi
    browsR = math.floor(f * 2)
    browsC = math.floor(f * 2)
    # 这里保证centerR和centerC为.5，那么在后续不会出现tan不存在的时候
    centerR = (browsR - 1) / 2
    centerC = (browsC - 1) / 2
    Pano_Angle_X = math.radians(Pano_Angle_X)
    Pano_Angle_Y = math.radians(Pano_Angle_Y)

    X = np.zeros((rows, cols, 3))
    X[:, :, 0] = f * np.sin(j)
    X[:, :, 1] = f * np.cos(j) * np.sin(i)
    X[:, :, 2] = f * np.cos(j) * np.cos(i)

    R1 = np.array([[1, 0, 0], [0, math.cos(Pano_Angle_X), math.sin(Pano_Angle_X)], [0, -math.sin(Pano_Angle_X), math.cos(Pano_Angle_X)]])
    R2 = np.array([[math.cos(Pano_Angle_Y), 0, math.sin(Pano_Angle_Y)], [0, 1, 0], [-math.sin(Pano_Angle_Y), 0, math.cos(Pano_Angle_Y)]])
    R = np.dot(R1, R2)
    Xw = R[0, 0] * X[:, :, 0] + R[0, 1] * X[:, :, 1] + R[0, 2] * X[:, :, 2]
    Yw = R[1, 0] * X[:, :, 0] + R[1, 1] * X[:, :, 1] + R[1, 2] * X[:, :, 2]
    Zw = R[2, 0] * X[:, :, 0] + R[2, 1] * X[:, :, 1] + R[2, 2] * X[:, :, 2]
    scale = f / Zw
    Xw = scale * Xw
    Yw = scale * Yw
    Xw = centerR - Xw
    Yw = centerC + Yw
    Xw[Zw <= 0] = -1
    Yw[Zw <= 0] = -1
    Xw[(Xw < 0) | (Xw >= browsR)] = -1
    # Xw = np.where(Xw < browsR and Xw > 0, Xw, - 1)
    Yw[(Yw < 0) | (Yw >= browsC)] = -1
    return np.stack([Xw, Yw], axis=-1)

def merge_perspective_2_panoramic():
    pano_image_path = "F:/wuwangdun_lunwen_code/data/image_1/"
    pano_image_name = "8011.jpg"
    pano_image = cv2.imread(f"{pano_image_path}/{pano_image_name}")
    angles = [[0, 90], [0, -90], [0, 0], [90, 0], [180, 0], [270, 0]]
    for angle in angles:
        print(angle)
        per_image_path = f"F:/wuwangdun_lunwen_code/data/image_mapping/{pano_image_name.split('.')[0]}_{angle[0]}_{angle[1]}.jpg"
        per_image = cv2.imread(per_image_path)
        m = getPerPointFromPanoPointNumpy(pano_image.shape, -angle[0], -angle[1])
        for i in tqdm(range(m.shape[0])):
            for j in range(m.shape[1]):
                if m[i, j, 0] != -1 and m[i, j, 1] != -1:
                    pano_image[i, j] = per_image[int(m[i, j, 0]), int(m[i, j, 1])]
    cv2.imwrite(f"F:/wuwangdun_lunwen_code/data/per_image.jpg", pano_image)

def get_panoramic_from_perspective_mask():
    pano_image_path = "F:/wuwangdun_lunwen_code/data/240316/image30/"
    pano_image_names = os.listdir(pano_image_path)
    perspective_mask_dir = "F:/wuwangdun_lunwen_code/data/240316/image_masked"

    pano_mask_dir = "F:/wuwangdun_lunwen_code/data/240316/pano_mask"


    angles = [[0, 90], [0, -90], [0, 0], [90, 0], [180, 0], [270, 0]]
    for pano_image_name in tqdm(pano_image_names):
        pano_image = cv2.imread(f"{pano_image_path}/{pano_image_name}")
        mask = np.ones(pano_image.shape[:2], dtype=np.uint8) * 255
        for angle in angles:
            # print(angle)
            per_image_mask_path = f"{perspective_mask_dir}/{pano_image_name.split('.')[0]}_{angle[0]}_{angle[1]}.jpg"
            per_image_mask = cv2.imread(per_image_mask_path)
            m = getPerPointFromPanoPointNumpy(pano_image.shape, -angle[0], -angle[1])
            indices = np.where((m[:, :, 0] != -1) & (m[:, :, 1] != -1))
            row_idx, col_idx = indices
            valid_mask = per_image_mask[m[row_idx, col_idx, 0].astype(int), m[row_idx, col_idx, 1].astype(int)] != 0
            new_indices = np.where(np.all(valid_mask, axis=1))[0]
            masked_indices = (row_idx[new_indices], col_idx[new_indices])
            pano_image[masked_indices] = 0
            mask[masked_indices] = 0
            # for i in  range(m.shape[0]):
            #     for j in range(m.shape[1]):
            #         temp = per_image_mask[int(m[i, j, 0]), int(m[i, j, 1])]
            #         if not np.all(per_image_mask[int(m[i, j, 0]), int(m[i, j, 1])] == 0):
            #             if m[i, j, 0] != -1 and m[i, j, 1] != -1:
            #                 pano_image[i, j] = 0
                    # pano_image[i, j] = per_image[int(m[i, j, 0]), int(m[i, j, 1])]
        cv2.imwrite(f"{pano_mask_dir}ed/{pano_image_name}", pano_image)
        cv2.imwrite(f"{pano_mask_dir}/{pano_image_name}", mask)

def PanoPro(pano_img, Pano_Angle_X, Pano_Angle_Y):
    pano_img = torch.tensor(pano_img)
    rows, cols, c = pano_img.shape
    f = rows / math.pi
    browsR = math.floor(f * 2)
    browsC = math.floor(f * 2)
    # browsR = math.floor(math.sqrt(3)*f * 2)
    # browsC = math.floor(math.sqrt(3)*f * 2)
    # 这里保证centerR和centerC为.5，那么在后续不会出现tan不存在的时候
    centerR = (browsR - 1) / 2
    centerC = (browsC - 1) / 2
    Pano_Angle_X = math.radians(Pano_Angle_X)
    Pano_Angle_Y = math.radians(Pano_Angle_Y)
    Pano_x_d = torch.zeros([browsR, browsC])
    x = torch.zeros([browsR, browsC])
    y = torch.zeros([browsR, browsC])
    for i in range(browsR):
        x[i, :] = i - centerR
        y[:, i] = i - centerC
    Fenzi_x = x * math.cos(Pano_Angle_X) + y * math.sin(Pano_Angle_X) * math.sin(Pano_Angle_Y) + f * math.sin(
        Pano_Angle_X) * math.cos(Pano_Angle_Y)
    Fenzi_y = y * math.cos(Pano_Angle_Y) - f * math.sin(Pano_Angle_Y)
    Fenmu = torch.sqrt(x * x + (y * math.sin(Pano_Angle_Y) + f * math.cos(Pano_Angle_Y)) * (
            y * math.sin(Pano_Angle_Y) + f * math.cos(Pano_Angle_Y)))
    Delta = y * math.sin(Pano_Angle_Y) * math.cos(Pano_Angle_X) - x * math.sin(Pano_Angle_X) + f * math.cos(
        Pano_Angle_X) * math.cos(Pano_Angle_Y)
    mask = Delta >= 0
    a = Fenzi_x / Fenmu
    a = torch.round(a * 1e5) / 1e5
    FenzixFenmu = Fenzi_x / Fenmu
    FenzixFenmu[a == 1.0] = 1
    FenzixFenmu[a == -1.0] = -1
    Pano_x_d[mask] = f * torch.acos(FenzixFenmu[mask])
    Pano_y_d = f * (math.pi / 2 + torch.atan(Fenzi_y / Fenmu))
    Pano_x_d[Delta < 0] = f * (math.pi * 2 - torch.acos(FenzixFenmu[Delta < 0]))
    xx = torch.floor(Pano_x_d + 0.5)
    xx[xx < 0] = 0
    xx[xx >= cols] -= cols
    xx = xx.long()
    yy = torch.floor(Pano_y_d + 0.5)
    yy[yy < 0] = 0
    yy[yy >= rows] -= rows
    yy = yy.long()
    result = pano_img[yy, xx].numpy()
    new_result = cv2.flip(cv2.transpose(result), 1)
    # new_cols = result.shape[0] // 6
    # new_rows = result.shape[0] // 6
    # new_result = result[new_rows:new_rows * 5, new_cols * 3:new_cols * 5]
    return new_result
    
def project_pano_image():
    pano_image_dir = "F:/wuwangdun_lunwen_code/data/20240318133510/images30"
    angle_list = [[0, 90], [0, -90], [0, 0], [90, 0], [180, 0], [270, 0]]
    output_dir = "F:/wuwangdun_lunwen_code/data/20240318133510/mapping"

    image_names = os.listdir(pano_image_dir)
    for image_name in tqdm(image_names):
        pano_image = cv2.imread(f"{pano_image_dir}/{image_name}")
        for i, j in angle_list:
            if not os.path.exists(f"{output_dir}/{i}_{j}"):
                os.makedirs(f"{output_dir}/{i}_{j}")
            per_image = PanoPro(pano_image, -i - 90, j)
            cv2.imwrite(f"{output_dir}/{i}_{j}/{image_name.replace('.jpg', '')}_{i}_{j}.jpg", per_image)

def get_error_tifs():
    tif_dir = "H:/wuwangdun_lunwen/wuwangdun_lunwen_code/data/match"
    match_result_path = "H:/wuwangdun_lunwen/wuwangdun_lunwen_code/data/match/0318_clip_by_0316_0316.txt"
    match_points_1 = []
    match_points_2 = []
    with open(match_result_path, 'r') as f:
        lines = f.readlines()
        image_names = lines[0].strip().split(" ")
        image_1_name = image_names[0].replace('.png', '.tif')
        image_2_name = image_names[1].replace('.png', '.tif')
        for line in lines[1:]:
            points = line.strip().split(" ")
            match_points_1.append([float(points[0]), float(points[1])])
            match_points_2.append([float(points[2]), float(points[3])])
    tif_1_path = os.path.join(tif_dir, image_1_name)
    tif_2_path = os.path.join(tif_dir, image_2_name)
    xy_match_points_1 = []
    xy_match_points_2 = []
    with rasterio.open(tif_1_path) as src:
        for x,y in match_points_1:
            xy_match_points_1.append(src.xy(int(x), int(y)))
    with rasterio.open(tif_2_path) as src:
        for x,y in match_points_2:
            xy_match_points_2.append(src.xy(int(x), int(y)))
    # 看是否需要做平移使得误差最小
    # 计算对应点之间的距离
    translation_x = 0
    translation_y = 0
    for i in range(len(xy_match_points_1)):
        x1, y1 = xy_match_points_1[i]
        x2, y2 = xy_match_points_2[i]
        translation_x += (x1 - x2)
        translation_y += (y1 - y2)
    translation_x /= len(xy_match_points_1)
    translation_y /= len(xy_match_points_1)
    print(f"Translation X: {translation_x}, Translation Y: {translation_y}")

    translation_x = 0
    translation_y = -0.015
    for i in range(len(xy_match_points_2)):
        x2, y2 = xy_match_points_2[i]
        xy_match_points_2[i] = (x2 + translation_x, y2 + translation_y)

    total_dis = 0
    for i in range(len(xy_match_points_1)):
        x1, y1 = xy_match_points_1[i]
        x2, y2 = xy_match_points_2[i]
        distance = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
        total_dis += distance
        print(f"Point {i}: Distance = {distance*100}")
    print(f"Total Distance: {total_dis}")
    avg_dis = total_dis / len(xy_match_points_1)
    print(f"Average Distance: {avg_dis}")

    # 计算每两个点之间的距离
    dis_list = []
    for i in range(len(xy_match_points_1)):
        for j in range(i+1, len(xy_match_points_1)):
            x1, y1 = xy_match_points_1[i]
            x2, y2 = xy_match_points_1[j]
            distance1 = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)

            x1, y1 = xy_match_points_2[i]
            x2, y2 = xy_match_points_2[j]
            distance2 = math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)
            distance = abs(distance1 - distance2)
            dis_list.append(distance)
            print(f"Distance between Point {i} and Point {j}: {distance}")
    print(f"Total Number of Distances: {len(dis_list)}")
    print(f"Total Distance: {sum(dis_list)}")
    avg_dis = sum(dis_list) / len(dis_list)
    print(f"Average Distance: {avg_dis}")
    

def icp():
    source = o3d.io.read_point_cloud("source.pcd")
    target = o3d.io.read_point_cloud("target.pcd")
    threshold = 0.02
    trans_init = np.eye(4)
    result = o3d.pipelines.registration.registration_icp(
        source, target, threshold, trans_init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint()
    )
    print(result.transformation)

# 根据旋转矩阵计算点旋转后的坐标
def rotate_points():
    # 0327-0318
    # pts = np.array([[24.577946, 98.662613, 46.710327], [9.116972, 91.909645, 45.868145], [1.474766, 107.6005, 46.690678], [17.088032, 115.4014, 45.944324]])
    # matrix = np.array([[0.999972037741, -0.000262164568, 0.000813551306, -0.017427574975],
    #                 [0.000260556551, 0.999970416832, 0.001975963431, -0.089329003400],
    #                 [-0.000814067732, -0.001975750728, 0.999970119835, 0.227712377068],
    #                 [0.000000000000, 0.000000000000, 0.000000000000, 1.000000000000]])
    # 0316-0318
    # pts = np.array([[24.5722, 98.6719, 46.7277], [9.125056, 91.907837, 45.855064], [1.448080, 107.5927, 46.697491], [17.054512, 115.4370, 45.903240]])
    # matrix = np.array([[0.999077856541, 0.001652052742, -0.002533845603, -0.039210185409],
    #                     [-0.001646441408, 0.999078631401, 0.002212995198, 0.001348798978],
    #                     [0.002537495224, -0.002208809368, 0.999076783657, 0.275236368179],
    #                     [0.000000000000, 0.000000000000, 0.000000000000, 1.000000000000]])
    # 0324-0318
    pts = np.array([[89.729637, 14.508370, 47.067146], [112.3471, 25.948566, 81.603645], [139.9377, 50.748108, 57.422413], [115.4175, 43.463493, 21.323793]])
    matrix = np.array([[-0.292443096638, -0.175915881991, -0.198168382049, 62.698871612549],
                        [0.119302786887, 0.176117375493, -0.332399725914, 101.059791564941],
                        [0.236609280109, -0.306229233742, -0.077329002321, 33.576297760010],
                        [0.000000000000, 0.000000000000, 0.000000000000, 1.000000000000]])
    # 0314-0318
    pts = np.array([[9.105791, 91.937378, 46.682411], [2.473617, 97.370155, 46.654854], [1.449735, 107.6116, 46.714287], [17.080185, 115.4334, 45.937420]])
    matrix = np.array([[0.994823753834, -0.000954689574, -0.101215407252, 4.853713035583],
                        [0.001294952119, 0.999953627586, 0.003295978531, -0.184205472469],
                        [-0.101211629808, 0.003410123521, -0.994818747044, 92.961166381836],
                        [0.000000000000, 0.000000000000, 0.000000000000, 1.000000000000]])
    # 将点转换为齐次坐标
    # 补成齐次坐标
    ones = np.ones((pts.shape[0], 1))
    pts_h = np.hstack([pts, ones])   # N×4

    # 变换
    pts_transformed_h = (matrix @ pts_h.T).T   # N×4
    pts_transformed = pts_transformed_h[:, :3]

    print(pts_transformed)



if __name__ == '__main__':
    # 全景影像投影
    # project_pano_image()
    # 根据透视图的mask生成全景图的mask
    # get_panoramic_from_perspective_mask()
    # 计算正射影像的误差
    # get_error_tifs()
    # 根据旋转矩阵计算点旋转后的坐标
    rotate_points()



