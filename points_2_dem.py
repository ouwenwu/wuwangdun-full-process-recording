# dem_from_pointcloud_masked.py
import math
import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin
from scipy.interpolate import griddata
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter


# ---------- 读点与网格 ----------
def read_ground_points(las_path, use_classification=True, ground_classes=(2,)):
    """
    读取 LAS/LAZ，返回地面点 (x, y, z)
    - use_classification=True 按 LAS classification 过滤（2=Ground）
    """
    with laspy.open(las_path) as f:
        las = f.read()
    x, y, z = las.x, las.y, las.z
    if use_classification and hasattr(las, "classification"):
        cls = np.asarray(las.classification)
        mask = np.isin(cls, ground_classes)
        x, y, z = x[mask], y[mask], z[mask]
    return np.array(x, dtype=np.float64), np.array(y, dtype=np.float64), np.array(z, dtype=np.float64)


def compute_grid_extent(x, y, resolution, pad_cells=2):
    """根据点坐标与分辨率，计算格网外包及行列数，并外扩 pad_cells 个像元"""
    xmin, xmax = np.min(x), np.max(x)
    ymin, ymax = np.min(y), np.max(y)

    xmin = math.floor(xmin / resolution) * resolution
    ymin = math.floor(ymin / resolution) * resolution
    xmax = math.ceil(xmax / resolution) * resolution
    ymax = math.ceil(ymax / resolution) * resolution

    xmin -= pad_cells * resolution
    ymin -= pad_cells * resolution
    xmax += pad_cells * resolution
    ymax += pad_cells * resolution

    width  = int(round((xmax - xmin) / resolution))
    height = int(round((ymax - ymin) / resolution))
    return xmin, ymin, xmax, ymax, width, height


def grid_coordinates(xmin, ymax, width, height, resolution):
    """生成格网中心坐标（左上为原点方向），返回 2D 网格坐标 grid_x, grid_y"""
    xs = xmin + (np.arange(width) + 0.5) * resolution
    ys = ymax - (np.arange(height) + 0.5) * resolution
    grid_x, grid_y = np.meshgrid(xs, ys)
    return grid_x, grid_y


# ---------- 内插 ----------
def idw_interpolate(x, y, z, grid_x, grid_y, k=12, power=2.0, eps=1e-12):
    """基于 cKDTree 的 kNN 反距离加权（IDW）"""
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    q = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    dist, idx = tree.query(q, k=k, workers=-1)

    if k == 1:
        w = 1.0 / np.maximum(dist, eps)
        vals = z[idx] * w
        weights = w
    else:
        w = 1.0 / np.power(np.maximum(dist, eps), power)
        vals = (z[idx] * w).sum(axis=1)
        weights = w.sum(axis=1)

    out = (vals / np.maximum(weights, eps)).reshape(grid_x.shape)
    return out


def grid_interpolate(x, y, z, grid_x, grid_y, method="idw", idw_k=12, idw_power=2.0):
    """统一内插入口：'idw' | 'linear' | 'cubic' | 'nearest'"""
    if method == "idw":
        return idw_interpolate(x, y, z, grid_x, grid_y, k=idw_k, power=idw_power)
    elif method in ("linear", "cubic", "nearest"):
        points = np.column_stack([x, y])
        return griddata(points, z, (grid_x, grid_y), method=method)
    else:
        raise ValueError(f"Unknown interpolation method: {method}")


# ---------- 掩膜与空洞处理 ----------
def coverage_mask_radius(grid_x, grid_y, x, y, radius):
    """
    生成“覆盖掩膜”：半径 radius 内若无点 -> 置 True（表示无数据）
    - radius 典型设为 1.5~2.0 * resolution
    """
    tree = cKDTree(np.column_stack([x, y]))
    q = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    dist, _ = tree.query(q, k=1, workers=-1)
    mask = (dist.reshape(grid_x.shape) > radius)
    return mask


def fill_nodata_with_nearest(grid):
    """把 grid 内部的 NaN 用最近邻像元值填补（不会生成新信息，仅修补小洞）"""
    arr = grid.copy()
    mask = ~np.isfinite(arr)
    if not mask.any():
        return arr
    yy, xx = np.indices(arr.shape)
    coords_valid = np.column_stack((yy[~mask], xx[~mask]))
    coords_nodata = np.column_stack((yy[mask], xx[mask]))
    tree = cKDTree(coords_valid)
    _, nn = tree.query(coords_nodata, k=1, workers=-1)
    arr[mask] = arr[~mask][nn]
    return arr


# ---------- 写 GeoTIFF ----------
def write_geotiff(path, grid, xmin, ymax, resolution, crs=None,
                  nodata_val=-9999.0, dtype="float32"):
    """
    写单波段 DEM GeoTIFF
    - crs=None 适用于局部坐标；如需工程坐标 WKT，可传 rasterio.crs.CRS.from_wkt(...)
    - nodata_val：写入文件的 NoData；显示/分析更稳定
    """
    h, w = grid.shape
    transform = from_origin(xmin, ymax, resolution, resolution)

    out = grid.astype(dtype, copy=True)
    # 将非有限值改为 nodata_val
    out[~np.isfinite(out)] = nodata_val

    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": out.dtype,
        "crs": crs,  # None 也可
        "transform": transform,
        "compress": "LZW",
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "nodata": float(nodata_val),
        "BIGTIFF": "IF_SAFER",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out, 1)


# ---------- 主流程 ----------
def build_dem_with_mask(
    las_path,
    out_tif,
    resolution=0.1,
    method="idw",        # 'idw' | 'linear' | 'cubic' | 'nearest'
    idw_k=12,
    idw_power=2.0,
    mask_radius_factor=1.5,   # 掩膜半径 = factor * resolution
    fill_small_holes=True,    # 仅填补内部小洞；掩膜外区域保持 NoData
    smooth_sigma=None,        # 可选平滑（像元），如 1.0
    use_classification=True,  # 是否按分类码过滤地面点
    crs=None,                 # 局部坐标 -> None；或传工程坐标 WKT/CRS
    nodata_val=-9999.0
):
    print("1) 读取地面点 ...")
    x, y, z = read_ground_points(las_path, use_classification=use_classification)
    if len(x) == 0:
        raise RuntimeError("未找到地面点，请检查 classification 或关闭 use_classification=True")

    print(f"   地面点数量: {len(x):,}")

    print("2) 计算格网范围 ...")
    xmin, ymin, xmax, ymax, width, height = compute_grid_extent(x, y, resolution)
    print(f"   extent: [{xmin:.3f}, {ymin:.3f}] - [{xmax:.3f}, {ymax:.3f}]")
    print(f"   size  : {width} x {height}")

    print("3) 生成格网坐标 ...")
    grid_x, grid_y = grid_coordinates(xmin, ymax, width, height, resolution)

    print(f"4) {method.upper()} 内插 ...")
    grid_z = grid_interpolate(x, y, z, grid_x, grid_y, method=method, idw_k=idw_k, idw_power=idw_power)

    # 生成覆盖掩膜：掩膜为 True 的位置表示“无点覆盖” -> 置为 NaN
    radius = float(mask_radius_factor) * float(resolution)
    print(f"5) 生成覆盖掩膜 (radius = {radius:.3f}) ...")
    mask = coverage_mask_radius(grid_x, grid_y, x, y, radius=radius)
    grid_z[mask] = np.nan

    # 仅对“未被掩膜”的区域做小洞填补（保留边界外的 NaN）
    if fill_small_holes:
        print("6) 填补内部小洞（最近邻） ...")
        # 先暂存掩膜，填补时不跨越掩膜区域
        keep_nan = mask.copy()
        # 将掩膜区置为一个特殊值，防止被填补
        temp = grid_z.copy()
        temp[keep_nan] = np.nan
        temp = fill_nodata_with_nearest(temp)
        # 还原掩膜外为 NaN
        temp[keep_nan] = np.nan
        grid_z = temp

    if smooth_sigma is not None and smooth_sigma > 0:
        print(f"7) 平滑 (gaussian sigma={smooth_sigma}) ...")
        # 只平滑有效区域；NaN 先替换为最近邻，滤波后再恢复 NaN
        valid_mask = np.isfinite(grid_z)
        tmp = grid_z.copy()
        tmp[~valid_mask] = fill_nodata_with_nearest(tmp)[~valid_mask]
        tmp = gaussian_filter(tmp, sigma=float(smooth_sigma))
        tmp[~valid_mask] = np.nan
        grid_z = tmp

    print("8) 写出 DEM GeoTIFF ...")
    write_geotiff(out_tif, grid_z, xmin, ymax, resolution, crs=crs, nodata_val=nodata_val, dtype="float32")
    print(f"完成：{out_tif}")


# ---------- 示例调用 ----------
if __name__ == "__main__":
    las_path = "F:/wuwangdun_lunwen_data/dem_ortho_generation/points_int.las"    # 支持 .las/.laz
    out_tif  = "F:/wuwangdun_lunwen_data/dem_ortho_generation/dem.tif"

    build_dem_with_mask(
        las_path=las_path,
        out_tif=out_tif,
        resolution=0.005,        # 单位=你的局部坐标单位（比如米）
        method="idw",           # 或 'linear'/'cubic'/'nearest'
        idw_k=12,
        idw_power=2.0,
        mask_radius_factor=1.8, # 掩膜半径 = 1.8 * 分辨率（可调）
        fill_small_holes=True,  # 仅填局部小洞
        smooth_sigma=None,      # 需要更平滑可设为 0.8~1.2
        use_classification=None,
        crs=None,               # 局部坐标 -> None；若需工程坐标可传自定义 CRS
        nodata_val=-9999.0
    )
