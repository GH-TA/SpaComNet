from tensorflow.keras.applications.resnet50 import ResNet50,preprocess_input
from tensorflow.keras.preprocessing import image
import pandas as pd
import numpy as np
import os
from scipy import spatial
from tqdm import tqdm
from PIL import Image
from pathlib import Path
import json
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings("ignore")

# 延迟导入cv2，避免DLL初始化问题
def _import_cv2():
    try:
        import cv2
        return cv2
    except ImportError as e:
        raise ImportError(
            "无法导入cv2库，请确认已正确安装opencv-python。"
            "请运行 'python -m pip install -r requirements.txt' 安装依赖。\n"
            f"原始错误信息: {e}"
        )

def split_and_save_patch(image_path, patch_size, coordinates, save_dir):
    """
    根据坐标位置，以及patch的大小切分数据
    Args:
        image_path: 图像特征的路径
        patch_size: 要切分每个patch的尺寸
        coordinates: 坐标
        save_dir: 切分后每个patch的保存路径

    Returns:

    """
    cv2 = _import_cv2()
    image = cv2.imread(image_path)
    for i, coord in enumerate(coordinates):
        x, y = coord
        patch = image[y:y+patch_size[1], x:x+patch_size[0]]
        save_path = os.path.join(save_dir, f'patch_{i}.png')
        cv2.imwrite(save_path, patch)

_RNET50_MODEL = None

def _resnet50_model():
    global _RNET50_MODEL
    if _RNET50_MODEL is None:
        _RNET50_MODEL = ResNet50(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
    return _RNET50_MODEL


def _resnet50_patch(path):
    with image.load_img(path, target_size=(224, 224)) as patch:
        return image.img_to_array(patch)


def RNet50(img_path):
    """Extract unpooled ResNet50 features for a single tile."""
    x = np.expand_dims(_resnet50_patch(img_path), axis=0)
    return _resnet50_model().predict(preprocess_input(x), verbose=0)


def resnet50_features(tile_paths, batch_size=16):
    """Extract the same flattened ResNet50 features for all tiles in order."""
    model = _resnet50_model()
    features = np.empty((len(tile_paths), int(np.prod(model.output_shape[1:]))),
                        dtype=np.float32)
    for start in tqdm(range(0, len(tile_paths), batch_size), desc="ResNet50 features"):
        paths = tile_paths[start:start + batch_size]
        images = np.stack([_resnet50_patch(path) for path in paths])
        output = model(preprocess_input(images), training=False).numpy()
        features[start:start + len(paths)] = output.reshape(len(paths), -1)
    return features


def read_json(json_file):
    """
    读取10X数据的.json文件，确定图像的缩放比例
    Args:
        json_file: .json的文件名

    Returns:读取后的数据

    """
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

# 在 image_crop.py 文件中修改 image_crop 函数的部分代码

def image_crop(image_path, save_path, coord, scale, platform,
               crop_size=50, target_size=224, verbose=False, integer_center=False):
    """
    根据不同平台切分并提取patch特征
    Args:
        image_path: 图像路径
        save_path: 保存patch的路径
        coord: 坐标信息
        scale: 缩放比例
        platform: 平台
        crop_size: 切分大小
        target_size: 目标大小
        verbose:

    Returns:

    """
    if platform == "10X":
        cv2 = _import_cv2()
        image = cv2.imread(image_path)
    else:
        image = image_path
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = (image * 255).astype(np.uint8)
    img_pillow = Image.fromarray(image)
    # img_pillow.show()
    tile_names = []
    col = list()
    row = list()

    with tqdm(total=len(coord),
              desc="Tiling image",
              bar_format="{l_bar}{bar} [ time left: {remaining} ]") as pbar:
        for gene_name, imagerow, imagecol in zip(coord["barcode"], coord["imagerow"], coord["imagecol"]):
            imagecol,imagerow = imagecol * scale,imagerow * scale
            if integer_center:
                imagecol, imagerow = np.floor([imagecol, imagerow])
            col.append(imagecol)
            row.append(imagerow)
            imagerow_down = imagerow - crop_size / 2
            imagerow_up = imagerow + crop_size / 2
            imagecol_left = imagecol - crop_size / 2
            imagecol_right = imagecol + crop_size / 2
            tile = img_pillow.crop(
                (imagecol_left, imagerow_down, imagecol_right, imagerow_up))
            tile.thumbnail((target_size, target_size), Image.Resampling.LANCZOS)
            tile = tile.resize((target_size, target_size))  # 修复：确保 resize 结果被赋值
            # tile_name = str(gene_name) + "-" +str(imagecol) + "-" + str(imagerow) + "-" + str(crop_size)
            tile_name = str(gene_name) + "-" + str(crop_size)
            # 修复：使用 Path 正确处理路径
            out_tile = Path(save_path) / (tile_name + ".png")
            tile_names.append(str(out_tile))
            if verbose:
                print(
                    "generate tile at location ({}, {})".format(
                        str(imagecol), str(imagerow)))
            tile.save(out_tile, "PNG")
            pbar.update(1)
    return tile_names

def compute_HDST_image_similarity(image_path, patch_size, save_dir,coord_path,n_components,dim_reduction="pca"):
    """
    HDST的特征相似性计算
    Args:
        image_path: 图像位置
        patch_size: patch大小
        save_dir: 保存路径
        coord_path: 坐标路径
        n_components: 使用PCA降维，降得维度
        dim_reduction: 使用降维的类型，默认为PCA

    Returns:提取的特征

    """
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path,sep="\t")
        coord = coord.loc[:,~coord.columns.str.contains("Unname")]
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    coord = coord.astype(int)
    coord_x_y = []
    for i in range(len(coord)):
        coord_x_y.append(list(coord.iloc[i]))
    # 对图像进行切分并保存
    split_and_save_patch(image_path, patch_size, coord_x_y, save_dir)
    cos = np.zeros([len(coord), len(coord)])
    rho = np.zeros([len(coord), len(coord)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        ig_1 = RNet50(save_dir + f'patch_{i}.png')
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()

    # 执行特征降维
    # if dim_reduction == "pca":
    #     pca = PCA(n_components=n_components)
    #     reduced_feature = pca.fit_transform(fea)
    # elif dim_reduction == "umap":  # 如果使用 UMAP 进行降维
    #     umap_model = UMAP(n_components=n_components)
    #     reduced_feature = umap_model.fit_transform(fea)
    # else:
    #     raise ValueError("Unsupported dimensionality reduction method. Use 'pca' or 'umap'.")
    return fea

# 在 image_crop.py 文件中修改 compute_10X_image_similarity 函数

# 在 image_crop.py 文件中修改 compute_10X_image_similarity 函数
def compute_10X_image_similarity(image_path,save_path,coord_path,scale_path,n_components,dim_reduction="pca",crop_size=50):
    """
    10X的特征相似性计算
    Args:
        image_path: 图像的路径
        save_path: patch的保存路径
        coord_path: 坐标路径
        scale_path: 10X的缩放路径
        n_components: 使用PCA降维，降的维度信息
        dim_reduction: 使用降维的类型，默认为PCA
        crop_size: 10X中patch的保存与其他平台不同，crop_size保存在了patch的名字中

    Returns: 提取的特征

    """
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path, sep="\t")
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    # 标准化列名：处理有无表头、不同命名的情况
    coord.columns = [c.lower().strip() for c in coord.columns]
    col_map = {}
    for c in coord.columns:
        if c in ('barcode', 'cell_name'):
            col_map[c] = 'barcode'
        elif c in ('in_tissue',):
            col_map[c] = 'in_tissue'
        elif c in ('array_row',):
            col_map[c] = 'row'
        elif c in ('array_col',):
            col_map[c] = 'col'
        elif c in ('pxl_row_in_fullres', 'px_row_in_fullres', 'imagerow'):
            col_map[c] = 'imagerow'
        elif c in ('pxl_col_in_fullres', 'px_col_in_fullres', 'imagecol'):
            col_map[c] = 'imagecol'
    coord.rename(columns=col_map, inplace=True)
    # 过滤 in_tissue=1
    if 'in_tissue' in coord.columns:
        coord = coord[coord['in_tissue'] == 1]
    scale_file = read_json(scale_path)
    if "hires" in image_path:
        scale = scale_file["tissue_hires_scalef"]
    elif "lowers" in image_path:
        scale = scale_file["tissue_lowers_scalef"]
    else:
        scale = 1

    # 确保 save_path 目录存在（这就是最终的patch目录，不需要再创建子目录）
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # 直接使用 save_path 作为图像裁剪的保存路径
    image_crop(image_path, save_path, coord, scale, platform="10X")
    coord_row_col = coord[['imagerow', 'imagecol']].astype(float)
    coord_x_y = []
    for i in range(len(coord_row_col)):
        coord_x_y.append(list(coord_row_col.iloc[i]))
    cos = np.zeros([len(coord_row_col), len(coord_row_col)])
    rho = np.zeros([len(coord_row_col), len(coord_row_col)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        # 直接从 save_path 加载图像文件，不需要额外的 patch 子目录
        img_filename = str(coord["barcode"].iloc[i]) + "-" + str(crop_size) + '.png'
        img_path = os.path.join(save_path, img_filename)  # 直接在 save_path 中查找
        ig_1 = RNet50(img_path)
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()
    # 执行特征降维
    # if dim_reduction == "pca":
    #     pca = PCA(n_components=n_components)
    #     reduced_feature = pca.fit_transform(fea)
    # # elif dim_reduction == "umap":  # 如果使用 UMAP 进行降维
    # #     umap_model = UMAP(n_components=n_components)
    # #     reduced_feature = umap_model.fit_transform(fea)
    # else:
    #     raise ValueError("Unsupported dimensionality reduction method. Use 'pca' or 'umap'.")
    return fea
def compute_slideseq_image_similarity(save_path,coord_path,n_components,dim_reduction="pca",scale=None,background_color = "white",crop_size=50):
    """
    slideseq的特征相似性计算
    Args:
        save_path: 保存路径
        coord_path: 坐标路径
        n_components: 使用PCA降维，降的维度
        dim_reduction: 使用降维的类型，默认为PCA
        scale: 此处为None
        background_color: 生成图像的背景颜色
        crop_size: patch的尺寸

    Returns:提取的特征

    """
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path, sep="\t")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    coord.columns = ["barcode","imagerow","imagecol"]
    if scale == None:
        max_coor = np.max(coord[["imagerow","imagecol"]].values)
        scale = 2000 / max_coor
    # create image
    max_size = np.max([coord["imagerow"].max(), coord["imagecol"].max()])
    max_size = int(max_size + 0.1 * max_size)

    if background_color == "black":
        image = Image.new("RGBA", (max_size, max_size), (0, 0, 0, 0))
    else:
        image = Image.new("RGBA", (max_size, max_size), (255, 255, 255, 255))
    imgarr = np.array(image)
    image_crop(imgarr, save_path, coord, scale,platform="slideseq")
    coord_row_col = coord[["imagerow","imagecol"]].astype(float)
    coord_x_y = []
    for i in range(len(coord_row_col)):
        coord_x_y.append(list(coord_row_col.iloc[i]))
    cos = np.zeros([len(coord_row_col), len(coord_row_col)])
    rho = np.zeros([len(coord_row_col), len(coord_row_col)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        ig_1 = RNet50(save_path + str(coord["barcode"].iloc[i]) + "-" + str(crop_size) +f'.png')
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()
    # 执行特征降维
    if dim_reduction == "pca":
        pca = PCA(n_components=n_components)
        reduced_feature = pca.fit_transform(fea)
    # elif dim_reduction == "umap":  # 如果使用 UMAP 进行降维
    #     umap_model = UMAP(n_components=n_components)
    #     reduced_feature = umap_model.fit_transform(fea)
    else:
        raise ValueError("Unsupported dimensionality reduction method. Use 'pca' or 'umap'.")
    return reduced_feature

def compute_merfish_image_similarity(save_path,coord_path,n_components,dim_reduction="pca",scale=None,background_color = "white",crop_size=50):
    """
    merfish的特征相似性计算
    Args:
        save_path: 保存路径
        coord_path: 坐标路径
        n_components: 使用PCA降维，降的维度
        dim_reduction: 使用降维的类型，默认为PCA
        scale: 此处为None
        background_color: 生成图像的背景颜色
        crop_size: patch的尺寸

    Returns:提取的特征

    """
    if coord_path.endswith('.tsv'):
        coord = pd.read_csv(coord_path, sep="\t")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    elif coord_path.endswith('.csv'):
        coord = pd.read_csv(coord_path, sep=",")
        coord = coord.loc[:, ~coord.columns.str.contains("Unname")]
    else:
        raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
    coord.columns = ["barcode","imagerow","imagecol","cell_class","cluster_ID"]
    if scale == None:
        max_coor = np.max(coord[["imagerow","imagecol"]].values)
        scale = 2000 / max_coor
    # create image
    max_size = np.max([coord["imagerow"].max(), coord["imagecol"].max()])
    max_size = int(max_size + 0.1 * max_size)

    if background_color == "black":
        image = Image.new("RGB", (max_size, max_size), (0, 0, 0, 0))
    else:
        image = Image.new("RGB", (max_size, max_size), (255, 255, 255, 255))
    imgarr = np.array(image)
    image_crop(imgarr, save_path, coord, scale,platform="merfish")
    coord_row_col = coord[["imagerow","imagecol"]].astype(float)
    coord_x_y = []
    for i in range(len(coord_row_col)):
        coord_x_y.append(list(coord_row_col.iloc[i]))
    cos = np.zeros([len(coord_row_col), len(coord_row_col)])
    rho = np.zeros([len(coord_row_col), len(coord_row_col)])
    feature = [[]]
    for i in tqdm(range(len(coord)), desc="Add image feature"):
        ig_1 = RNet50(save_path + str(coord["barcode"].iloc[i]) + "-" + str(crop_size) +f'.png')
        img_1 = ig_1.flatten()
        feature.append(img_1)
    fea = pd.DataFrame(feature)
    fea = fea.dropna()
    # 执行特征降维
    if dim_reduction == "pca":
        pca = PCA(n_components=n_components)
        reduced_feature = pca.fit_transform(fea)
    # elif dim_reduction == "umap":  # 如果使用 UMAP 进行降维
    #     umap_model = UMAP(n_components=n_components)
    #     reduced_feature = umap_model.fit_transform(fea)
    else:
        raise ValueError("Unsupported dimensionality reduction method. Use 'pca' or 'umap'.")
    return reduced_feature

# 不同平台图像相似性计算
def feature_extract_extraction(save_path,coord_path,platform,n_components = None,image_path = None,scale_path = None):
    """
    不同平台图像相似性计算
    Args:
        save_path: 保存patch的路径
        coord_path: 坐标路径
        platform: 数据的平台
        n_components: PCA降维的维度
        image_path: 图像路径
        scale_path: 缩放文件路径，除10X外，其他平台为None

    Returns: 提取的特征

    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    if platform == "HDST":
        patch_size = (64,64)
        fea = compute_HDST_image_similarity(image_path,patch_size,save_path,coord_path,n_components)
        return fea
    elif platform == "10X":
        fea = compute_10X_image_similarity(image_path, save_path, coord_path,scale_path,n_components)
        return fea
    elif platform == "sildeseq":
        fea = compute_slideseq_image_similarity(save_path, coord_path,n_components)
        return fea
    elif platform == "merfish":
        fea = compute_merfish_image_similarity(save_path, coord_path,n_components)
        return fea
    else:
        raise ValueError("Unsupported platfrom.Only 'HDST','10X','slideseq','merfish'")