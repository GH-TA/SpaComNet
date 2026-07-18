import os
import sys
import scanpy as sc
import pandas as pd
import numpy as np
import tarfile
import gzip
import shutil
import zipfile
import glob 
import importlib
import traceback

# 导入 args 模块
import model.args as args

# 延迟导入依赖 args 的模块
def get_gran():
    from model.create_link_matrix import GRAN, genarate_adj_matrix
    return GRAN, genarate_adj_matrix

def get_image_extractor():
    from model.image_crop import feature_extract_extraction
    return feature_extract_extraction


def find_image_file(spatial_dir):
    """
    在 spatial 目录中按优先级查找组织图像文件
    优先级: tissue_hires_image > *hires* > *image.tif* > *image* > *lowres*
    """
    if not os.path.exists(spatial_dir):
        return None
    
    files = [f for f in os.listdir(spatial_dir) 
             if os.path.isfile(os.path.join(spatial_dir, f))]
    
    patterns_hires = [
        'tissue_hires_image.png', 'tissue_hires_image.tif', 
        'tissue_hires_image.tiff', 'tissue_hires_image.jpg'
    ]
    for p in patterns_hires:
        if p in files:
            return os.path.join(spatial_dir, p)
    
    for f in files:
        if 'hires' in f.lower() and f.lower().endswith(('.png', '.tif', '.tiff', '.jpg')):
            return os.path.join(spatial_dir, f)
    
    for f in files:
        if f.lower().endswith(('.tif', '.tiff')) and 'image' in f.lower():
            return os.path.join(spatial_dir, f)
    
    for f in files:
        if 'image' in f.lower() and f.lower().endswith(('.png', '.jpg', '.jpeg')):
            return os.path.join(spatial_dir, f)
    
    for f in files:
        if 'lowres' in f.lower() and f.lower().endswith(('.png', '.tif', '.tiff', '.jpg')):
            print(f"  ⚠️ 警告: 使用低分辨率图像 {f}")
            return os.path.join(spatial_dir, f)
    
    return None


def _read_10x_mtx_smart(raw_path, var_names='gene_symbols'):
    """智能读取10x MTX数据，支持压缩(.gz)和未压缩两种格式"""
    import scipy.io
    
    mtx_gz = os.path.join(raw_path, 'matrix.mtx.gz')
    mtx_raw = os.path.join(raw_path, 'matrix.mtx')
    bc_gz = os.path.join(raw_path, 'barcodes.tsv.gz')
    bc_raw = os.path.join(raw_path, 'barcodes.tsv')
    
    feat_candidates = ['features.tsv', 'genes.tsv']
    feat_gz = None
    feat_raw = None
    for c in feat_candidates:
        gz = os.path.join(raw_path, c + '.gz')
        raw = os.path.join(raw_path, c)
        if os.path.exists(gz):
            feat_gz = gz
        if os.path.exists(raw):
            feat_raw = raw
    
    has_compressed = os.path.exists(mtx_gz) and os.path.exists(bc_gz) and (feat_gz is not None)
    has_uncompressed = os.path.exists(mtx_raw) and os.path.exists(bc_raw) and (feat_raw is not None)
    
    if has_compressed:
        print(f"  读取压缩格式10x数据...")
        return sc.read_10x_mtx(raw_path, var_names=var_names)
    
    elif has_uncompressed:
        print(f"  读取未压缩格式10x数据（直接读取，不生成.gz副本）...")
        mat = scipy.io.mmread(mtx_raw)
        if not scipy.sparse.isspmatrix_csr(mat):
            mat = mat.tocsr()
        
        with open(bc_raw, 'r', encoding='utf-8') as f:
            barcodes = [line.strip() for line in f]
        
        features = pd.read_csv(feat_raw, sep='\t', header=None)
        adata = sc.AnnData(mat.T)
        adata.obs_names = barcodes
        
        if var_names == 'gene_symbols' and features.shape[1] >= 2:
            adata.var_names = features.iloc[:, 1].values
            adata.var['gene_ids'] = features.iloc[:, 0].values
        else:
            adata.var_names = features.iloc[:, 0].values
        
        return adata
    
    else:
        print(f"  ⚠️ 未找到完整10x文件集，尝试 scanpy 默认读取...")
        return sc.read_10x_mtx(raw_path, var_names=var_names)


def _save_sparse_adata_chunked(adata, output_file, chunk_size=5000):
    """
    分块将稀疏AnnData写入TSV，避免 toarray() 内存爆炸。
    header 第一列明确命名为 'barcode'，确保 pandas 读取时索引列有名。
    """
    n_obs = adata.n_obs
    n_vars = adata.n_vars
    var_names = list(adata.var_names)
    obs_names = list(adata.obs_names)
    
    print(f"  分块写入: {n_obs} spots × {n_vars} genes, 每块 {chunk_size} spots")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('barcode\t' + '\t'.join(var_names) + '\n')
        
        for start in range(0, n_obs, chunk_size):
            end = min(start + chunk_size, n_obs)
            chunk_dense = adata.X[start:end, :].toarray()
            chunk_df = pd.DataFrame(chunk_dense, index=obs_names[start:end], columns=var_names)
            chunk_df.to_csv(f, sep='\t', header=False)
            
            del chunk_dense, chunk_df
            import gc
            gc.collect()
            
            if end == n_obs or ((end // chunk_size) % 10 == 0):
                print(f"    进度: {end}/{n_obs} ({end/n_obs*100:.1f}%)")
    
    file_size = os.path.getsize(output_file) / 1024 / 1024
    print(f"  分块写入完成: {file_size:.1f} MB")


def is_valid_dataset(path):
    """检查目录是否是有效的空间转录组数据集"""
    if not os.path.isdir(path):
        return False
    
    spatial_dir = os.path.join(path, "spatial")
    raw_matrix_dir = os.path.join(path, "raw_feature_bc_matrix")
    filtered_dir = os.path.join(path, "filtered_feature_bc_matrix")
    
    has_spatial = os.path.exists(spatial_dir) and os.path.isdir(spatial_dir)
    has_raw = os.path.exists(raw_matrix_dir) and os.path.isdir(raw_matrix_dir)
    has_filtered = os.path.exists(filtered_dir) and os.path.isdir(filtered_dir)
    
    has_h5 = any(f.endswith(('.h5', '.hdf5')) for f in os.listdir(path) 
                 if os.path.isfile(os.path.join(path, f)))
    
    has_h5_in_raw = False
    if has_raw:
        has_h5_in_raw = any(f.endswith(('.h5', '.hdf5')) 
                           for f in os.listdir(raw_matrix_dir))
    
    return has_spatial or has_raw or has_filtered or has_h5 or has_h5_in_raw

def discover_subdatasets(parent_path, keyword_filter=None):
    """发现父目录下所有有效子数据集"""
    subdatasets = []
    
    if not os.path.exists(parent_path):
        print(f"错误: 父目录不存在 {parent_path}")
        return subdatasets
    
    print(f"扫描目录: {parent_path}")
    try:
        items = sorted([d for d in os.listdir(parent_path) 
                       if os.path.isdir(os.path.join(parent_path, d)) and not d.startswith('.')])
    except Exception as e:
        print(f"读取目录失败: {e}")
        return subdatasets
    
    for item in items:
        if item in ['result', '__pycache__', 'TFTG', 'L_R_file', 'processed', 'patch']:
            continue
            
        item_path = os.path.join(parent_path, item)
        
        if is_valid_dataset(item_path):
            if keyword_filter and keyword_filter not in item:
                print(f"  跳过 {item} (不匹配关键词 '{keyword_filter}')")
                continue
            
            subdatasets.append((item_path, item))
            print(f"  ✓ 发现数据集: {item}")
    
    print(f"共发现 {len(subdatasets)} 个有效子数据集")
    return subdatasets

def update_args_paths(dataset_path, dataset_name):
    """动态更新args模块中的所有路径变量"""
    spatial_dir = os.path.join(dataset_path, "spatial")
    
    image_path = find_image_file(spatial_dir)
    if not image_path:
        image_path = os.path.join(spatial_dir, "tissue_hires_image.png")
    
    coord_path = os.path.join(spatial_dir, "tissue_positions_list.csv")
    if not os.path.exists(coord_path):
        for f in os.listdir(spatial_dir) if os.path.exists(spatial_dir) else []:
            if "tissue_positions" in f and (f.endswith(".csv") or f.endswith(".parquet")):
                coord_path = os.path.join(spatial_dir, f)
                break
    
    save_path = os.path.join(dataset_path, "patch")
    scale_path = os.path.join(spatial_dir, "scalefactors_json.json")
    
    parent_name = os.path.basename(os.path.dirname(dataset_path))
    if parent_name.startswith("GSE") and dataset_name.startswith("GSM"):
        full_dataset_name = f"{parent_name}_{dataset_name}"
    else:
        full_dataset_name = dataset_name
    
    count_path = os.path.join(spatial_dir, f"{full_dataset_name}_count.tsv")
    
    args.data_root = dataset_path
    args.spatial_dir = spatial_dir
    args.image_path = image_path
    args.save_path = save_path
    args.coord_path = coord_path
    args.scale_path = scale_path
    args.count_path = count_path
    
    os.makedirs(spatial_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)
    
    return {
        'data_root': dataset_path,
        'spatial_dir': spatial_dir,
        'image_path': image_path,
        'save_path': save_path,
        'coord_path': coord_path,
        'scale_path': scale_path,
        'count_path': count_path,
        'dataset_name': full_dataset_name,
        'raw_name': dataset_name
    }

def extract_compressed_files_if_needed(data_root_override=None):
    """解压压缩文件"""
    target_root = data_root_override if data_root_override else args.data_root
    spatial_dir = os.path.join(target_root, "spatial")
    
    if not os.path.exists(spatial_dir):
        return
    
    files_to_delete = []
    
    for file in os.listdir(spatial_dir):
        file_path = os.path.join(spatial_dir, file)
        
        if not os.path.isfile(file_path):
            continue
            
        if file.endswith(".tar.gz"):
            print(f"解压 .tar.gz: {file}")
            try:
                with tarfile.open(file_path, 'r:gz') as tar:
                    tar.extractall(path=spatial_dir)
                files_to_delete.append(file_path)
            except Exception as e:
                print(f"解压失败: {e}")
                
        elif file.endswith(".gz") and not file.endswith(".tar.gz"):
            output_file = file_path[:-3]
            if os.path.exists(output_file):
                continue
            print(f"解压 .gz: {file}")
            try:
                with gzip.open(file_path, 'rb') as f_in:
                    with open(output_file, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
                files_to_delete.append(file_path)
            except Exception as e:
                print(f"解压失败: {e}")
                
        elif file.endswith(".zip"):
            print(f"解压 .zip: {file}")
            try:
                with zipfile.ZipFile(file_path, 'r') as zip_ref:
                    zip_ref.extractall(spatial_dir)
                files_to_delete.append(file_path)
            except Exception as e:
                print(f"解压失败: {e}")
    
    for file_path in files_to_delete:
        try:
            os.remove(file_path)
            print(f"已删除: {os.path.basename(file_path)}")
        except Exception as e:
            print(f"删除失败: {e}")

def find_h5_file(dataset_path):
    """智能查找h5文件"""
    for f in os.listdir(dataset_path):
        if f.endswith(('.h5', '.hdf5')):
            if 'filtered' in f.lower():
                return os.path.join(dataset_path, f), 'h5_filtered'
    
    raw_dir = os.path.join(dataset_path, "raw_feature_bc_matrix")
    if os.path.exists(raw_dir):
        h5_files = [f for f in os.listdir(raw_dir) if f.endswith(('.h5', '.hdf5'))]
        if h5_files:
            for f in h5_files:
                if 'filtered' in f.lower():
                    return os.path.join(raw_dir, f), 'h5_filtered'
            for f in h5_files:
                if 'raw' in f.lower():
                    return os.path.join(raw_dir, f), 'h5_raw'
            return os.path.join(raw_dir, h5_files[0]), 'h5'
    
    filtered_dir = os.path.join(dataset_path, "filtered_feature_bc_matrix")
    if os.path.exists(filtered_dir):
        h5_files = [f for f in os.listdir(filtered_dir) if f.endswith(('.h5', '.hdf5'))]
        if h5_files:
            return os.path.join(filtered_dir, h5_files[0]), 'h5'
    
    return None, None

def detect_data_format(dataset_path):
    """检测数据格式"""
    mtx_path = os.path.join(dataset_path, "raw_feature_bc_matrix")
    if os.path.exists(mtx_path) and os.path.isdir(mtx_path):
        has_mtx = any(
            os.path.exists(os.path.join(mtx_path, f)) 
            for f in ['matrix.mtx', 'matrix.mtx.gz']
        )
        if has_mtx:
            print(f"  检测到MTX格式")
            return "mtx"
    
    h5_path, h5_type = find_h5_file(dataset_path)
    if h5_path:
        print(f"  检测到H5格式: {os.path.basename(h5_path)} ({h5_type})")
        return "h5"
    
    print(f"  警告: 未识别数据格式")
    print(f"  目录内容: {os.listdir(dataset_path)[:10]}")
    return "unknown"

def process_expression_data_direct(dataset_base_path, dataset_name):
    """处理表达数据"""
    print(f"检测数据格式: {dataset_base_path}")
    data_format = detect_data_format(dataset_base_path)
    
    if data_format == "unknown":
        print(f"  错误: 无法识别数据格式")
        for root, dirs, files in os.walk(dataset_base_path):
            level = root.replace(dataset_base_path, '').count(os.sep)
            indent = ' ' * 2 * level
            print(f"{indent}{os.path.basename(root)}/")
            subindent = ' ' * 2 * (level + 1)
            for file in files[:5]:
                print(f"{subindent}{file}")
        raise ValueError(f"未知格式: {dataset_base_path}")
    
    skip_tissue_filter = False
    
    try:
        adata = None
        
        if data_format == "mtx":
            raw_path = os.path.join(dataset_base_path, "raw_feature_bc_matrix")
            print(f"读取MTX: {raw_path}")
            adata = _read_10x_mtx_smart(raw_path, var_names='gene_symbols')
            
        elif data_format == "h5":
            h5_file, h5_type = find_h5_file(dataset_base_path)
            print(f"读取H5: {os.path.basename(h5_file)} ({h5_type})")
            adata = sc.read_10x_h5(h5_file)
            
            if h5_type == 'h5_filtered':
                skip_tissue_filter = True
                print(f"  ℹ️ 检测到 Filtered H5，将跳过 in_tissue 二次筛选")

        print(f"原始维度: {adata.shape}")
        
        spatial_dir = os.path.join(dataset_base_path, "spatial")
        positions_file = None
        
        if os.path.exists(spatial_dir):
            for f in os.listdir(spatial_dir):
                if "tissue_positions" in f and (f.endswith(".csv") or f.endswith(".parquet")):
                    positions_file = os.path.join(spatial_dir, f)
                    break
        
        if positions_file and not skip_tissue_filter:
            print(f"读取位置: {os.path.basename(positions_file)}")
            try:
                if positions_file.endswith('.parquet'):
                    positions = pd.read_parquet(positions_file)
                else:
                    positions = pd.read_csv(positions_file)
                
                print(f"  检测到列名: {positions.columns.tolist()}")
                print(f"  前3行 in_tissue 值: {positions.iloc[:3]['in_tissue'].tolist() if 'in_tissue' in positions.columns else 'N/A'}")
                
                if 'barcode' not in positions.columns or len(positions.columns) < 6:
                    print(f"  列名不符合预期，重新读取...")
                    positions = pd.read_csv(positions_file, header=None,
                                           names=['barcode', 'in_tissue', 'array_row', 'array_col',
                                                  'pxl_row_in_fullres', 'pxl_col_in_fullres'])
                
                positions['in_tissue'] = pd.to_numeric(positions['in_tissue'], errors='coerce').fillna(0).astype(int)
                tissue_dist = positions['in_tissue'].value_counts()
                print(f"  in_tissue 分布: {tissue_dist.to_dict()}")
                
                valid_barcodes = positions[positions['in_tissue'] == 1]['barcode'].astype(str).tolist()
                
                if len(valid_barcodes) == 0:
                    print(f"  警告: in_tissue筛选为0，使用所有spots")
                    valid_barcodes = positions['barcode'].astype(str).tolist()
                
                n_before = adata.n_obs
                adata = adata[adata.obs_names.isin(valid_barcodes)]
                n_after = adata.n_obs
                
                print(f"  过滤前: {n_before}, 过滤后: {n_after}")
                
                # patch 上限 20000
                MAX_SPOTS = 16000
                if n_after > MAX_SPOTS:
                    print(f"  ⚠️ 过滤后仍有 {n_after} spots，超过上限 {MAX_SPOTS}，随机采样...")
                    import numpy as np
                    np.random.seed(42)
                    selected_idx = np.random.choice(adata.n_obs, MAX_SPOTS, replace=False)
                    adata = adata[selected_idx, :].copy()
                    print(f"  ✅ 采样后: {adata.n_obs} spots")
                
                if n_after == 0:
                    print(f"  警告: 过滤后无数据，使用原始数据")
                    if data_format == "h5":
                        adata = sc.read_10x_h5(find_h5_file(dataset_base_path)[0])
                    else:
                        adata = _read_10x_mtx_smart(
                            os.path.join(dataset_base_path, "raw_feature_bc_matrix"),
                            var_names='gene_symbols'
                        )
                    
            except Exception as e:
                print(f"  读取位置文件出错: {e}，跳过过滤")
        else:
            if skip_tissue_filter:
                print(f"  ✅ 已跳过 in_tissue 过滤（Filtered H5 已预过滤）")
            else:
                print("  未找到位置文件，跳过过滤")
        
        output_file = os.path.join(dataset_base_path, "spatial", f"{dataset_name}_count.tsv")
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        
        if not adata.var_names.is_unique:
            print(f"  处理 {len(adata.var_names) - len(adata.var_names.unique())} 个重复基因名...")
            from collections import Counter
            counts = Counter(adata.var_names)
            new_cols = []
            seen = {}
            for col in adata.var_names:
                if counts[col] > 1:
                    seen[col] = seen.get(col, 0) + 1
                    new_cols.append(f"{col}_{seen[col]}")
                else:
                    new_cols.append(col)
            adata.var_names = new_cols
        
        from scipy.sparse import issparse
        total_elements = adata.n_obs * adata.n_vars
        CHUNK_THRESHOLD = 50_000_000
        FORCE_CHUNK_OBS = 8000
        
        if issparse(adata.X) and (total_elements > CHUNK_THRESHOLD or adata.n_obs > FORCE_CHUNK_OBS):
            print(f"  数据量大 ({adata.n_obs} spots)，分块写入避免内存爆炸...")
            _save_sparse_adata_chunked(adata, output_file, chunk_size=5000)
        else:
            if issparse(adata.X):
                print(f"  转换稀疏矩阵 ({adata.n_obs} x {adata.n_vars})...")
                df = pd.DataFrame(adata.X.toarray(), index=adata.obs_names, columns=adata.var_names)
            else:
                df = pd.DataFrame(adata.X, index=adata.obs_names, columns=adata.var_names)
            df.to_csv(output_file, sep='\t', index_label='barcode')
        
        file_size = os.path.getsize(output_file)/1024/1024
        print(f"保存成功: {file_size:.1f} MB ({adata.n_obs} spots x {adata.n_vars} genes)")
        
        return adata
        
    except Exception as e:
        print(f"处理表达数据出错: {e}")
        traceback.print_exc()
        raise

def align_data_files_safe(data_root, chunk_size=500):
    """
    【核心修复】对齐数据文件（仅检查，不过度过滤，避免邻接矩阵与表达矩阵维度不匹配）
    只有当图像特征与表达矩阵行数基本一致时才执行交集过滤。
    """
    spatial_dir = os.path.join(data_root, "spatial")
    image_path = os.path.join(spatial_dir, "image_feature.csv")
    
    if not os.path.exists(image_path):
        return
    
    try:
        image_df = pd.read_csv(image_path, index_col=0)
        valid_barcodes = set(image_df.index.astype(str).tolist())
        
        if len(valid_barcodes) < 10:
            print(f"  警告: 图像特征仅 {len(valid_barcodes)} 行")
            return
        
        # 查找count文件
        count_path = None
        for f in os.listdir(spatial_dir):
            if "_count.tsv" in f:
                count_path = os.path.join(spatial_dir, f)
                break
        
        if not count_path or not os.path.exists(count_path):
            return
        
        # 【关键修复】先检查行数，若图像特征明显少于表达矩阵，则跳过过滤
        count_header = pd.read_csv(count_path, sep="\t", nrows=0, index_col=0)
        count_barcodes = set(count_header.index.astype(str))
        
        if len(valid_barcodes) < len(count_barcodes) * 0.95:
            print(f"  ⚠️  图像特征 ({len(valid_barcodes)} 行) 明显少于表达矩阵 ({len(count_barcodes)} 行)")
            print(f"      跳过对齐，避免表达矩阵被过度过滤导致与邻接矩阵维度不匹配")
            return
        
        print(f"  对齐表达矩阵 (图像特征: {len(valid_barcodes)} spots, 表达: {len(count_barcodes)} spots)...")
        
        # 仅当两者行数基本一致时才执行交集过滤
        common_barcodes = valid_barcodes.intersection(count_barcodes)
        if len(common_barcodes) == 0:
            print(f"  警告: 无共同 barcode，跳过对齐")
            return
        
        # 分块读取并过滤
        chunks = []
        for chunk in pd.read_csv(count_path, sep="\t", index_col=0, chunksize=chunk_size):
            filtered = chunk[chunk.index.astype(str).isin(common_barcodes)]
            if len(filtered) > 0:
                chunks.append(filtered)
        
        if chunks:
            result = pd.concat(chunks)
            result.to_csv(count_path, sep='\t', index_label='barcode')
            print(f"  对齐完成: {len(result)} 行 (交集)")
            
    except Exception as e:
        print(f"  对齐出错: {e}")

def process_single_dataset(dataset_path, dataset_name, skip_existing=True):
    """处理单个数据集的完整流程"""
    print(f"\n{'='*70}")
    print(f"处理数据集: {dataset_name}")
    print(f"{'='*70}")
    
    paths = update_args_paths(dataset_path, dataset_name)
    
    # ==================== 【核心修复】智能判断是否需要重新处理 ====================
    # 检查所有关键输出文件，而不只是 count.tsv
    key_outputs = {
        'count': paths['count_path'],
        'coord_sampled': os.path.join(paths['spatial_dir'], "tissue_positions_sampled.csv"),
        'grn': os.path.join(paths['spatial_dir'], f"{paths['dataset_name']}_GRAN_matrix.csv"),
        'image_feat': os.path.join(paths['spatial_dir'], "image_feature.csv"),
        'adj': os.path.join(paths['spatial_dir'], "adjacency_matrix.csv"),
    }
    
    existing_outputs = {k: os.path.exists(v) for k, v in key_outputs.items()}
    missing_keys = [k for k, v in existing_outputs.items() if not v]
    count_exists = existing_outputs['count']
    
    # 情况1: count文件不存在 -> 必须完整处理
    need_full_process = not count_exists
    
    # 情况2: count文件存在但异常大(>1GB) -> 删除重新处理
    if count_exists:
        count_size_mb = os.path.getsize(paths['count_path']) / 1024 / 1024
        if count_size_mb > 1024:
            print(f"⚠️  已存在count文件 ({count_size_mb:.0f}MB)，体积异常大，疑似未过滤原始数据，删除后重新处理...")
            try:
                os.remove(paths['count_path'])
                need_full_process = True
            except Exception as e:
                print(f"  ✗ 删除失败: {e}")
    
    # 情况3: count存在且正常，但其他关键文件缺失 -> 保留count，补全后续步骤
    need_partial_process = count_exists and len(missing_keys) > 0 and not need_full_process
    
    # 情况4: 所有文件都存在 -> 跳过
    if skip_existing and count_exists and len(missing_keys) == 0 and not need_full_process:
        print(f"⏭️  所有关键输出文件已存在 ({len(existing_outputs)}个)，跳过处理")
        return True
    
    if need_partial_process:
        print(f"⚠️  发现 {len(missing_keys)} 个关键输出文件缺失: {missing_keys}")
        print(f"  保留现有count文件，仅重新生成缺失的输出...")
    # =======================================================================
    
    try:
        # 1. 解压
        extract_compressed_files_if_needed(dataset_path)
        
        # 2. 表达数据（仅在需要完整处理时执行）
        if need_full_process:
            print("\n[1/5] 处理表达数据...")
            process_expression_data_direct(dataset_path, paths['dataset_name'])
        else:
            print("\n[1/5] 处理表达数据...")
            if not os.path.exists(paths['count_path']):
                process_expression_data_direct(dataset_path, paths['dataset_name'])
            else:
                print("  Count文件已存在，跳过")
        
        # 【核心新增】同步采样坐标文件，确保与 count.tsv 的 barcode 完全一致
        print("\n[同步] 校验并采样坐标文件...")
        try:
            count_df = pd.read_csv(paths['count_path'], sep='\t', index_col=0)
            count_barcodes = set(count_df.index.astype(str))
            print(f"  Count文件: {len(count_barcodes)} spots × {len(count_df.columns)} genes")
            del count_df
            import gc
            gc.collect()
            
            raw_coord_path = paths['coord_path']
            if raw_coord_path.endswith('.parquet'):
                coord_df = pd.read_parquet(raw_coord_path)
            else:
                coord_df = pd.read_csv(raw_coord_path)
            
            coord_df.columns = [c.lower().strip() for c in coord_df.columns]
            if 'barcode' not in coord_df.columns:
                # 文件可能没有表头，用标准 10x Visium 列名重新读取
                coord_df = pd.read_csv(raw_coord_path, header=None,
                                       names=['barcode', 'in_tissue', 'array_row', 'array_col',
                                              'pxl_row_in_fullres', 'pxl_col_in_fullres'])
            coord_df['barcode'] = coord_df['barcode'].astype(str)
            
            coord_filtered = coord_df[coord_df['barcode'].isin(count_barcodes)].copy()
            print(f"  坐标交集: {len(coord_filtered)} / {len(coord_df)} spots")
            
            sampled_coord_path = os.path.join(paths['spatial_dir'], "tissue_positions_sampled.csv")
            coord_filtered.to_csv(sampled_coord_path, index=False)
            
            paths['coord_path'] = sampled_coord_path
            args.coord_path = sampled_coord_path
            print(f"  ✅ 已生成同步坐标文件: {sampled_coord_path}")
            
        except Exception as e:
            print(f"  ⚠️ 坐标同步失败: {e}，使用原始坐标文件（可能内存爆炸）")
        
        # 3. 读取注释
        print("\n[2/5] 读取注释文件...")
        try:
            tf_df = pd.read_csv(args.tf_target_file_path, sep="\t", dtype=str, low_memory=False)
            lr_df = pd.read_csv(args.l_r_file_path, sep="\t", dtype=str, low_memory=False)
            print(f"  转录因子: {len(tf_df)} 条, L-R对: {len(lr_df)} 条")
        except Exception as e:
            print(f"  错误: {e}")
            return False
        
        # 4. 构建GRN（基因预筛选 + 分块读取 + float32）
        print("\n[3/5] 构建GRN...")
        try:
            GRAN, _ = get_gran()
            grn_path = os.path.join(paths['spatial_dir'], f"{paths['dataset_name']}_GRAN_matrix.csv")
            
            if not (skip_existing and os.path.exists(grn_path) and not need_partial_process):
                print(f"  读取count文件...")
                
                try:
                    tf_genes = set(tf_df.iloc[:, 0].dropna().astype(str)).union(
                               set(tf_df.iloc[:, 1].dropna().astype(str)))
                    lr_genes = set(lr_df.iloc[:, 0].dropna().astype(str)).union(
                               set(lr_df.iloc[:, 1].dropna().astype(str)))
                    needed_genes = tf_genes.union(lr_genes)
                    print(f"  GRN相关基因: {len(needed_genes)} 个")
                    
                    header = pd.read_csv(paths['count_path'], sep="\t", nrows=0, index_col=0)
                    available_genes = set(header.columns.astype(str))
                    target_genes = sorted(list(needed_genes.intersection(available_genes)))
                    print(f"  表达矩阵中命中: {len(target_genes)} 个")
                    
                    if len(target_genes) > 0 and len(target_genes) < len(available_genes) * 0.9:
                        chunks = []
                        for chunk in pd.read_csv(
                            paths['count_path'], sep="\t", index_col=0,
                            usecols=target_genes,
                            chunksize=5000,
                            low_memory=False
                        ):
                            chunks.append(chunk.astype(np.float32))
                        count_df = pd.concat(chunks)
                        print(f"  ✅ 分块读取完成: {count_df.shape}")
                    else:
                        print(f"  命中比例过高，直接全量读取...")
                        count_df = pd.read_csv(paths['count_path'], sep="\t", index_col=0)
                        count_df = count_df.astype(np.float32)
                        
                except Exception as read_e:
                    print(f"  ⚠️ 预筛选读取失败: {read_e}")
                    print(f"  回退到标准读取...")
                    count_df = pd.read_csv(paths['count_path'], sep="\t", index_col=0)
                    count_df = count_df.astype(np.float32)
                
                print(f"  构建网络 ({count_df.shape[0]} spots x {count_df.shape[1]} genes)...")
                gran_matrix = GRAN(tf_df, count_df, lr_df)
                gran_matrix.to_csv(grn_path)
                print(f"  GRN已保存: {gran_matrix.shape}")
                del count_df
                import gc
                gc.collect()
            else:
                print("  GRN已存在，跳过")
        except Exception as e:
            print(f"  警告: GRN构建失败: {e}")
            traceback.print_exc()
        
        # 5. 图像特征 - 禁用PCA，保留原始ResNet特征
        print("\n[4/5] 提取图像特征 (原始ResNet特征，不降维)...")
        print("  ⚠️  注意: 此步骤耗时较长，将生成高维原始特征...")
        try:
            feature_extract = get_image_extractor()
            feat_path = os.path.join(paths['spatial_dir'], "image_feature.csv")
            
            if not (skip_existing and os.path.exists(feat_path) and not need_partial_process):
                if os.path.exists(paths['save_path']) and os.path.isdir(paths['save_path']):
                    import shutil
                    print(f"  清理旧patches...")
                    shutil.rmtree(paths['save_path'])
                
                img_path = paths['image_path']
                if not os.path.exists(img_path):
                    print(f"  在 {paths['spatial_dir']} 中搜索图像...")
                    img_path = find_image_file(paths['spatial_dir'])
                    if img_path:
                        print(f"  找到图像: {os.path.basename(img_path)}")
                
                if not img_path or not os.path.exists(img_path):
                    raise FileNotFoundError(f"未找到高分辨率图像文件")
                
                print(f"  开始提取原始图像特征 (n_components=None)...")
                print(f"  使用图像: {os.path.basename(img_path)}")
                
                features = feature_extract(
                    save_path=paths['save_path'],
                    coord_path=paths['coord_path'],
                    platform=args.platform,
                    n_components=None,
                    image_path=img_path,
                    scale_path=paths['scale_path']
                )
                
                if features.shape[1] <= 100 or 'pca_0' in features.columns:
                    print(f"  ⚠️ 警告: 特征仍被降维到 {features.shape[1]} 维")
                    if 'pca_0' in features.columns:
                        features.columns = [str(i) for i in range(features.shape[1])]
                        print(f"  已自动修正列名为数字索引")
                
                if len(features) >= 100:
                    features.to_csv(feat_path)
                    print(f"  ✅ 图像特征提取完成: {features.shape}")
                    print(f"  文件大小: {os.path.getsize(feat_path)/1024/1024:.1f} MB")
                    print(f"  特征维度: {features.shape[1]} 维")
                else:
                    raise ValueError(f"特征数量异常: {len(features)}")
            else:
                print("  图像特征已存在，跳过")
                
        except Exception as e:
            print(f"  ❌ 图像特征提取失败: {e}")
            print("  创建空特征文件以继续...")
            pd.DataFrame([[0]*100]).to_csv(os.path.join(paths['spatial_dir'], "image_feature.csv"))
        
        # 6. 邻接矩阵
        print("\n[5/5] 生成邻接矩阵...")
        try:
            _, genarate_adj = get_gran()
            adj_path = os.path.join(paths['spatial_dir'], "adjacency_matrix.csv")
            
            if not (skip_existing and os.path.exists(adj_path) and not need_partial_process):
                coord_file = paths['coord_path']
                if not os.path.exists(coord_file):
                    for f in os.listdir(paths['spatial_dir']):
                        if "tissue_positions" in f and f.endswith(".csv"):
                            coord_file = os.path.join(paths['spatial_dir'], f)
                            break
                
                if os.path.exists(coord_file):
                    print(f"  使用坐标文件: {os.path.basename(coord_file)}")
                    adj = genarate_adj(coord_file, args.platform)
                    pd.DataFrame(adj).to_csv(adj_path, index=False)
                    print(f"  ✅ 邻接矩阵: {adj.shape}")
                else:
                    print(f"  ❌ 错误: 未找到坐标文件")
            else:
                print("  邻接矩阵已存在，跳过")
        except Exception as e:
            print(f"  ❌ 邻接矩阵生成失败: {e}")
        
        # 7. 对齐
        print("\n[验证] 数据对齐检查...")
        align_data_files_safe(dataset_path)
        
        print(f"\n✅ {dataset_name} 处理完成！")
        return True
        
    except Exception as e:
        print(f"\n❌ {dataset_name} 处理失败: {e}")
        traceback.print_exc()
        return False

def process_data():
    """主入口"""
    print("SpaComNet 数据处理流水线")
    print("=" * 70)
    
    current_root = args.data_root
    # 兼容 args.py 中 data_root 可能是 list 的情况
    if isinstance(current_root, list):
        if len(current_root) == 0:
            print("❌ 错误: args.py 中 data_root 列表为空")
            sys.exit(1)
        current_root = current_root[0]

    mode = getattr(args, 'PROCESS_MODE', 'auto')
    keyword = getattr(args, 'FILTER_KEYWORD', None)
    skip = getattr(args, 'SKIP_PROCESSED', True)
    
    print(f"根目录: {current_root}")
    print(f"处理模式: {mode}")
    print(f"跳过已处理: {skip}")
    print(f"关键词过滤: {keyword if keyword else '无'}")
    
    if mode == "auto":
        subs = discover_subdatasets(current_root, keyword)
        mode = "batch" if len(subs) > 1 else "single"
        print(f"\n自动切换为: {mode}模式 ({len(subs)}个数据集)\n")
    
    if mode == "batch":
        datasets = discover_subdatasets(current_root, keyword)
        if not datasets:
            print("未找到有效数据集！")
            return
        
        results = []
        for idx, (path, name) in enumerate(datasets, 1):
            print(f"\n总进度: [{idx}/{len(datasets)}]")
            ok = process_single_dataset(path, name, skip)
            results.append((name, ok))
        
        print(f"\n{'='*70}")
        print("处理完成报告:")
        success = sum(1 for _, ok in results if ok)
        for name, ok in results:
            status = "✅ 成功" if ok else "❌ 失败"
            print(f"  {status}: {name}")
        print(f"总计: {len(results)}个 | 成功: {success} | 失败: {len(results)-success}")
    
    else:
        if not is_valid_dataset(current_root):
            print(f"警告: {current_root} 可能不是有效数据集")
        
        name = os.path.basename(os.path.normpath(current_root))
        ok = process_single_dataset(current_root, name, skip)
        if not ok:
            sys.exit(1)

if __name__ == "__main__":
    process_data()