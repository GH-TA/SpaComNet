import os
import shutil
import tarfile
import zipfile
import gzip
import glob
import re
import argparse

# 导入配置
try:
    from model.args import data_root, processed_data_dir, ROOT
except ImportError:
    data_root = r"Dataset\GSE280318_RAW.tar"
    processed_data_dir = "Dataset"
    ROOT = os.path.dirname(os.path.abspath(__file__))

# 兼容 args.py 中 data_root 可能是 list 的情况
if isinstance(data_root, list):
    if len(data_root) == 0:
        raise ValueError("args.py 中 data_root 列表为空，请填入要处理的数据集路径")
    data_root = data_root[0]  # File_organization.py 每次只处理一个数据集


def ensure_dir(path):
    """确保目录存在"""
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def extract_archive(archive_path, extract_to, delete_after=False):
    """
    解压 tar/tar.gz/zip/rar，可选解压后删除原文件
    返回: (success: bool, extracted_files: list)
    """
    print(f"  📦 解压: {os.path.basename(archive_path)}")
    ensure_dir(extract_to)
    extracted = []

    try:
        if archive_path.endswith('.tar.gz') or archive_path.endswith('.tgz'):
            with tarfile.open(archive_path, "r:gz") as t:
                t.extractall(extract_to, filter='data')
                extracted = t.getnames()
        elif archive_path.endswith('.tar'):
            with tarfile.open(archive_path, "r:") as t:
                t.extractall(extract_to, filter='data')
                extracted = t.getnames()
        elif archive_path.endswith('.zip'):
            with zipfile.ZipFile(archive_path, 'r') as z:
                z.extractall(extract_to)
                extracted = z.namelist()
        elif archive_path.endswith('.rar'):
            try:
                import rarfile
                with rarfile.RarFile(archive_path, 'r') as rf:
                    rf.extractall(extract_to)
                    extracted = rf.namelist()
            except ImportError:
                print("  ⚠️ rarfile 库未安装，请运行: pip install rarfile")
                print("  ⚠️ 还需要系统安装 unrar 工具: conda install -c conda-forge unrar")
                return False, []
        else:
            return False, []
        
        if delete_after and os.path.exists(archive_path):
            os.remove(archive_path)
            print(f"     ✓ 已删除原压缩包")
        return True, extracted
    except Exception as e:
        print(f"  ✗ 解压失败: {e}")
        return False, []


def flatten_sample_directory(sample_dir):
    """
    扁平化：删除中间文件夹（如 A2, PP1, NS1），内容提升到样本根目录
    返回: 是否执行了扁平化
    """
    if not os.path.exists(sample_dir):
        return False

    flattened = False
    for _ in range(3):  # 最多递归3层
        subdirs = [d for d in os.listdir(sample_dir)
                   if os.path.isdir(os.path.join(sample_dir, d))]

        sample_name = os.path.basename(sample_dir)

        # 找出所有应扁平化的子目录（不限于只有一个的情况）
        to_flatten = []
        for d in subdirs:
            if d in ['raw_feature_bc_matrix', 'spatial', 'patch']:
                continue
            should = (
                d in sample_name or
                (d.isupper() and len(d) <= 4) or
                re.match(r'^[A-Z]\d+$', d)  # 如 A1, A2, B3
            )
            if should:
                to_flatten.append(d)

        if not to_flatten:
            break

        for mid_folder in to_flatten:
            mid_path = os.path.join(sample_dir, mid_folder)
            print(f"    🗂️  扁平化 '{mid_folder}' -> 根目录")
            moved = 0
            for item in os.listdir(mid_path):
                src = os.path.join(mid_path, item)
                dst = os.path.join(sample_dir, item)
                if os.path.isdir(src) and os.path.isdir(dst):
                    # 目标目录已存在，合并内容
                    for subitem in os.listdir(src):
                        subsrc = os.path.join(src, subitem)
                        subdst = os.path.join(dst, subitem)
                        if not os.path.exists(subdst):
                            shutil.move(subsrc, subdst)
                            moved += 1
                    if not os.listdir(src):
                        os.rmdir(src)
                elif not os.path.exists(dst):
                    shutil.move(src, dst)
                    moved += 1
            try:
                if not os.listdir(mid_path):
                    os.rmdir(mid_path)
                    print(f"    ✓ 完成（移动 {moved} 项）")
                    flattened = True
            except Exception as e:
                print(f"    ⚠️ 删除空目录失败: {e}")
    return flattened


def extract_sample_suffix(filename, gsm_prefix):
    """提取样本后缀（如 frozen_a_3, ffpe_c_21, A1, PP1, P2CRC）"""
    if not filename.startswith(gsm_prefix + '_'):
        return None
    
    remainder = filename[len(gsm_prefix) + 1:]
    parts = remainder.split('_')
    
    # 停止词：遇到这些说明样本名结束
    stop_words = ['barcodes', 'features', 'feature', 'matrix', 'aligned', 
                  'detected', 'tissue', 'scalefactors', 'image', 'annotation',
                  'positions', 'fiducials', 'filtered', 'raw', 'tls', 'matrix.h5',
                  'bc', 'alignment', 'spatial']
    
    suffix = []
    for part in parts:
        pl = part.lower()
        if any(sw == pl or pl.startswith(sw) for sw in stop_words):
            break
        suffix.append(part)
    
    return '_'.join(suffix) if suffix else None


def rename_spatial_files(spatial_dir, sample_name):
    """
    重命名 spatial 文件：解压 .gz 并去掉 GSM 前缀，标准化命名
    同时处理非标准文件如 alignment_file.json, image.tif 等
    """
    if not os.path.exists(spatial_dir):
        return 0
    
    files = [f for f in os.listdir(spatial_dir) if os.path.isfile(os.path.join(spatial_dir, f))]
    if not files:
        return 0
    
    processed = 0
    prefix = sample_name + '_' if sample_name else None
    
    # 如果没有提供 sample_name，尝试从文件推断
    if not prefix:
        for f in files:
            if f.startswith('GSM'):
                parts = f.split('_')
                if len(parts) >= 3:
                    prefix = '_'.join(parts[:3]) + '_'
                    break
    
    if not prefix:
        return 0
    
    # 标准 spatial 文件名映射（去掉前缀后的名字 -> 标准名字）
    std_names = {
        'aligned_fiducials.jpg': 'aligned_fiducials.jpg',
        'detected_tissue_image.jpg': 'detected_tissue_image.jpg',
        'scalefactors_json.json': 'scalefactors_json.json',
        'tissue_hires_image.png': 'tissue_hires_image.png',
        'tissue_lowres_image.png': 'tissue_lowres_image.png',
        'tissue_positions_list.csv': 'tissue_positions_list.csv',
        'tissue_positions.csv': 'tissue_positions_list.csv',
        'tissue_positions.parquet': 'tissue_positions.parquet',
    }
    
    for filename in files:
        if not filename.startswith(prefix):
            continue
        
        middle = filename[len(prefix):]
        src_path = os.path.join(spatial_dir, filename)
        
        # ========== 处理 .gz 压缩文件 ==========
        if middle.endswith('.gz'):
            inner = middle[:-3]
            target = None
            
            # 检查是否在标准映射中
            for src, dst in std_names.items():
                if inner == src:
                    target = dst
                    break
            
            # 特殊处理：alignment_file.json.gz -> alignment_file.json
            if inner.endswith('alignment_file.json'):
                target = 'alignment_file.json'
            
            # 特殊处理：xxx_image.tif.gz -> image.tif（保留样本前缀）
            if inner.endswith('_image.tif'):
                target = f"{sample_name}_image.tif"
            
            if target:
                try:
                    dst_path = os.path.join(spatial_dir, target)
                    if os.path.exists(dst_path):
                        os.remove(src_path)  # 目标已存在，删除gz
                        continue
                    
                    with gzip.open(src_path, 'rb') as f_in:
                        with open(dst_path, 'wb') as f_out:
                            shutil.copyfileobj(f_in, f_out)
                    os.remove(src_path)
                    print(f"      ✓ 解压: {filename} -> {target}")
                    processed += 1
                except Exception as e:
                    print(f"      ✗ 解压失败 {filename}: {e}")
        
        # ========== 处理非 .gz 文件（重命名） ==========
        else:
            # 标准重命名
            if middle in std_names and middle != std_names[middle]:
                try:
                    dst = os.path.join(spatial_dir, std_names[middle])
                    if not os.path.exists(dst):
                        shutil.move(src_path, dst)
                        print(f"      ✓ 重命名: {filename} -> {std_names[middle]}")
                        processed += 1
                except Exception as e:
                    print(f"      ✗ 重命名失败 {filename}: {e}")
            
            # 对于非标准文件，保留原样但去掉 GSM 前缀（如 image.tif）
            # 注意：如果 middle 就是标准名，已经处理过了，这里不再重复
    
    return processed


def extract_all_gz_in_directory(target_dir, delete_after=True, skip_dirs=None):
    """
    【新增】递归解压目录内所有残留的 .gz 文件（非 .tar.gz）
    默认跳过 raw_feature_bc_matrix，保持 10x 标准格式（barcodes.tsv.gz 等）
    """
    if skip_dirs is None:
        skip_dirs = {'raw_feature_bc_matrix'}

    if not os.path.exists(target_dir):
        return 0

    count = 0
    for root, dirs, files in os.walk(target_dir):
        # 跳过 raw_feature_bc_matrix 目录，保持矩阵文件 .gz 压缩
        if os.path.basename(root) in skip_dirs:
            continue
        for f in files:
            if f.endswith('.gz') and not f.endswith('.tar.gz'):
                gz_path = os.path.join(root, f)
                out_path = gz_path[:-3]  # 去掉 .gz
                
                if os.path.exists(out_path):
                    if delete_after:
                        os.remove(gz_path)
                    continue
                
                try:
                    with gzip.open(gz_path, 'rb') as f_in:
                        with open(out_path, 'wb') as f_out:
                            shutil.copyfileobj(f_in, f_out)
                    if delete_after:
                        os.remove(gz_path)
                    count += 1
                except Exception as e:
                    print(f"    ⚠️ 解压失败 {f}: {e}")
    
    if count > 0:
        print(f"  🔓 额外解压 {count} 个 .gz 文件")
    return count


def process_sample_directory(sample_dir, sample_name):
    """
    处理单个样本目录：扁平化 -> 重命名 spatial -> 解压残留 gz
    """
    print(f"\n📂 处理样本: {sample_name}")
    
    # 1. 扁平化（处理 A2/PP1/NS1 中间层）
    flatten_sample_directory(sample_dir)
    
    # 2. 确保标准子目录存在
    raw_dir = os.path.join(sample_dir, "raw_feature_bc_matrix")
    spatial_dir = os.path.join(sample_dir, "spatial")
    ensure_dir(raw_dir)
    ensure_dir(spatial_dir)
    
    # 3. 将散落在根目录的矩阵文件移动到 raw_feature_bc_matrix/
    moved_raw = 0
    for f in os.listdir(sample_dir):
        fpath = os.path.join(sample_dir, f)
        if not os.path.isfile(fpath):
            continue
        # 矩阵相关文件
        if any(k in f.lower() for k in ['matrix.mtx', 'barcodes.tsv', 'features.tsv', 
                                         'genes.tsv', 'matrix.h5', 'features.csv']):
            dst = os.path.join(raw_dir, f)
            if not os.path.exists(dst):
                shutil.move(fpath, dst)
                moved_raw += 1
    if moved_raw > 0:
        print(f"  ✓ 整理 {moved_raw} 个矩阵文件到 raw_feature_bc_matrix/")
    
    # 4. 将散落在根目录的 spatial 相关文件移动到 spatial/
    moved_spatial = 0
    for f in os.listdir(sample_dir):
        fpath = os.path.join(sample_dir, f)
        if not os.path.isfile(fpath):
            continue
        # 图像、json、csv、annotation、alignment 等
        if any(k in f.lower() for k in ['.png', '.jpg', '.json', '.csv', '.tif', 
                                         '.tiff', '.gz', 'image', 'alignment', 
                                         'scalefactors', 'fiducials', 'detected']):
            # 避免误移动矩阵文件
            if any(k in f.lower() for k in ['matrix.mtx', 'barcodes.tsv', 'features.tsv', 'genes.tsv', 'matrix.h5']):
                continue
            dst = os.path.join(spatial_dir, f)
            if not os.path.exists(dst):
                shutil.move(fpath, dst)
                moved_spatial += 1
    if moved_spatial > 0:
        print(f"  ✓ 整理 {moved_spatial} 个 spatial 文件到 spatial/")
    
    # 5. 重命名 spatial 文件（标准化命名，解压 .gz）
    if os.path.exists(spatial_dir):
        count = rename_spatial_files(spatial_dir, sample_name)
        if count > 0:
            print(f"  ✓ 标准化 {count} 个 spatial 文件")
    
    # 6. 【关键】解压所有残留的 .gz（包括 raw_feature 里的 barcodes.tsv.gz 等）
    extract_all_gz_in_directory(sample_dir, delete_after=True)
    
    # 7. 最终检查 raw_feature_bc_matrix 内容
    if os.path.exists(raw_dir):
        raw_files = os.listdir(raw_dir)
        print(f"  📊 raw_feature_bc_matrix: {len(raw_files)} 个文件")
        for rf in raw_files:
            print(f"     - {rf}")


def create_sample_structure(gsm_prefix, sample_suffix, source_files, source_dir, target_gse_dir):
    """创建样本目录并归类文件（用于平铺文件结构）"""
    sample_name = f"{gsm_prefix}_{sample_suffix}"
    sample_dir = os.path.join(target_gse_dir, sample_name)
    
    ensure_dir(sample_dir)
    
    raw_dir = os.path.join(sample_dir, "raw_feature_bc_matrix")
    spatial_dir = os.path.join(sample_dir, "spatial")
    ensure_dir(raw_dir)
    ensure_dir(spatial_dir)
    
    print(f"\n📦 整理样本: {sample_name} ({len(source_files)} 个文件)")
    
    for f in source_files:
        fpath = os.path.join(source_dir, f)
        if not os.path.isfile(fpath):
            continue
            
        # 判断是否为矩阵文件
        is_matrix = any(k in f.lower() for k in ['matrix.h5', 'matrix.mtx', 'barcodes.tsv', 
                                                    'features.tsv', 'genes.tsv', 'features.csv'])
        try:
            if is_matrix:
                dst = os.path.join(raw_dir, f)
                if not os.path.exists(dst):
                    shutil.move(fpath, dst)
                    print(f"  ✓ 矩阵: {f}")
            else:
                dst = os.path.join(spatial_dir, f)
                if not os.path.exists(dst):
                    shutil.move(fpath, dst)
                    print(f"  ✓ spatial: {f}")
        except Exception as e:
            print(f"  ✗ 移动失败 {f}: {e}")
    
    # 后续处理（扁平化、重命名、解压）
    process_sample_directory(sample_dir, sample_name)
    return sample_dir


def extract_sample_name_from_filename(filename):
    """
    从复杂的文件名中提取标准的 GSM 样本名前缀
    例如: GSM8594561_P2CRC_alignment_file.json.gz -> GSM8594561_P2CRC
    """
    if not filename.startswith('GSM'):
        return None
    
    parts = filename.split('_')
    # 通常格式: GSMxxxxxxx_SampleID_...
    # 取前两部分作为样本名
    if len(parts) >= 2:
        return f"{parts[0]}_{parts[1]}"
    return parts[0]


def is_sample_processed(sample_dir):
    """
    检查样本目录是否已处理完毕（包含 raw_feature_bc_matrix/ 和 spatial/）
    """
    if not os.path.isdir(sample_dir):
        return False
    raw = os.path.join(sample_dir, "raw_feature_bc_matrix")
    spatial = os.path.join(sample_dir, "spatial")
    return (os.path.isdir(raw) and os.listdir(raw) and
            os.path.isdir(spatial) and os.listdir(spatial))


def handle_gse_archive(archive_path, output_base_dir, force=False):
    """
    处理 GSE 总包（如 GSE280318_RAW.tar）
    支持内含二级压缩包的情况
    force=True 时强制覆盖已处理的样本
    """
    print(f"\n{'='*70}")
    print(f"🗃️  处理 GSE 总包: {os.path.basename(archive_path)}")
    print(f"{'='*70}")
    
    gse_id = os.path.basename(archive_path).split('_')[0]
    target_dir = os.path.join(output_base_dir, gse_id)
    temp_dir = os.path.join(output_base_dir, f"{gse_id}_temp")
    
    ensure_dir(target_dir)
    
    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)
    
    try:
        # 1. 解压总包
        ok, _ = extract_archive(archive_path, temp_dir, delete_after=False)
        if not ok:
            return False
        
        files = os.listdir(temp_dir)
        print(f"\n📋 发现 {len(files)} 个项目")
        
        # 2. 检测是否为二级压缩包结构（如 GSMxxx.tar.gz）
        archive_files = [f for f in files if f.endswith(('.tar.gz', '.tar', '.zip', '.rar')) and f.startswith('GSM')]
        
        if archive_files:
            # 情况A: 内含二级压缩包
            print(f"🔍 检测到 {len(archive_files)} 个样本压缩包，进入二级解压模式...")
            
            for arc_file in sorted(archive_files):
                sample_name = arc_file.replace('.tar.gz', '').replace('.tar', '').replace('.zip', '').replace('.rar', '')
                sample_dir = os.path.join(target_dir, sample_name)
                arc_path = os.path.join(temp_dir, arc_file)

                # 检查是否已处理
                if is_sample_processed(sample_dir):
                    if force:
                        print(f"\n📦 样本 '{sample_name}' 已存在，强制覆盖...")
                        shutil.rmtree(sample_dir)
                    else:
                        print(f"\n⏭️  样本 '{sample_name}' 已处理，跳过（使用 --force 强制覆盖）")
                        continue

                print(f"\n📦 处理样本压缩包: {arc_file}")
                
                # 解压二级压缩包
                if extract_archive(arc_path, sample_dir, delete_after=False)[0]:
                    # 关键：先扁平化，再整理
                    flatten_sample_directory(sample_dir)
                    
                    # 创建子目录并移动文件
                    raw_dir = os.path.join(sample_dir, "raw_feature_bc_matrix")
                    spatial_dir = os.path.join(sample_dir, "spatial")
                    ensure_dir(raw_dir)
                    ensure_dir(spatial_dir)
                    
                    # 移动矩阵文件
                    for file in os.listdir(sample_dir):
                        fpath = os.path.join(sample_dir, file)
                        if not os.path.isfile(fpath):
                            continue
                        if any(k in file.lower() for k in ['matrix.h5', 'matrix.mtx', 'barcodes.tsv', 
                                                            'features.tsv', 'genes.tsv']):
                            dst = os.path.join(raw_dir, file)
                            if not os.path.exists(dst):
                                shutil.move(fpath, dst)
                    
                    # 移动其他文件到 spatial
                    for file in os.listdir(sample_dir):
                        fpath = os.path.join(sample_dir, file)
                        if not os.path.isfile(fpath):
                            continue
                        if file.endswith(('.tar.gz', '.tar', '.zip', '.rar')):
                            continue
                        dst = os.path.join(spatial_dir, file)
                        if not os.path.exists(dst):
                            shutil.move(fpath, dst)
                    
                    # 最终处理：重命名、解压 gz
                    process_sample_directory(sample_dir, sample_name)
                else:
                    print(f"  ✗ 解压失败，跳过")
        
        else:
            # 情况B: 平铺文件结构
            file_list = [f for f in files if os.path.isfile(os.path.join(temp_dir, f))]
            print(f"📋 检测到平铺文件结构，共 {len(file_list)} 个文件")
            
            groups = {}
            for f in file_list:
                if not f.startswith('GSM'):
                    continue
                parts = f.split('_')
                gsm = parts[0]
                suffix = extract_sample_suffix(f, gsm)
                if not suffix:
                    continue
                if gsm not in groups:
                    groups[gsm] = {}
                if suffix not in groups[gsm]:
                    groups[gsm][suffix] = []
                groups[gsm][suffix].append(f)
            
            for gsm in sorted(groups.keys()):
                for suffix in sorted(groups[gsm].keys()):
                    create_sample_structure(gsm, suffix, groups[gsm][suffix], temp_dir, target_dir)
        
        print(f"\n{'='*70}")
        print(f"✅ 完成！输出到: {target_dir}")
        print(f"{'='*70}")
        return True
        
    finally:
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


def handle_gse_directory_with_archives(gse_dir, output_base_dir, force=False):
    """
    处理含二级压缩包的 GSE 目录（已解压的总包，或手动下载的目录）
    如 Dataset/GSE280318/ 内含 GSMxxx_A1.tar.gz
    force=True 时强制覆盖已处理的样本
    """
    gse_name = os.path.basename(gse_dir)
    print(f"\n{'='*70}")
    print(f"🗂️  处理 GSE 目录: {gse_name}")
    print(f"{'='*70}")
    
    if not os.path.exists(gse_dir):
        print(f"✗ 目录不存在: {gse_dir}")
        return False
    
    processed = 0
    
    # 【第一步】处理所有的 .tar.gz / .zip 大压缩包和已有的 GSM 目录
    for item in sorted(os.listdir(gse_dir)):
        item_path = os.path.join(gse_dir, item)
        
        # 1. 处理大压缩包
        if os.path.isfile(item_path) and item.startswith('GSM') and item.endswith(('.tar.gz', '.tar', '.zip', '.rar')):
            sample_name = item.replace('.tar.gz', '').replace('.tar', '').replace('.zip', '').replace('.rar', '')
            sample_dir = os.path.join(gse_dir, sample_name)

            if is_sample_processed(sample_dir):
                if force:
                    print(f"\n[样本 {sample_name}] 已处理，强制重新处理...")
                    shutil.rmtree(sample_dir)
                else:
                    print(f"\n[样本 {sample_name}] 已处理，跳过（使用 --force 强制覆盖）")
                    continue

            if os.path.exists(sample_dir) and os.listdir(sample_dir):
                print(f"\n[样本 {sample_name}] 已存在且非空，跳过解压")
                process_sample_directory(sample_dir, sample_name)
            else:
                print(f"\n[样本 {sample_name}] 正在解压主压缩包...")
                if extract_archive(item_path, sample_dir, delete_after=True)[0]:
                    process_sample_directory(sample_dir, sample_name)
                    processed += 1

        # 2. 处理已存在的标准 GSM 目录
        elif os.path.isdir(item_path) and item.startswith('GSM') and not item.endswith('.gz'):
            if is_sample_processed(item_path):
                if force:
                    print(f"\n[样本 {item}] 已处理，强制重新处理...")
                else:
                    print(f"\n[样本 {item}] 已处理，跳过（使用 --force 强制覆盖）")
                    continue
            process_sample_directory(item_path, item)
            processed += 1

    # 【第二步】强力修复：扫描所有残留的单独 .gz 文件并归类解压
    print(f"\n[第二阶段] 扫描并处理残留的单独 .gz 文件...")
    all_items = os.listdir(gse_dir)
    
    for item in all_items:
        item_path = os.path.join(gse_dir, item)
        
        # 只处理以 GSM 开头且以 .gz 结尾的文件（非 tar.gz）
        if item.startswith('GSM') and item.endswith('.gz') and not item.endswith('.tar.gz') and os.path.isfile(item_path):
            print(f"  📦 发现单独压缩文件: {item}")
            
            sample_prefix = extract_sample_name_from_filename(item)
            if not sample_prefix:
                print(f"    ✗ 无法解析样本名，跳过")
                continue
            
            target_sample_dir = os.path.join(gse_dir, sample_prefix)
            target_spatial_dir = os.path.join(target_sample_dir, "spatial")
            ensure_dir(target_spatial_dir)
            
            target_filename = item[:-3]  # 去掉 .gz
            target_filepath = os.path.join(target_spatial_dir, target_filename)
            
            if os.path.exists(target_filepath):
                print(f"    ⏭️ 目标文件已存在: {target_filename}")
                os.remove(item_path)
                continue
                
            try:
                print(f"    🚀 正在解压到: {target_spatial_dir}")
                with gzip.open(item_path, 'rb') as f_in:
                    with open(target_filepath, 'wb') as f_out:
                        shutil.copyfileobj(f_in, f_out)
                print(f"    ✓ 成功: {item} -> {target_filename}")
                os.remove(item_path)
                
            except Exception as e:
                print(f"    ✗ 解压失败 {item}: {e}")

        # 3. 清理之前跑错生成的“伪文件夹”
        elif item.startswith('GSM') and item.endswith('.gz') and os.path.isdir(item_path):
            print(f"  🗑️ 发现错误的伪目录: {item}")
            wrong_spatial = os.path.join(item_path, "spatial")
            if os.path.exists(wrong_spatial):
                sample_prefix = extract_sample_name_from_filename(item)
                if sample_prefix:
                    correct_spatial = os.path.join(gse_dir, sample_prefix, "spatial")
                    ensure_dir(correct_spatial)
                    for f in os.listdir(wrong_spatial):
                        src = os.path.join(wrong_spatial, f)
                        dst = os.path.join(correct_spatial, f)
                        if not os.path.exists(dst):
                            shutil.move(src, dst)
                            print(f"    ✅ 抢救文件: {f}")
            shutil.rmtree(item_path)
            print(f"    🗑️ 已删除错误目录: {item}")

    print(f"\n✅ 完成！处理了 {processed} 个样本")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="File_organization.py — 整理 GEO 空间转录组原始数据")
    parser.add_argument("--force", "-f", action="store_true",
                        help="强制覆盖已处理的样本目录")
    cli_args = parser.parse_args()

    try:
        # 基于项目根目录 (ROOT) 解析路径，不依赖 os.getcwd()
        input_path = os.path.normpath(os.path.join(ROOT, data_root))
        output_dir = os.path.normpath(os.path.join(ROOT, processed_data_dir))

        print(f"🔧 项目根目录: {ROOT}")
        print(f"📥 输入: {input_path}")
        print(f"📤 输出根目录: {output_dir}")
        if cli_args.force:
            print(f"⚠️  --force: 将覆盖已处理的样本")

        if not os.path.exists(input_path):
            print(f"✗ 路径不存在: {input_path}")
            # 列出父目录中的实际文件，帮助诊断文件名不匹配
            parent_dir = os.path.dirname(input_path)
            if os.path.isdir(parent_dir):
                actual = os.listdir(parent_dir)
                basename = os.path.basename(input_path)
                print(f"  💡 目录 '{parent_dir}' 内实际有 {len(actual)} 个文件/文件夹:")
                # 优先显示文件名匹配的
                prefix = os.path.splitext(basename)[0][:6]  # GSE ID 前6位
                matches = [f for f in actual if prefix.lower() in f.lower()]
                if matches:
                    print(f"  🔍 匹配 '{prefix}' 的: {matches}")
                print(f"  📂 全部: {actual}")
            exit(1)

        # 自动判断模式
        if os.path.isfile(input_path) and input_path.endswith(('.tar', '.tar.gz', '.zip', '.rar')):
            # 模式A: 总包（如 GSE280318_RAW.tar）
            handle_gse_archive(input_path, output_dir, force=cli_args.force)

        elif os.path.isdir(input_path):
            # 模式B: 目录（检查是否含子压缩包，如 GSE280318/）
            handle_gse_directory_with_archives(input_path, output_dir, force=cli_args.force)

        else:
            print(f"✗ 不支持的文件类型: {input_path}")

    except Exception as e:
        print(f"\n💥 程序异常: {e}")
        import traceback
        traceback.print_exc()