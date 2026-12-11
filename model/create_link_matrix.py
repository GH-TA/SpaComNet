import numpy as np
import scipy.sparse as sp
import pandas as pd
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

def GRAN(tf_target_file, count, L_R_file):
    """
    构造基因调控细胞间激活网络
    :param tf_target_file: 从TFTG数据库中下载的文献证实的转录因子-靶基因调控关系数据
    :param count: 基因表达矩阵
    :param L_R_file: 从CellTalkDB中收集的配体受体相互作用数据
    :return: 含有基因调控和配体受体相互作用的基因调控细胞间激活网络
    """
    count_gene_name = list(count.columns)
    GRAN_matrix = pd.DataFrame(0, columns=count_gene_name, index=count_gene_name)
    
    # 优化配体-受体对处理 - 直接处理而不需要创建完整基因对列表
    lr_pair = set(L_R_file["lr_pair"])  # 使用set提高查找效率
    
    # 直接遍历配体受体文件，避免创建所有基因对组合
    for _, row in L_R_file.iterrows():
        lr = row["lr_pair"]
        if "_" in str(lr):
            g1, g2 = str(lr).split("_", 1)  # 只分割一次，避免多重下划线问题
            if g1 in count_gene_name and g2 in count_gene_name:
                GRAN_matrix.loc[g1, g2] = GRAN_matrix.loc[g2, g1] = 1
    
    # 优化转录因子-靶基因处理
    tf_target_filtered = tf_target_file[
        (tf_target_file["TF"].isin(count_gene_name)) & 
        (tf_target_file["gene"].isin(count_gene_name))
    ]
    
    # 批量设置TF-target关系
    for _, row in tqdm(tf_target_filtered.iterrows(), 
                      total=len(tf_target_filtered), 
                      desc="Setting TF-target relations"):
        tf, gene = row["TF"], row["gene"]
        GRAN_matrix.loc[tf, gene] = GRAN_matrix.loc[gene, tf] = 1
        # print(f'tf：{tf}和gene：{gene}是调控关系')  # 注释掉减少输出
    
    return GRAN_matrix
def compute_distance(coordinate_path,platform):
    """
    根据坐标信息，计算每个spot之间的距离
    Args:
        coordinate_path: 坐标路径
        platform: 平台

    Returns: 返回spot与spot之间的距离矩阵

    """
    # 使用欧氏距离计算spot之间的距离
    if platform == "10X":
        if coordinate_path.endswith('.tsv'):
            coordinate = pd.read_csv(coordinate_path, sep="\t")
        elif coordinate_path.endswith('.csv'):
            coordinate = pd.read_csv(coordinate_path, sep=",")
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        # 标准化列名
        coordinate.columns = [c.lower().strip() for c in coordinate.columns]
        # 映射列名：处理有无表头、不同命名的情况
        col_map = {}
        for c in coordinate.columns:
            if c in ('barcode',):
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
        coordinate.rename(columns=col_map, inplace=True)
        # 过滤 in_tissue=1
        if 'in_tissue' in coordinate.columns:
            coordinate = coordinate[coordinate['in_tissue'] == 1]
        vector_X = np.array(coordinate['imagecol'])
        vector_Y = np.array(coordinate['imagerow'])
    elif platform == "HDST":
        if coordinate_path.endswith('.tsv'):
            coordinate = pd.read_csv(coordinate_path, sep="\t",index_col=0)
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
        elif coordinate_path.endswith('.csv'):
            coordinate = pd.read_csv(coordinate_path, sep=",",index_col=0)
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        coordinate.columns = ['segment_px_x','segment_px_y']
        vector_X = np.array(coordinate['segment_px_x'])
        vector_Y = np.array(coordinate['segment_px_y'])
    elif platform == "MERFISH":
        if coordinate_path.endswith('.tsv'):
            coordinate = pd.read_csv(coordinate_path, sep="\t")
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
        elif coordinate_path.endswith('.csv'):
            coordinate = pd.read_csv(coordinate_path, sep=",")
            coordinate = coordinate.loc[:, ~coordinate.columns.str.contains("Unname")]
        else:
            raise ValueError("Unsupported file format. Only .tsv and .csv files are supported.")
        vector_X = np.array(coordinate['X'])
        vector_Y = np.array(coordinate['Y'])
    dimensionality = len(vector_X)
    matrix = np.zeros((dimensionality, dimensionality))
    for i in range(dimensionality):
        target = np.array([vector_X[i], vector_Y[i]])
        for j in range(dimensionality):
            if j > i:
                other = np.array([vector_X[j], vector_Y[j]])
                distance = np.sqrt(np.sum(np.square(target - other)))
                matrix[i][j] = matrix[j][i] = distance
    return matrix


# ... existing code ...
def genarate_adj_matrix(coordinate_path,platform):
    """
    根据计算的spot间的距离，构造通讯网络，选择每个spot最近的五个相邻点
    Args:
        coordinate_path: 坐标路径
        platform: 平台

    Returns: 构建的网络

    """
    # 计算距离矩阵
    spot_distance = compute_distance(coordinate_path,platform)
    # 选择最小的五个距离
    min_distances = []
    for i in range(len(spot_distance)):
        # 移除距离为0的元素（自己到自己），并选择最近的5个邻居
        distances_with_indices = [(val, idx) for idx, val in enumerate(spot_distance[i]) if val != 0]
        distances_with_indices.sort()
        min_distance_idx = distances_with_indices[:5]  # 选择最近的5个
        min_distances.append(min_distance_idx)

    # 生成邻接矩阵
    dimensionality = len(spot_distance)
    adj_matrix = np.zeros((dimensionality, dimensionality), dtype=int)
    for i, row in enumerate(min_distances):
        for _, c in row:
            adj_matrix[i][c] = 1
            adj_matrix[c][i] = 1  # 确保对称性
    return adj_matrix



def sparse_to_tuple(sparse_mx):
    """
    将一个稀疏矩阵转换为(coords,values,shape)三元组，这个三元组可以用于创建Pytorch的稀疏张量
    Args:
        sparse_mx: 输入的稀疏矩阵，格式可以是任何Scipy支持的稀疏矩阵格式

    Returns: tuple三元组
        - coords: 稀疏矩阵中非零元素的坐标，形状为 (num_nonzero, 2)。
        - values: 稀疏矩阵中非零元素的值，形状为 (num_nonzero,)。
        - shape: 稀疏矩阵的形状 (rows, cols)，即矩阵的大小。

    """
    if not sp.isspmatrix_coo(sparse_mx):
        sparse_mx = sparse_mx.tocoo()
    coords = np.vstack((sparse_mx.row,sparse_mx.col)).transpose()
    values = sparse_mx.data
    shape = sparse_mx.shape
    return coords, values, shape

def preprocess_graph(adj):
    """
    对输入的邻接矩阵进行预处理，生成归一化的邻接矩阵并将其转换为三元组格式。
    该函数通常用于图神经网络中，以提高图卷积的稳定性和性能。
    Args:
        adj:输入的邻接矩阵，可以是稀疏矩阵或普通的二维数组

    Returns:返回归一化后的稀疏邻接矩阵的三元组表示 (coords, values, shape)。
        - coords: 非零元素的坐标，形状为 (num_nonzero, 2)。
        - values: 非零元素的值，形状为 (num_nonzero,)。
        - shape: 邻接矩阵的形状 (rows, cols)。

    """
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum,-0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_to_tuple(adj_normalized)

def mask_test_edges(adj):
    """
    将图的边缘划分为训练集、验证集和测试集，并生成对应的假负边集（不存在的边）。
    此函数会移除对角元素（自环），随机划分 10% 的正样本为验证集，10% 的正样本为测试集，
    剩余的正样本用于训练，同时生成与正样本数量相同的假负样本。
    Args:
        adj:输入的邻接矩阵（稀疏矩阵格式）。

    Returns:
        tuple: 返回 (adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false)
        - adj_train: 用于训练的邻接矩阵（不包含验证集和测试集的边）。
        - train_edges: 训练集中的边（正样本）。
        - val_edges: 验证集中的边（正样本）。
        - val_edges_false: 验证集中的假负边（负样本）。
        - test_edges: 测试集中的边（正样本）。
        - test_edges_false: 测试集中的假负边（负样本）。

    """
    # Function to build test set with 10% positive links
    # NOTE：Splits are randomized and results might slightly deviate from reported numbers in the paper.
    # TODO: Clean up.
    # Remove diagonal elements
     # Remove diagonal elements
    adj = adj - sp.dia_matrix((adj.diagonal()[np.newaxis,:],[0]),shape=adj.shape)
    adj.eliminate_zeros()
    # Check that diag is zero:
    assert np.diag(adj.todense()).sum() == 0

    adj_triu = sp.triu(adj)
    adj_tuple = sparse_to_tuple(adj_triu)
    edges = adj_tuple[0]
    edges_all = sparse_to_tuple(adj)[0]
    num_test = int(np.floor(edges.shape[0] / 10.))
    num_val = int(np.floor(edges.shape[0] / 10.))

    all_edge_idx = list(range(edges.shape[0]))
    np.random.shuffle(all_edge_idx)
    val_edge_idx = all_edge_idx[:num_val]
    test_edge_idx = all_edge_idx[num_val:(num_val + num_test)]
    test_edges = edges[test_edge_idx]
    val_edges = edges[val_edge_idx]
    train_edges = np.delete(edges,np.hstack([test_edge_idx,val_edge_idx]),axis=0)

    # 使用set进行高效去重
   # 将所有正边转换为标准化的set表示 (无向图)
    all_edges_set = set()
    for edge in edges_all:
        i, j = edge
        all_edges_set.add((min(i, j), max(i, j)))
    
    # 验证集负采样
    val_edges_false = set()
    while len(val_edges_false) < len(val_edges):
        idx_i = np.random.randint(0, adj.shape[0])
        idx_j = np.random.randint(0, adj.shape[0])
        if idx_i == idx_j:
            continue
        edge = (min(idx_i, idx_j), max(idx_i, idx_j))
        if edge in all_edges_set:
            continue
        val_edges_false.add(edge)
    
    # 验证负样本
    assert not any(edge in all_edges_set for edge in val_edges_false), "验证集负样本与正样本有交集"
    
    # 将验证集负边加入排除集合
    for edge in val_edges_false:
        all_edges_set.add(edge)
    
    # 测试集负采样
    test_edges_false = set()
    while len(test_edges_false) < len(test_edges):
        idx_i = np.random.randint(0, adj.shape[0])
        idx_j = np.random.randint(0, adj.shape[0])
        if idx_i == idx_j:
            continue
        edge = (min(idx_i, idx_j), max(idx_i, idx_j))
        if edge in all_edges_set:
            continue
        test_edges_false.add(edge)
    
    # 验证测试集负样本
    assert not any(edge in all_edges_set for edge in test_edges_false), "测试集负样本与正样本或验证集负样本有交集"
    
    # 转换回列表格式
    val_edges_false = [list(edge) for edge in val_edges_false]
    test_edges_false = [list(edge) for edge in test_edges_false]

    # ✅ 用 set 检查替换 ismember 断言
    train_edges_set = {(min(e[0], e[1]), max(e[0], e[1])) for e in train_edges}
    val_edges_set = {(min(e[0], e[1]), max(e[0], e[1])) for e in val_edges}
    test_edges_set = {(min(e[0], e[1]), max(e[0], e[1])) for e in test_edges}
    
    assert not (val_edges_set & train_edges_set), "验证集与训练集有交集"
    assert not (test_edges_set & train_edges_set), "测试集与训练集有交集"
    assert not (val_edges_set & test_edges_set), "验证集与测试集有交集"

    data = np.ones(train_edges.shape[0])

    # Re-build adj matrix
    adj_train = sp.csr_matrix((data, (train_edges[:, 0], train_edges[:, 1])), shape=adj.shape)
    adj_train = adj_train + adj_train.T
    # NOTE: these edge lists only contain single direction of edge!
    return adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false

def write_csv_matrix(matrix, filename, ifindex=False, ifheader=True, rownames=None, colnames=None, transpose=False):
    """
    将给定的矩阵保存为 CSV 文件，并可以选择是否保留行名、列名，以及是否转置矩阵。
    Args:
        matrix: 要保存的矩阵或二维数组。
        filename: 输出 CSV 文件的文件名，不需要扩展名 .csv，会自动添加。
        ifindex: 是否在 CSV 文件中包含行索引（默认 False，不包含索引）。
        ifheader: 是否在 CSV 文件中包含列名（默认 True，包含列名）。
        rownames: 行名列表，如果没有则默认为 None。
        colnames: 列名列表，如果没有则默认为 None。
        transpose: 是否在保存前对矩阵进行转置（默认 False，不转置）。

    Returns:函数不会返回任何值，只会将矩阵保存为 CSV 文件。
    """
    if transpose:
        matrix = matrix.T
        rownames, colnames = colnames, rownames
        ifindex, ifheader = ifheader, ifindex

    pd.DataFrame(matrix, index=rownames, columns=colnames).to_csv(filename+'.csv', index=ifindex, header=ifheader)


def GRAN_split(tf_target_file, count, L_R_file):
    """Split GRAN into separate L-R and TF-target component matrices.

    Returns:
        A_LR: sparse CSR matrix [G, G] — L-R interaction edges only
        A_TF: sparse CSR matrix [G, G] — TF→target regulation edges only
    """
    gene_names = list(count.columns)
    G = len(gene_names)
    gene_index = {g: i for i, g in enumerate(gene_names)}

    A_LR = sp.lil_matrix((G, G), dtype=np.float32)
    A_TF = sp.lil_matrix((G, G), dtype=np.float32)

    # L-R pairs
    for _, row in L_R_file.iterrows():
        lr = row.get("lr_pair", "")
        if "_" in str(lr):
            parts = str(lr).split("_", 1)
            g1, g2 = parts[0], parts[1]
            if g1 in gene_index and g2 in gene_index:
                i, j = gene_index[g1], gene_index[g2]
                A_LR[i, j] = A_LR[j, i] = 1.0

    # TF→target
    for _, row in tf_target_file.iterrows():
        tf = str(row.get("TF", ""))
        target = str(row.get("gene", ""))
        if tf in gene_index and target in gene_index:
            i, j = gene_index[tf], gene_index[target]
            A_TF[i, j] = A_TF[j, i] = 1.0

    A_LR = A_LR.tocsr()
    A_TF = A_TF.tocsr()
    A_LR.setdiag(0)
    A_TF.setdiag(0)
    A_LR.eliminate_zeros()
    A_TF.eliminate_zeros()
    return A_LR, A_TF


def build_coexpression_grn(expression, top_k=10, chunk_size=500):
    """Build gene co-expression network from raw expression matrix via chunked Pearson correlation.

    Strategy:
      expression [N, G_raw] → StandardScaler → chunked Pearson corr [G_raw, G_raw]
      → per-row top-k (largest absolute correlation) → symmetric CSR
      → symmetric normalization D^{-1/2} A D^{-1/2} + self-loops

    Args:
        expression: [N, G_raw] numpy array (raw gene counts)
        top_k: number of top correlation edges per gene (default 10)
        chunk_size: chunk size for memory-friendly correlation (default 500)

    Returns:
        grn_norm: sparse CSR [G_raw, G_raw] normalized + self-loops
        grn_raw:  sparse CSR [G_raw, G_raw] unnormalized (optional, for debugging)
    """
    from sklearn.preprocessing import StandardScaler
    G_raw = expression.shape[1]
    n_chunks = int(np.ceil(G_raw / chunk_size))

    print(f"    共表达 GRN 构建: {G_raw} 基因, {n_chunks} chunks (chunk_size={chunk_size})...")

    # Standardize columns (genes)
    expr_std = StandardScaler().fit_transform(expression)  # [N, G_raw]

    # Chunked Pearson: compute corr in blocks to stay memory-friendly
    grn_lil = sp.lil_matrix((G_raw, G_raw), dtype=np.float32)

    for i_chunk in range(n_chunks):
        i_start = i_chunk * chunk_size
        i_end = min(i_start + chunk_size, G_raw)
        Xi = expr_std[:, i_start:i_end]  # [N, chunk_i]

        for j_chunk in range(i_chunk, n_chunks):
            j_start = j_chunk * chunk_size
            j_end = min(j_start + chunk_size, G_raw)
            Xj = expr_std[:, j_start:j_end]  # [N, chunk_j]

            # Pearson corr = dot product of standardized columns / (N-1)
            corr_block = (Xi.T @ Xj) / (expression.shape[0] - 1)  # [chunk_i, chunk_j]
            corr_block = np.asarray(corr_block, dtype=np.float32)

            # Fill LIL
            if i_chunk == j_chunk:
                # Diagonal block: keep upper triangle only (excl. diagonal)
                rows, cols = np.triu_indices(corr_block.shape[0], k=1)
                for r, c in zip(rows, cols):
                    val = corr_block[r, c]
                    if abs(val) > 1e-6:
                        gr = i_start + r
                        gc = j_start + c
                        grn_lil[gr, gc] = val
                        grn_lil[gc, gr] = val
            else:
                # Off-diagonal block: full
                for r in range(corr_block.shape[0]):
                    for c in range(corr_block.shape[1]):
                        val = corr_block[r, c]
                        if abs(val) > 1e-6:
                            gr = i_start + r
                            gc = j_start + c
                            grn_lil[gr, gc] = val
                            grn_lil[gc, gr] = val

        if (i_chunk + 1) % 10 == 0 or i_chunk == n_chunks - 1:
            nnz_now = grn_lil.nnz
            print(f"      块 {i_chunk+1}/{n_chunks}, 累计非零元: {nnz_now}")

    # Per-row top-k: keep only the k largest absolute correlations per gene
    grn_csr = grn_lil.tocsr()
    grn_topk = sp.lil_matrix((G_raw, G_raw), dtype=np.float32)
    for g in range(G_raw):
        row_start = grn_csr.indptr[g]
        row_end = grn_csr.indptr[g + 1]
        if row_end - row_start <= top_k:
            for idx in range(row_start, row_end):
                col = grn_csr.indices[idx]
                val = grn_csr.data[idx]
                grn_topk[g, col] = val
        else:
            # Get indices of top-k by absolute value
            row_data = grn_csr.data[row_start:row_end]
            row_cols = grn_csr.indices[row_start:row_end]
            abs_vals = np.abs(row_data)
            top_indices = np.argpartition(abs_vals, -top_k)[-top_k:]
            for idx in top_indices:
                grn_topk[g, row_cols[idx]] = row_data[idx]

    grn_topk = grn_topk.tocsr()
    grn_raw = grn_topk.copy()

    # Symmetric normalization: D^{-1/2} A D^{-1/2}
    grn_sym = grn_topk + sp.eye(G_raw, dtype=np.float32)  # add self-loops
    degrees = np.array(grn_sym.sum(axis=1)).flatten()
    deg_inv_sqrt = np.where(degrees > 0, 1.0 / np.sqrt(degrees), 0.0)
    D_inv_sqrt = sp.diags(deg_inv_sqrt, dtype=np.float32)
    grn_norm = D_inv_sqrt @ grn_sym @ D_inv_sqrt
    grn_norm = grn_norm.tocsr()

    avg_degree = grn_topk.nnz / G_raw
    print(f"    共表达 GRN: {grn_topk.nnz} 边, 平均度 {avg_degree:.1f}, "
          f"密度 {grn_topk.nnz/(G_raw*G_raw):.6f}")

    return grn_norm, grn_raw


def shuffle_edges_preserve_degree(adj, rng, n_swaps=None):
    """度数保持的边随机重连 (Maslov-Sneppen double-edge swap)。

    随机重连边, 精确保留每个节点的度数不变。用于 GRN 先验的 null 对照:
    破坏「具体边的 identity」(谁连谁), 但保留度分布。

    Args:
        adj: scipy sparse (对称无向图, 假设上三角 = 下三角)。
        rng: np.random.RandomState。
        n_swaps: 交换尝试次数 (默认 10×边数, 足够充分打乱)。

    Returns:
        new_adj: scipy CSR, 度数序列与输入完全一致, 边 identity 随机化。
    """
    adj = adj.tocoo()
    rows, cols = adj.row, adj.col
    mask = rows < cols
    edges = list(zip(rows[mask].tolist(), cols[mask].tolist()))
    n_edges = len(edges)
    if n_swaps is None:
        n_swaps = 10 * n_edges
    if n_edges < 2:
        return sp.csr_matrix(adj)

    edge_set = set(edges)
    G = adj.shape[0]

    for _ in range(n_swaps):
        i1, i2 = rng.randint(0, n_edges, 2)
        if i1 == i2:
            continue
        a, b = edges[i1]
        c, d = edges[i2]
        # 两种重连方向: (a,c)+(b,d) 或 (a,d)+(b,c)
        for e1, e2 in (((a, c), (b, d)), ((a, d), (b, c))):
            e1 = (min(e1), max(e1))
            e2 = (min(e2), max(e2))
            if e1[0] == e1[1] or e2[0] == e2[1]:
                continue  # 自环
            if e1 in edge_set or e2 in edge_set:
                continue  # 重边
            edge_set.discard((a, b))
            edge_set.discard((c, d))
            edge_set.add(e1)
            edge_set.add(e2)
            edges[i1] = e1
            edges[i2] = e2
            break

    new_rows = [e[0] for e in edges] + [e[1] for e in edges]
    new_cols = [e[1] for e in edges] + [e[0] for e in edges]
    data = np.ones(len(new_rows), dtype=np.float32)
    return sp.csr_matrix((data, (new_rows, new_cols)), shape=(G, G))


def drop_edges_random(adj, fraction, rng):
    """随机删除 fraction 比例的边 (度数会变, 用于「需要多少 GRN 边」的剂量响应消融)。

    Args:
        adj: scipy sparse (对称无向图)。
        fraction: 删除比例 ∈ (0,1), 如 0.1 = 删 10%。
        rng: np.random.RandomState。

    Returns:
        new_adj: CSR, 边数 = 原边数 × (1-fraction)。
    """
    coo = adj.tocoo()
    mask = coo.row < coo.col
    rows = coo.row[mask]
    cols = coo.col[mask]
    n_edges = len(rows)
    if n_edges == 0:
        # 空图 (如 mouse 样本 + human 数据库 → 0 条 GRN 边): 无边可删, 直接返回空图
        return sp.csr_matrix(adj.shape, dtype=np.float32)
    n_keep = int(n_edges * (1.0 - fraction))
    n_keep = max(1, min(n_keep, n_edges))
    keep_idx = rng.choice(n_edges, n_keep, replace=False)
    keep_rows = rows[keep_idx]
    keep_cols = cols[keep_idx]
    new_rows = np.concatenate([keep_rows, keep_cols])
    new_cols = np.concatenate([keep_cols, keep_rows])
    data = np.ones(len(new_rows), dtype=np.float32)
    return sp.csr_matrix((data, (new_rows, new_cols)), shape=adj.shape)
