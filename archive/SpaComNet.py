# import os.path
# import time
# import psutil
# import pandas as pd
# import torch.nn.functional as F
# from model import args
# from model.models import SpaComNet
# import torch
# import torch.optim as optim
# from scipy.sparse import csr_matrix
# from model.create_link_matrix import *
# from model.metrics import *
# import warnings
# import os
# import numpy as np

# warnings.filterwarnings("ignore")

# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

# def load_processed_data():
#     """
#     加载 process_data.py 生成的数据文件
#     """
#     print("加载预处理数据...")
    
#     # 加载表达矩阵
#     count = pd.read_csv(args.count_path, sep="\t", index_col=0)
#     cell_feature = np.array(count)
    
#     # 加载 GRN 矩阵
#     grn_path = os.path.join(args.data_root, "spatial", f"{os.path.basename(os.path.dirname(args.data_root))}_GRAN_matrix.csv")
#     GRAN_matrix = pd.read_csv(grn_path, index_col=0)
    
#     # 加载图像特征
#     image_feature_path = os.path.join(args.data_root, "spatial", "image_feature.csv")
#     image_feature = pd.read_csv(image_feature_path, index_col=0)
#     image_matrix = np.array(image_feature)
    
#     # 加载邻接矩阵
#     adj_path = os.path.join(args.data_root, "spatial", "adjacency_matrix.csv")
#     cell_adj = pd.read_csv(adj_path)
    
#     print("数据加载完成!")
#     return cell_feature, GRAN_matrix, image_matrix, cell_adj

# def contrastive_loss(Z, edges, edges_false, temperature=0.1, num_neg_per_pos=2):
#     """
#     对比损失函数实现（InfoNCE变体）
    
#     参数:
#     Z: 细胞嵌入表示 [N, D]
#     edges: 正样本对 [E+, 2]
#     edges_false: 负样本对 [E-, 2]
#     temperature: 温度参数，控制分布平滑度
#     num_neg_per_pos: 每个正样本使用的负样本数量
#     """
#     # 归一化嵌入向量
#     Z = F.normalize(Z, p=2, dim=1)
    
#     # 采样负样本（避免内存爆炸）
#     num_neg = min(len(edges_false), num_neg_per_pos * len(edges))
#     neg_indices = torch.randperm(len(edges_false))[:num_neg]
#     sampled_neg_edges = edges_false[neg_indices]
    
#     # 计算正样本对相似度
#     pos_sim = torch.sum(Z[edges[:, 0]] * Z[edges[:, 1]], dim=1) / temperature
    
#     # 计算负样本对相似度
#     neg_sim = torch.sum(Z[sampled_neg_edges[:, 0]] * Z[sampled_neg_edges[:, 1]], dim=1) / temperature
    
#     # 构建对比学习目标
#     pos_logits = torch.exp(pos_sim)
#     neg_logits = torch.exp(neg_sim).view(len(edges), -1).sum(dim=1)
    
#     loss = -torch.log(pos_logits / (pos_logits + neg_logits))
#     return loss.mean()

# def trian():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
#     # 安全打印设备信息
#     print(f"✅ 使用设备: {device}")
#     if device.type == 'cuda':
#         print(f"   GPU型号: {torch.cuda.get_device_name(0)}")
#         total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
#         reserved_memory = torch.cuda.memory_reserved(0) / 1024**3
#         allocated_memory = torch.cuda.memory_allocated(0) / 1024**3
#         free_memory = total_memory - allocated_memory
#         print(f"   显存: {total_memory:.2f} GB (已分配: {allocated_memory:.2f} GB, 可用: {free_memory:.2f} GB)")

#     # 加载预处理数据
#     cell_feature_np, GRAN_matrix_df, image_matrix_np, cell_adj_df = load_processed_data()
    
#     # 转换为 PyTorch 张量
#     cell_feature = torch.tensor(cell_feature_np).to(torch.float32).to(device)
#     image_matrix = torch.tensor(image_matrix_np).to(torch.float32).to(device)
#     cell_adj = cell_adj_df.values
#     cell_adj = pd.DataFrame(cell_adj)

#     print(f"邻接矩阵大小: {cell_adj.shape}")
#     print(f"邻接矩阵中连接数: {cell_adj.sum().sum()}")
#     print(f"邻接矩阵密度: {cell_adj.sum().sum() / (cell_adj.shape[0] * cell_adj.shape[1])}")

#     adj_matrix = cell_adj
#     adj = csr_matrix(adj_matrix)

#     adj_orig = adj
#     adj_orig = adj_orig.astype(int)
#     adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
#     adj_orig.eliminate_zeros()
#     adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false = mask_test_edges(adj)
#     adj = adj_train

#     print(f"训练集邻接矩阵中连接数: {adj.sum()}")
#     print(f"训练集邻接矩阵密度: {adj.sum() / (adj.shape[0] * adj.shape[1])}")

#     adj_norm = preprocess_graph(adj)
#     GRAN_matrix_processed = preprocess_graph(GRAN_matrix_df)

#     pos_weight = float(adj.shape[0] * adj.shape[0] - adj.sum()) / adj.sum()

#     adj_label = adj_train + sp.eye(adj_train.shape[0])
#     adj_label = sparse_to_tuple(adj_label)

#     adj_norm = torch.sparse.FloatTensor(torch.LongTensor(adj_norm[0].T),
#                                         torch.FloatTensor(adj_norm[1]),
#                                         torch.Size(adj_norm[2])).to(device)

#     adj_label = torch.sparse.FloatTensor(torch.LongTensor(adj_label[0].T),
#                                          torch.FloatTensor(adj_label[1]),
#                                          torch.Size(adj_label[2])).to(device)

#     GRN_norm = torch.sparse.FloatTensor(torch.LongTensor(GRAN_matrix_processed[0].T),
#                                     torch.FloatTensor(GRAN_matrix_processed[1]),
#                                     torch.Size(GRAN_matrix_processed[2])).to(device)

#     weight_mask = adj_label.to_dense().view(-1) == 1
#     weight_tensor = torch.ones(weight_mask.size(0)).to(device)
#     weight_tensor[weight_mask] = pos_weight

#     adj_dense = adj_train.toarray()
#     num_pos = adj_dense.sum()
#     num_total = adj_dense.shape[0] * adj_dense.shape[1] - adj_dense.shape[0]
#     num_neg = num_total - num_pos
#     pos_weight_actual = num_neg / num_pos
#     pos_weight = min(pos_weight, 100.0)
#     print(f"正样本数: {num_pos}, 负样本数: {num_neg}")
#     print(f"正负样本比例: 1:{pos_weight_actual:.2f}")
    
#     weight_tensor[weight_mask] = pos_weight_actual

#     model = SpaComNet(Image_input_size=image_matrix.shape[1],
#                       Expression_input_size=cell_feature.shape[1],  
#                       GRN_Input_size=cell_feature.shape[0],
#                       hidden_size=args.hidden_size,  
#                       latent_size=args.latent_size)  
#     model = model.to(device)
    
#     print("模型结构:")
#     for name, param in model.named_parameters():
#         print(f"  {name}: {param.shape} (requires_grad={param.requires_grad})")

#     optimizer = optim.AdamW(  # 改用AdamW，更稳定的权重衰减
#         [
#             {'params': model.Image_Encoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-6},
#             {'params': model.Expression_Encoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-6},
#             {'params': model.GRN_Encoder.parameters(), 'lr': 5e-5, 'weight_decay': 1e-6},
#             {'params': model.Cell_Encoder.parameters(), 'lr': 1e-5, 'weight_decay': 1e-6},
#             {'params': model.AttentionFusion.parameters(), 'lr': 1e-3, 'weight_decay': 0},  # 注意力层学习率稍高
#             {'params': model.fusion_to_gene.parameters(), 'lr': 1e-4, 'weight_decay': 1e-6},
#             {'params': model.linear_decoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-6}
#         ],
#         lr=1e-4,
#         weight_decay=1e-6
#     )
    
#     scheduler = optim.lr_scheduler.ReduceLROnPlateau(
#         optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6)

#     with torch.no_grad():
#         print("初始化权重检查:")
#         for name, param in model.named_parameters():
#             print(f"  {name} - Mean: {param.mean().item():.6f}, Std: {param.std().item():.6f}")

#     best_val_roc = -1
#     best_model = None
#     train_acc_all = []
#     val_auc_all = []
#     val_ap_all = []

#     if not os.path.exists(args.result_save_path):
#         os.makedirs(args.result_save_path)
#         print("结果保存目录已创建")
#     else:
#         print("结果保存目录已存在")

#     torch.set_num_threads(min(16, torch.get_num_threads()))
#     print(f"使用 {torch.get_num_threads()} CPU 线程")

#     print("开始训练...")
#     total_params = sum(p.numel() for p in model.parameters())
#     print(f"模型总参数数量: {total_params}")

#     no_improvement_count = 0
#     best_loss = float('inf')

#     for epoch in range(args.num_epoch):
#         t = time.time()
#         cell_feature_train = cell_feature.clone().detach().requires_grad_(True)
#         adj_norm_train = adj_norm
#         image_matrix_train = image_matrix.clone().detach().requires_grad_(True)
#         GRN_norm_train = GRN_norm

#         if epoch == 0:
#             print(f"Input shapes - Cell feature: {cell_feature_train.shape}, "
#                   f"Image feature: {image_matrix_train.shape}, "
#                   f"Adj norm: {adj_norm_train.shape if hasattr(adj_norm_train, 'shape') else 'Sparse'}, "
#                   f"GRN norm: {GRN_norm_train.shape if hasattr(GRN_norm_train, 'shape') else 'Sparse'}")

#         A_pred, reconstruct_count, mean, std ,Z = model(cell_feature_train, adj_norm_train,
#                                                      image_matrix_train, GRN_norm_train)

#         with torch.no_grad():
#             print("\n=== 模型诊断 ===")
#             z_norm = torch.norm(Z, p=2, dim=1).mean().item()
#             print(f"Z L2范数: {z_norm:.4f}")
            
#             dot_product = torch.matmul(Z, Z.t())
#             dot_min, dot_max = dot_product.min().item(), dot_product.max().item()
#             print(f"点积范围: [{dot_min:.4f}, {dot_max:.4f}]")
            
#             pred_min, pred_max = A_pred.min().item(), A_pred.max().item()
#             print(f"预测范围: [{pred_min:.4f}, {pred_max:.4f}]")
#             print(f"sigmoid后范围: [{torch.sigmoid(A_pred).min().item():.4f}, {torch.sigmoid(A_pred).max().item():.4f}]")
        
#         adj_label_dense = adj_label.to_dense()
#         optimizer.zero_grad()

#         if epoch == 0 or epoch % 5 == 0:
#             print(f"Epoch {epoch}: A_pred range: [{A_pred.min().item():.3f}, {A_pred.max().item():.3f}]")
#             print(f"Epoch {epoch}: A_pred mean: {A_pred.mean().item():.3f}")
#             print(f"Epoch {epoch}: A_pred requires_grad: {A_pred.requires_grad}")

#         if torch.isnan(A_pred).any():
#             print(f"Epoch {epoch + 1}: A_pred contains NaN at start, replacing with 0")
#             A_pred = torch.where(torch.isnan(A_pred), torch.full_like(A_pred, 0), A_pred)

#         eps = 1e-7
#         A_pred_for_loss = A_pred
#         adj_label_dense = adj_label_dense.to(A_pred.device)
#         weight_tensor = weight_tensor.to(A_pred.device)

#         bce_loss = F.binary_cross_entropy_with_logits(
#             A_pred_for_loss.view(-1),
#             adj_label_dense.view(-1),
#             pos_weight=weight_tensor,
#             reduction='none')

#         if torch.isnan(bce_loss).any():
#             print(f"Epoch {epoch + 1}: BCE loss contains NaN")
#             bce_loss = torch.where(torch.isnan(bce_loss), torch.zeros_like(bce_loss), bce_loss)

#         loss1 = bce_loss.mean()

#         if epoch < 20:
#             kl_weight = 0.0
#         else:
#             kl_weight = min(0.1, 0.01 + (epoch - 20) * 0.001)

#         kl_divergence = -0.5 * torch.mean(1 + 2*std - mean.pow(2) - torch.exp(2*std))
#         kl_divergence = torch.clamp(kl_divergence, min=0, max=10)

#         loss = loss1 + kl_weight * kl_divergence

#         if torch.isnan(loss) or torch.isinf(loss):
#             print(f"Epoch {epoch + 1}: Loss is NaN or Inf ({loss.item()}), skipping backward pass")
#             optimizer.zero_grad()
#             continue
            
#         if epoch % 5 == 0:
#             cpu_mem = psutil.virtual_memory().percent
#             gpu_mem = torch.cuda.memory_allocated()/1024**3 if torch.cuda.is_available() else 0
#             print(f"Memory: CPU {cpu_mem:.1f}% | GPU {gpu_mem:.2f}GB")
            
#         if epoch == 0 or epoch % 10 == 0:
#             print(f"Epoch {epoch}: Loss requires_grad: {loss.requires_grad}, grad_fn: {loss.grad_fn}")

#         loss.backward()

#         has_nan_grad = False
#         total_grad_norm = 0
#         param_count = 0
#         if epoch == 0 or epoch % 5 == 0:
#             print(f"Epoch {epoch}: Gradient check:")
#             for name, param in model.named_parameters():
#                 if param.grad is not None:
#                     param_count += 1
#                     grad_norm = param.grad.norm().item()
#                     total_grad_norm += grad_norm
#                     if torch.isnan(param.grad).any():
#                         has_nan_grad = True
#                         param.grad[torch.isnan(param.grad)] = 0
#                     print(f"  {name} gradient norm: {grad_norm:.6f}")
#                 else:
#                     print(f"  {name} gradient norm: None (requires_grad={param.requires_grad})")

#         if has_nan_grad:
#             print(f"Epoch {epoch + 1}: Found NaN in gradients, setting to zero")

#         if param_count > 0:
#             avg_grad_norm = total_grad_norm / param_count
#             print(f"Epoch {epoch}: Average gradient norm: {avg_grad_norm:.6f}")

#         grad_norm_value = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0) 
#         if epoch % 5 == 0:
#             print(f"Epoch {epoch}: Clipped gradient norm: {grad_norm_value:.3f}")
#         optimizer.step()

#         with torch.no_grad():
#             A_pred_prob = torch.sigmoid(A_pred)
#             A_pred_clamped = torch.clamp(A_pred_prob, min=eps, max=1 - eps)
#             if torch.isnan(A_pred_clamped).any():
#                 A_pred_clamped = torch.where(torch.isnan(A_pred_clamped),
#                                              torch.full_like(A_pred_clamped, 0.5),
#                                              A_pred_clamped)
#             train_acc = get_acc(A_pred_clamped, adj_label_dense)
#         train_acc_all.append(train_acc.item() if hasattr(train_acc, 'item') else train_acc)

#         if epoch % 5 == 0 or epoch == args.num_epoch - 1:
#             with torch.no_grad():
#                 val_pred_tensor = A_pred_clamped
                
#                 if torch.isnan(val_pred_tensor).any():
#                     print(f"Epoch {epoch + 1}: val_pred contains NaN, replacing with 0.5")
#                     val_pred_tensor = torch.where(
#                         torch.isnan(val_pred_tensor),
#                         torch.full_like(val_pred_tensor, 0.5),
#                         val_pred_tensor
#                     )
                
#                 val_roc, val_ap = get_scores(val_edges, val_edges_false, val_pred_tensor, adj_orig)
#                 val_auc_all.append(val_roc)
#                 val_ap_all.append(val_ap)
#                 if epoch >= 5:
#                     scheduler.step(val_roc)
#                     current_lr = optimizer.param_groups[0]['lr']
#                     print(f"  Learning rate: {current_lr:.2e} | Scheduler best: {scheduler.best:.4f}")
#             print("Epoch:", '%04d' % (epoch + 1), "train_loss=", "{:.5f}".format(loss.item()),
#                   "train_acc=", "{:.5f}".format(train_acc), "val_roc=", "{:.5f}".format(val_roc),
#                   "val_ap=", "{:.5f}".format(val_ap),
#                   "time=", "{:.5f}".format(time.time() - t))

#             if loss.item() < best_loss:
#                 best_loss = loss.item()
#                 no_improvement_count = 0
#                 best_model = {k: v.cpu().clone() for k, v in model.state_dict().items()}
#             else:
#                 no_improvement_count += 1

#             if no_improvement_count > 10:
#                 for param_group in optimizer.param_groups:
#                     param_group['lr'] *= 0.5
#                 print(f"Reduced learning rate to {optimizer.param_groups[0]['lr']}")
#                 no_improvement_count = 0
#         else:
#             print("Epoch:", '%04d' % (epoch + 1), "train_loss=", "{:.5f}".format(loss.item()),
#                   "train_acc=", "{:.5f}".format(train_acc),
#                   "time=", "{:.5f}".format(time.time() - t))

#         if val_roc > best_val_roc:
#             best_val_roc = val_roc

#     train_acc_all = pd.DataFrame(train_acc_all, columns=["train_acc"])
#     val_auc_all = pd.DataFrame(val_auc_all, columns=["val_auc"])
#     val_ap_all = pd.DataFrame(val_ap_all, columns=['val_ap'])
    
#     train_acc_all.to_csv(f"{args.result_save_path}/spatial_MVGAE_train_acc_{args.learning_rate}.csv")
#     val_auc_all.to_csv(f"{args.result_save_path}/spatial_MVGAE_val_auc_{args.learning_rate}.csv")
#     val_ap_all.to_csv(f"{args.result_save_path}/spatial_MVGAE_val_ap_{args.learning_rate}.csv")

#     torch.save(best_model, args.best_model_save)
#     model.load_state_dict(torch.load(args.best_model_save))
#     model.eval()

#     with torch.no_grad():
#         A_pred_test = A_pred_clamped.detach().cpu()
#         if torch.isnan(A_pred_test).any():
#             A_pred_test = torch.where(torch.isnan(A_pred_test), 
#                                      torch.full_like(A_pred_test, 0.5), 
#                                      A_pred_test)
#         test_roc, test_ap = get_scores(test_edges, test_edges_false, A_pred_test, adj_orig)
#     test_roc_all = []
#     test_ap_all = []
#     test_roc_all.append(test_roc)
#     test_ap_all.append(test_ap)
#     test_roc_all = pd.DataFrame(test_roc_all, columns=["test_roc"])
#     test_ap_all = pd.DataFrame(test_ap_all, columns=["test_ap"])
#     test_roc_all.to_csv(f"{args.result_save_path}/spatial_MVGAE_test_roc_{args.learning_rate}.csv")
#     test_ap_all.to_csv(f"{args.result_save_path}/spatial_MVGAE_test_ap_{args.learning_rate}.csv")
#     print("End of training!", "test_roc=", "{:.5f}".format(test_roc), "test_ap=", "{:.5f}".format(test_ap))
    
#     write_csv_matrix(A_pred_test.numpy(),
#                      f"{args.result_save_path}/adj_reconstructed_prob_{args.learning_rate}")
#     A_pred_predict = (A_pred_test.numpy() > 0.6).astype('int')
#     for i in range(0, A_pred_predict.shape[0]):
#         A_pred_predict[i, i] = 0
#     write_csv_matrix(A_pred_predict, f"{args.result_save_path}/adj_reconstructed_{args.learning_rate}")

# if __name__ == '__main__':
#     trian()
import os.path
import time
import psutil
import pandas as pd
import torch.nn.functional as F
from model import args
from model.models import SpaComNet
import torch
import torch.optim as optim
from scipy.sparse import csr_matrix
from model.create_link_matrix import *
from model.metrics import *
from model.metrics import get_scores
import warnings
import os
import numpy as np
import scipy.sparse as sp

warnings.filterwarnings("ignore")
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

def load_processed_data():
    """加载预处理数据，增加ResNet特征归一化"""
    print("加载预处理数据...")
    
    # 1. 加载表达矩阵 [N, G]
    count = pd.read_csv(args.count_path, sep="\t", index_col=0)
    cell_feature = count.replace([np.inf, -np.inf], 0).fillna(0).astype(np.float32).values
    N, G = cell_feature.shape
    print(f"表达矩阵维度: {cell_feature.shape} (细胞数N={N}, 基因数G={G})")
    
    # 2. 加载GRN矩阵 [G, G]
    grn_path = os.path.join(args.data_root, "spatial", f"{os.path.basename(os.path.dirname(args.data_root))}_GRAN_matrix.csv")
    GRAN_matrix_df = pd.read_csv(grn_path, index_col=0)
    GRAN_matrix_df.columns = GRAN_matrix_df.index
    GRAN_matrix_df = GRAN_matrix_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in GRAN_matrix_df.columns:
        GRAN_matrix_df[col] = pd.to_numeric(GRAN_matrix_df[col], errors='coerce').fillna(0)
    GRAN_matrix_df = GRAN_matrix_df.astype(np.float32)
    
    print(f"GRN矩阵维度: {GRAN_matrix_df.shape}")
    assert GRAN_matrix_df.shape[0] == GRAN_matrix_df.shape[1] == G
    
    # 3. 加载图像特征 [N, I] - ResNet50提取
    image_feature_path = os.path.join(args.data_root, "spatial", "image_feature.csv")
    image_feature_df = pd.read_csv(image_feature_path, index_col=0)
    image_feature_df = image_feature_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in image_feature_df.columns:
        image_feature_df[col] = pd.to_numeric(image_feature_df[col], errors='coerce').fillna(0)
    image_matrix = image_feature_df.astype(np.float32).values
    
    # ========== 新增：ResNet50特征L2归一化（关键！） ==========
    # ResNet50特征通常量级较大，归一化有助于GCN稳定训练
    row_norms = np.linalg.norm(image_matrix, axis=1, keepdims=True)
    row_norms[row_norms == 0] = 1  # 避免除零
    image_matrix = image_matrix / row_norms
    print(f"图像特征已L2归一化")
    
    print(f"图像特征维度: {image_matrix.shape} (ResNet50输出维度={image_matrix.shape[1]})")
    assert image_matrix.shape[0] == N
    
    # 4. 加载细胞邻接矩阵 [N, N]
    adj_path = os.path.join(args.data_root, "spatial", "adjacency_matrix.csv")
    cell_adj_df = pd.read_csv(adj_path)
    cell_adj_df = cell_adj_df.replace([np.inf, -np.inf], 0).fillna(0)
    for col in cell_adj_df.columns:
        cell_adj_df[col] = pd.to_numeric(cell_adj_df[col], errors='coerce').fillna(0)
    cell_adj_df = cell_adj_df.astype(np.float32)
    
    print(f"细胞邻接矩阵维度: {cell_adj_df.shape}")
    assert cell_adj_df.shape[0] == cell_adj_df.shape[1] == N
    
    print("数据加载完成!")
    return cell_feature, GRAN_matrix_df, image_matrix, cell_adj_df

def contrastive_loss(Z, edges, edges_false, temperature=0.1, num_neg_per_pos=2):
    """对比损失（保持不变）"""
    Z = F.normalize(Z, p=2, dim=1)
    num_neg = min(len(edges_false), num_neg_per_pos * len(edges))
    neg_indices = torch.randperm(len(edges_false))[:num_neg]
    sampled_neg_edges = edges_false[neg_indices]
    
    pos_sim = torch.sum(Z[edges[:, 0]] * Z[edges[:, 1]], dim=1) / temperature
    neg_sim = torch.sum(Z[sampled_neg_edges[:, 0]] * Z[sampled_neg_edges[:, 1]], dim=1) / temperature
    
    pos_logits = torch.exp(pos_sim)
    neg_logits = torch.exp(neg_sim).view(len(edges), -1).sum(dim=1)
    loss = -torch.log(pos_logits / (pos_logits + neg_logits))
    return loss.mean()

def preprocess_graph(adj):
    """图预处理（保持不变）"""
    adj = sp.coo_matrix(adj)
    adj_ = adj + sp.eye(adj.shape[0])
    rowsum = np.array(adj_.sum(1))
    degree_mat_inv_sqrt = sp.diags(np.power(rowsum, -0.5).flatten())
    adj_normalized = adj_.dot(degree_mat_inv_sqrt).transpose().dot(degree_mat_inv_sqrt).tocoo()
    return sparse_to_tuple(adj_normalized)

def train():
    """训练主函数（适配GCN图像编码器）"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"✅ 使用设备: {device}")
    if device.type == 'cuda':
        print(f"   GPU型号: {torch.cuda.get_device_name(0)}")

    # 加载数据
    cell_feature_np, GRAN_matrix_df, image_matrix_np, cell_adj_df = load_processed_data()
    N, G = cell_feature_np.shape
    I = image_matrix_np.shape[1]  # ResNet50特征维度（如2048）

    # 转换为张量
    cell_feature = torch.tensor(cell_feature_np).to(device)
    image_matrix = torch.tensor(image_matrix_np).to(device)
    
    # 构建稀疏矩阵
    cell_adj = csr_matrix(cell_adj_df.values)
    GRAN_matrix = csr_matrix(GRAN_matrix_df.values)

    # 划分训练/验证/测试集
    adj_orig = cell_adj.copy()
    adj_orig = adj_orig - sp.dia_matrix((adj_orig.diagonal()[np.newaxis, :], [0]), shape=adj_orig.shape)
    adj_orig.eliminate_zeros()
    adj_train, train_edges, val_edges, val_edges_false, test_edges, test_edges_false = mask_test_edges(adj_orig)
    
    # 生成训练负样本
    num_neg = len(train_edges)
    adj_dense = adj_train.toarray()
    neg_row, neg_col = np.where(adj_dense == 0)
    neg_mask = neg_row != neg_col
    neg_idx = np.random.choice(np.where(neg_mask)[0], size=num_neg, replace=False)
    train_edges_false = np.column_stack([neg_row[neg_idx], neg_col[neg_idx]])

    # 图预处理（归一化邻接矩阵）
    adj_norm = preprocess_graph(adj_train)
    GRAN_matrix_processed = preprocess_graph(GRAN_matrix)

    def sparse_to_tensor(sparse_mat, device):
        coords = np.vstack((sparse_mat.row, sparse_mat.col)).transpose()
        values = sparse_mat.data
        shape = sparse_mat.shape
        return torch.sparse.FloatTensor(
            torch.LongTensor(coords.T),
            torch.FloatTensor(values),
            torch.Size(shape)
        ).to(device)

    # 转换为稀疏张量
    adj_norm_coo = sp.coo_matrix((adj_norm[1], (adj_norm[0][:,0], adj_norm[0][:,1])), shape=adj_norm[2])
    adj_norm_tensor = sparse_to_tensor(adj_norm_coo, device)  # [N, N] - 用于图像GCN和细胞编码
    
    GRAN_norm_coo = sp.coo_matrix((GRAN_matrix_processed[1], (GRAN_matrix_processed[0][:,0], GRAN_matrix_processed[0][:,1])), 
                                 shape=GRAN_matrix_processed[2])
    GRAN_norm_tensor = sparse_to_tensor(GRAN_norm_coo, device)  # [G, G]

    # 初始化模型
    model = SpaComNet(
        Image_input_size=I,      # ResNet50特征维度（如2048）
        Expression_input_size=G,  # 基因数
        GRN_Input_size=N,        # 细胞数（GRN编码器输入维度）
        hidden_size=args.hidden_size,
        latent_size=args.latent_size
    ).to(device)
    
    print(f"\n模型初始化完成")
    print(f"  图像编码器: LightImageGCN ({I} -> {args.latent_size})")
    print(f"  总参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ========== 优化器设置（关键：为ImageGCN设置合适学习率） ==========
    optimizer = optim.AdamW([
        {'params': model.Image_Encoder.parameters(), 'lr': 5e-5, 'weight_decay': 1e-6},  # GCN使用较小学习率
        {'params': model.Expression_Encoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-6},
        {'params': model.GRN_Encoder.parameters(), 'lr': 5e-5, 'weight_decay': 1e-6},
        {'params': model.Cell_Encoder.parameters(), 'lr': 1e-5, 'weight_decay': 1e-6},
        {'params': model.AttentionFusion.parameters(), 'lr': 1e-3, 'weight_decay': 0},
        {'params': model.linear_decoder.parameters(), 'lr': 1e-4, 'weight_decay': 1e-6},
        {'params': model.global_residual_proj.parameters(), 'lr': 1e-4, 'weight_decay': 1e-6}
    ], lr=1e-4, weight_decay=1e-6)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6
    )

    best_val_roc = -1
    best_loss = float('inf')
    no_improvement_count = 0
    train_metrics = {'acc': [], 'loss': []}
    val_metrics = {'roc': [], 'ap': []}

    os.makedirs(args.result_save_path, exist_ok=True)

    # 训练循环
    print("\n开始训练...")
    for epoch in range(args.num_epoch):
        model.train()
        optimizer.zero_grad()
        t0 = time.time()

        # 前向传播（adj_norm_tensor同时用于图像GCN和细胞编码）
        if epoch == 0:
            print(f"\nEpoch 0 输入维度检查:")
            print(f"  cell_feature: {cell_feature.shape}")
            print(f"  adj_norm_tensor: {adj_norm_tensor.shape} (稀疏)")
            print(f"  image_matrix: {image_matrix.shape} (ResNet50特征)")
            print(f"  GRAN_norm_tensor: {GRAN_norm_tensor.shape} (稀疏)")
        
        rec_adj, count_recon, cell_mean, cell_std, Z = model(
            cell_feature,      # X
            adj_norm_tensor,   # adj - 关键：传给Image_Encoder和Cell_Encoder
            image_matrix,      # image_feature
            GRAN_norm_tensor   # GRN
        )

        # 计算损失（保持不变）
        pos_edges = torch.LongTensor(train_edges).to(device)
        neg_edges = torch.LongTensor(train_edges_false).to(device)
        loss_contrast = contrastive_loss(Z, pos_edges, neg_edges)
        
        kl_weight = min(0.1, 0.01 + (epoch - 20)*0.001) if epoch >=20 else 0.0
        kl_loss = -0.5 * torch.mean(1 + 2*cell_std - cell_mean.pow(2) - torch.exp(2*cell_std))
        kl_loss = torch.clamp(kl_loss, 0, 10)
        
        total_loss = loss_contrast + kl_weight * kl_loss

        # 反向传播
        if not (torch.isnan(total_loss) or torch.isinf(total_loss)):
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
        else:
            print(f"⚠️ Epoch {epoch}: 损失为NaN/Inf，跳过")
            continue

        # 验证（保持不变）
        if epoch % 5 == 0 or epoch == args.num_epoch-1:
            model.eval()
            with torch.no_grad():
                adj_label = adj_train + sp.eye(adj_train.shape[0])
                adj_label_tensor = torch.sparse.FloatTensor(
                    torch.LongTensor(np.vstack((adj_label.tocoo().row, adj_label.tocoo().col))),
                    torch.FloatTensor(adj_label.tocoo().data),
                    torch.Size(adj_label.shape)
                ).to(device)
                
                adj_label_dense = adj_label_tensor.to_dense()
                rec_adj_prob = torch.sigmoid(rec_adj)
                train_acc = get_acc(rec_adj_prob, adj_label_dense)
                train_metrics['acc'].append(train_acc.item())
                
                val_roc, val_ap = get_scores(val_edges, val_edges_false, rec_adj_prob.cpu(), adj_orig)
                val_metrics['roc'].append(val_roc)
                val_metrics['ap'].append(val_ap)

                if val_roc > best_val_roc:
                    best_val_roc = val_roc
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'config': {
                            'Image_input_size': I,
                            'Expression_input_size': G,
                            'GRN_Input_size': N,
                            'hidden_size': args.hidden_size,
                            'latent_size': args.latent_size
                        }
                    }, args.best_model_save)
                    print(f"📈 Epoch {epoch}: 最佳Val ROC更新为 {best_val_roc:.4f}")

                scheduler.step(val_roc)

            print(f"Epoch {epoch:4d} | Loss: {total_loss.item():.4f} | "
                  f"Train Acc: {train_acc.item():.4f} | "
                  f"Val ROC: {val_roc:.4f} | Val AP: {val_ap:.4f} | "
                  f"Time: {time.time()-t0:.2f}s")
            
            # 打印GCN的残差权重（调试用）
            # if epoch % 10 == 0:
            #     alpha_val = torch.sigmoid(model.Image_Encoder.alpha).item()
            #     print(f"  [ImageGCN] 残差权重alpha: {alpha_val:.3f} (越接近1越保留原始ResNet特征)")
        else:
            print(f"Epoch {epoch:4d} | Loss: {total_loss.item():.4f} | Time: {time.time()-t0:.2f}s")

        # 早停逻辑
        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            no_improvement_count = 0
        else:
            no_improvement_count += 1
            if no_improvement_count >= 25:
                print(f"⏹ Epoch {epoch}: 早停")
                break

    # 测试阶段
    checkpoint = torch.load(args.best_model_save)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    with torch.no_grad():
        rec_adj, _, _, _, _ = model(cell_feature, adj_norm_tensor, image_matrix, GRAN_norm_tensor)
        rec_adj_prob = torch.sigmoid(rec_adj).cpu().numpy()
        test_roc, test_ap = get_scores(test_edges, test_edges_false, rec_adj_prob, adj_orig)

    print(f"\n训练完成! 最佳测试ROC: {test_roc:.4f}, 测试AP: {test_ap:.4f}")
    
    # 保存结果（保持不变）
    pd.DataFrame({'test_roc': [test_roc], 'test_ap': [test_ap]}).to_csv(
        f"{args.result_save_path}/test_metrics.csv", index=False)
    np.savetxt(f"{args.result_save_path}/recon_adj_prob.csv", rec_adj_prob, delimiter=',')

if __name__ == '__main__':
    train()