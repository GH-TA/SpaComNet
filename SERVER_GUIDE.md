# 🖥️ SpaComNet 服务器使用指南

> 服务器: AutoDL 云 GPU | 路径: `/autodl-tmp/SpaComNet1/`  
> 数据: 空间转录组 3 个数据集 (GSE175540, GSE225475, GSE299573)

---

## 一、登录服务器

### 方式1：Jupyter Lab（浏览器）
```
https://a801107-5mw7-d6f4e61d.bjb1.seetacloud.com:8443/jupyter/lab
```
→ Terminal 图标打开终端

### 方式2：SSH（本地终端）
```bash
ssh -p 端口号 root@服务器IP
```

---

## 二、首次部署

```bash
# 1. 进入工作目录
cd /autodl-tmp

# 2. 备份旧代码（如果存在）
mv SpaComNet1 SpaComNet1_backup_$(date +%Y%m%d)

# 3. 从 GitHub 下载
git clone https://github.com/GH-TA/SpaComNet.git SpaComNet1
cd SpaComNet1

# 4. 确认环境
python -c "import torch; print(torch.cuda.is_available())"   # 应输出 True
pip install -r requirements.txt                               # 如缺少依赖
```

---

## 三、日常更新代码

```bash
cd /autodl-tmp/SpaComNet1
git pull
```
只改 `model/args.py` 一个文件的话，也可以直接在上面编辑，不拉代码。

---

## 四、跑单个实验

### 步骤1：修改配置
在 Jupyter Lab 中打开 `model/args.py`，改两处：

```python
# 👇 改这里：指定数据集
data_root = 'Dataset/GSE175540'

# 👇 改这里：指定消融模式
ablation_mode = None   # None=全模型 / 'no_swa' / 'img_only' / 'expr_only' / ...
```

### 步骤2：运行
```bash
python train_v4.py
```

### 步骤3：查看结果
训练结束后，结果保存在 `result/SUMMARY_*.csv`。

---

## 五、跑批量消融实验

### 步骤1：修改配置
在 Jupyter Lab 中打开 `model/args.py`：

```python
# 👇 数据集列表
data_root = ['Dataset/GSE175540', 'Dataset/GSE225475', 'Dataset/GSE299573']

# 👇 要跑哪些消融（注释掉不想跑的即可）
ABLATION_LIST = [
    None,           # 全模型
    'no_swa',       # 禁SWA
    'img_only',     # 仅图像
    'expr_only',    # 仅表达
    'concat',       # 拼接融合
    'no_hard_neg',  # 去困难样本
    'no_entropy',   # 去熵正则
    'reduce_over',  # 过度降容
    'no_reduce',    # 不降容
]
```

### 步骤2：清理旧进度（首次重跑必须）
```bash
rm ablation_progress_*.json
mkdir -p result_old
mv result/SUMMARY_*.csv result_old/   # 备份旧结果
```

### 步骤3：启动
```bash
python ablation_runner.py
```
会自动遍历所有 (数据集 × 消融) 组合，支持断点续跑。

### 常用变体
```bash
# 只跑某个数据集
python ablation_runner.py --datasets Dataset/GSE175540

# 只跑某几个消融
python ablation_runner.py --only no_swa,img_only,concat

# 跳过已完成的，从第3个开始
python ablation_runner.py --from 3

# 强制重新跑（忽略进度记录）
python ablation_runner.py --force --only no_swa
```

---

## 六、后台运行（防断连）

### screen 方式（推荐）
```bash
# 创建新窗口
screen -S ablation

# 在里面启动实验
python ablation_runner.py

# 断开连接（实验继续跑）: 按 Ctrl+A 然后按 D

# 重新连接查看
screen -r ablation
```

### nohup 方式
```bash
nohup python ablation_runner.py > run.log 2>&1 &

# 查看实时日志
tail -f run.log

# 查看后台任务
jobs -l
```

---

## 七、观察训练状态

### 关键日志行
```
Epoch  50 | Loss: 0.8234 | Train: 0.9456 | Val: 0.9612 | Recon=0.0145 | Gate[E:0.352 I:0.648] H=0.642 | 23.5s
```

| 指标 | 含义 | 健康值 |
|------|------|--------|
| `Val: 0.9612` | 验证集 ROC-AUC | 越高越好 |
| `Gate[E:0.352]` | 表达权重 | **> 0.25** |
| `Gate[I:0.648]` | 图像权重 | 0.6-0.75 |
| `H=0.642` | 门控熵 | **> 0.55**（最大 0.693） |
| `Recon=0.0145` | 表达重建损失 | 持续下降 |

### 每50轮门控诊断
```
============================================================
[门控诊断 Epoch 200] GATED 模式
  表达权重: 0.3524±0.123 | 图像权重: 0.6476±0.123
  门控熵:  0.6482 (目标>=0.60, 最大=0.693)
  OK 双模态权重均衡，融合正常工作
============================================================
```

**如果看到 `!! 警告：表达权重过低`**：说明门控又坍塌了，需要加大 `entropy_reg_weight`。

---

## 八、查看结果

```bash
# 列出所有结果文件
ls result/SUMMARY_*.csv

# 查看某个结果
cat result/SUMMARY_ablation_noSWA_*.csv

# 用 Python 快速统计
python -c "
import pandas as pd, glob
for f in sorted(glob.glob('result/SUMMARY_*.csv')):
    df = pd.read_csv(f)
    tag = df['ablation_tag'].iloc[0]
    roc = df['test_roc'].mean()
    print(f'{tag:<40} ROC={roc:.4f}  n={len(df)}')
"
```

---

## 九、常见问题

### Q: ImportError: No module named 'model'
```bash
cd /autodl-tmp/SpaComNet1     # 必须在项目根目录运行
python train_v4.py
```

### Q: CUDA out of memory
- 减小 `hidden_size`（1024→512）或 `latent_size`（512→256）
- 改 `model/args.py` 第44-45行

### Q: 跑着跑着断了，进度还在吗？
- 在的。进度存储在 `ablation_progress_*.json` 中
- 直接重新运行 `python ablation_runner.py`，会自动跳过已完成的

### Q: 想完全重跑
```bash
rm ablation_progress_*.json
python ablation_runner.py
```

### Q: 结果和预期不符
```bash
# 先诊断门控状态
python gate_diagnosis.py result/
```

### Q: 发现 bug，怎么更新？
```bash
# 本地改完代码 → git push
# 服务器拉取
cd /autodl-tmp/SpaComNet1
git pull
```

---

## 十、重要路径速查

| 内容 | 路径 |
|------|------|
| 项目根目录 | `/autodl-tmp/SpaComNet1/` |
| 训练脚本 | `/autodl-tmp/SpaComNet1/train_v4.py` |
| 配置文件 | `/autodl-tmp/SpaComNet1/model/args.py` |
| 数据集 | `/autodl-tmp/SpaComNet1/Dataset/GSE*/` |
| 结果保存 | `/autodl-tmp/SpaComNet1/result/` |
| 模型权重 | `/autodl-tmp/SpaComNet1/result/SpaComNet_best.pth` |
| 进度记录 | `/autodl-tmp/SpaComNet1/ablation_progress_*.json` |

---

*最后更新: 2026-07-09*
