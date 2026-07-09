# 🚀 GitHub 项目上传完整操作日志

> **日期**: 2026-07-09  
> **项目**: SpaComNet — 空间转录组细胞通讯网络  
> **GitHub 用户名**: GH-TA  
> **仓库名**: SpaComNet  
> **仓库地址**: https://github.com/GH-TA/SpaComNet  
> **可见性**: 🔒 Private（文章发表后改为 Public）

---

## 📋 前置条件检查

### 1. 确认 Git 已安装
```bash
git --version
# ✅ git version 2.53.0.windows.2
```

### 2. 确认 Git 用户信息已配置
```bash
git config --global user.name   # ✅ ygh
git config --global user.email  # ✅ 1161503040@qq.com
```
> 💡 这两项是你每次 commit 时的签名。如果没配置过：
> ```bash
> git config --global user.name "你的名字"
> git config --global user.email "你的邮箱"
> ```

### 3. 确认 Git Credential Manager 已启用
```bash
git config --global credential.helper  # ✅ manager
```
> 💡 这让你 push 时自动弹出浏览器登录 GitHub，不用手动输密码。

---

## 📦 Step 1: 创建 .gitignore（排除不需要上传的文件）

```bash
# 在项目根目录创建 .gitignore 文件
```

**`.gitignore` 内容**：
```gitignore
# Python
__pycache__/
*.py[cod]
*.so
*.egg-info/

# Virtual environment（虚拟环境太大不上传）
venv/
.venv/

# IDE
.vscode/
.idea/

# Model checkpoints（模型权重太大不上传）
*.pth
*.ckpt

# Dataset（数据集在服务器上，不上传）
Dataset/
data/

# OS
.DS_Store
Thumbs.db

# Claude AI 缓存
.claude/

# 自动生成的进度文件
ablation_progress_*.json
```

> 💡 **为什么需要 .gitignore？**  
> 有些文件不应该上传：虚拟环境 (venv/) 几百MB、模型权重 (.pth) 也很大、数据集 (Dataset/) 在服务器上。  
> .gitignore 告诉 Git "这些文件/文件夹不要管"。

---

## 📦 Step 2: 初始化本地 Git 仓库

```bash
cd F:/SCN                           # 进入项目目录
git init                            # 初始化：创建一个空的 Git 仓库
```
输出：`Initialized empty Git repository in F:/SCN/.git/`

> 💡 `git init` 做了什么？  
> 在项目根目录下创建了一个隐藏文件夹 `.git/`，这个文件夹存储了所有的版本历史。  
> 从此以后，`F:/SCN/` 就是一个 **Git 仓库** (repository)。

---

## 📦 Step 3: 暂存所有文件（git add）

```bash
git add .                           # 把当前目录所有文件加入"暂存区"
git status                          # 查看哪些文件将被提交
```
输出：
```
Changes to be committed:
  new file: train_v4.py
  new file: model/args.py
  new file: ablation_runner.py
  ... (共 94 个文件)
```

> 💡 `git add` vs `git commit` 的区别？  
> - `git add` = 把文件加入"购物车"（暂存区 staging area）  
> - `git commit` = "结账"（把购物车里的东西永久记录到版本历史）  
> - 分两步的原因是：你可以选择性地提交，不需要一次提交所有修改

---

## 📦 Step 4: 创建第一个提交（git commit）

```bash
git commit -m "Initial commit: SpaComNet v4 with multimodal collapse fix"
```
输出：
```
[master (root-commit) d1905d1] Initial commit: ...
 94 files changed, 9976 insertions(+)
```

> 💡 每个 commit 都有一个唯一的哈希值（如 `d1905d1`），用于追溯。  
> `-m` 后面是提交信息（commit message），写清楚这次改了什么。

---

## 🌐 Step 5: 在 GitHub 上创建远程仓库

### 5a. 打开浏览器，访问：
👉 **https://github.com/new**

### 5b. 填写表单：

| 字段 | 填写内容 | 说明 |
|------|---------|------|
| Repository name | `SpaComNet` | 仓库名，建议和项目文件夹同名 |
| Description | `Spatial transcriptomics cell communication network with multimodal fusion` | 可选，项目简介 |
| Public / Private | **Public** 公开 | 学术项目建议公开 |
| Initialize this repository with | **❌ 全部不勾选** | ⚠️ 重要！不要添加 README/.gitignore/LICENSE |

### 5c. 点击绿色按钮 **"Create repository"**

### 5d. 创建完成后，复制地址栏中的 URL：
```
https://github.com/GH-TA/SpaComNet
```
（你选择的是 **Private** 私有仓库，文章发表后可在 Settings 中改为 Public）

---

## 🌐 Step 6: 关联远程仓库并推送（✅ 已执行成功）

```bash
# 添加远程仓库
git remote add origin https://github.com/GH-TA/SpaComNet.git

# 推送
git push -u origin master
```

**实际执行结果**：
```
✅ remote 已更新为 GH-TA/SpaComNet
To https://github.com/GH-TA/SpaComNet.git
 * [new branch]      master -> master
branch 'master' set up to track 'origin/master'.
```

- `-u origin master` 的意思是：把本地 `master` 分支和远程 `origin/master` 绑定
- 绑定后，以后只需要 `git push` 就能推送，不用每次写完整地址
- 如果弹出了浏览器登录窗口，登录一次后 Credential Manager 会记住

---

## 📊 最终项目结构（GitHub 上看到的）

```
SpaComNet/
├── train_v4.py              ← 训练脚本（最新版，含多模态坍塌修复）
├── ablation_runner.py        ← 消融实验自动编排器
├── csv_to_npy.py             ← 数据预处理
├── test.py                   ← 测试脚本
├── gate_diagnosis.py         ← 门控坍塌诊断工具
├── requirements.txt          ← Python 依赖
├── .gitignore                ← Git 忽略规则
├── Project Proposal.pptx     ← 项目计划书
├── model/
│   ├── args.py               ← 📌 唯一配置入口
│   ├── models.py             ← 模型架构定义
│   ├── metrics.py            ← 评估指标
│   ├── create_link_matrix.py ← 图构建
│   └── image_crop.py         ← 图像处理
├── result/
│   ├── analysis/             ← 消融分析图表和报告
│   └── SUMMARY_*.csv         ← 消融实验原始数据(60个)
└── archive/                  ← 历史版本（7个旧脚本）
```

---

## 🔁 后续日常使用流程

```bash
# 1. 做了修改后，查看改了哪些文件
git status

# 2. 把修改加入暂存区
git add .                         # 添加所有修改
# 或
git add train_v4.py               # 只添加某个文件

# 3. 提交（创建版本快照）
git commit -m "描述你改了什么"

# 4. 推送到 GitHub
git push

# 5. 从 GitHub 拉取最新版本（如果多台电脑协作）
git pull
```

---

## 📝 常用 Git 命令速查表

| 命令 | 作用 | 使用频率 |
|------|------|---------|
| `git status` | 查看当前状态（改了哪些文件） | ⭐⭐⭐⭐⭐ |
| `git add .` | 暂存所有修改 | ⭐⭐⭐⭐ |
| `git commit -m "..."` | 提交暂存的修改 | ⭐⭐⭐⭐ |
| `git push` | 推送到 GitHub | ⭐⭐⭐⭐ |
| `git pull` | 从 GitHub 拉取更新 | ⭐⭐⭐ |
| `git log --oneline` | 查看提交历史 | ⭐⭐⭐ |
| `git diff` | 查看具体改了什么内容 | ⭐⭐⭐ |
| `git restore 文件名` | 撤销某个文件的修改 | ⭐⭐ |
| `git clone 地址` | 下载一个仓库到本地 | ⭐⭐ |

---

## ⚠️ 常见问题

### Q: "fatal: remote origin already exists"
```bash
git remote remove origin          # 删除旧的远程地址
git remote add origin https://github.com/ygh/SpaComNet.git  # 重新添加
```

### Q: push 时要求输入用户名密码
说明 Credential Manager 没生效：
```bash
git config --global credential.helper manager
```

### Q: 想撤销最近一次 commit（还没 push）
```bash
git reset --soft HEAD~1           # 撤销 commit，保留修改
```

### Q: 想看某个文件的历史版本
```bash
git log --oneline 文件名           # 查看该文件的提交历史
git show 提交哈希:文件名            # 查看某个历史版本的内容
```

---

*日志生成时间: 2026-07-09 | 操作人: ygh*
