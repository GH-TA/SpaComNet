#!/usr/bin/env python3
"""
门控诊断脚本：检查已有模型的门控权重是否坍塌
在服务器上运行：python gate_diagnosis.py /path/to/model.pth
"""
import torch
import sys
import os
import json
import glob
import numpy as np

def diagnose_checkpoint(ckpt_path):
    """检查单个 checkpoint 的门控状态"""
    print(f"\n{'='*60}")
    print(f"检查: {ckpt_path}")

    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    except Exception as e:
        print(f"  ❌ 无法加载: {e}")
        return None

    state = ckpt.get('model_state_dict', ckpt)

    # 查找门控相关参数
    gate_params = {}
    for k, v in state.items():
        if 'fusion' in k.lower() or 'gate' in k.lower():
            gate_params[k] = v

    if not gate_params:
        print("  ⚠️ 未找到门控参数（可能使用了旧版模型）")
        return None

    print(f"  找到 {len(gate_params)} 个门控相关参数:")
    for k, v in gate_params.items():
        print(f"    {k}: shape={list(v.shape)}, mean={v.float().mean():.4f}, std={v.float().std():.4f}")

    # 特别检查 gate bias（直接反映先验偏好）
    for k, v in gate_params.items():
        if 'bias' in k.lower() and v.numel() == 2:
            bias = v.float()
            print(f"\n  🔍 门控 bias 分析:")
            print(f"     bias[0] (表达): {bias[0]:.4f}")
            print(f"     bias[1] (图像): {bias[1]:.4f}")
            prob = torch.softmax(bias, dim=0)
            print(f"     softmax → 表达:{prob[0]:.4f}, 图像:{prob[1]:.4f}")
            if prob[1] > 0.75:
                print(f"  ⚠️ 警告：门控 bias 严重偏向图像侧 ({prob[1]:.2%})")
                print(f"     这表明模型可能已坍塌到单模态")
            elif prob[0] > 0.3 and prob[0] < 0.7:
                print(f"  ✅ 门控 bias 均衡，双模态正常工作")

    return gate_params


def check_weight_history(result_dir):
    """分析训练日志中的门控权重历史"""
    summary_files = glob.glob(os.path.join(result_dir, 'SUMMARY_*.csv'))
    if not summary_files:
        print("  未找到 SUMMARY CSV 文件")
        return

    print(f"\n  找到 {len(summary_files)} 个 SUMMARY 文件")

    import pandas as pd
    for f in summary_files[:3]:  # 只检查前3个
        try:
            df = pd.read_csv(f)
            tag = df['ablation_tag'].iloc[0] if 'ablation_tag' in df.columns else 'unknown'
            roc_mean = df['test_roc'].mean() if 'test_roc' in df.columns else float('nan')
            print(f"\n  {os.path.basename(f)}:")
            print(f"    Tag: {tag}, Mean ROC: {roc_mean:.4f}")
        except:
            pass


def main():
    if len(sys.argv) > 1:
        target = sys.argv[1]
    else:
        target = '.'

    print("="*60)
    print("🔍 SpaComNet 门控诊断工具")
    print("="*60)

    # 查找模型文件
    if os.path.isfile(target) and target.endswith('.pth'):
        diagnose_checkpoint(target)
    elif os.path.isdir(target):
        # 查找 .pth 文件
        pth_files = glob.glob(os.path.join(target, '**', '*.pth'), recursive=True)
        print(f"找到 {len(pth_files)} 个 .pth 文件")
        for pf in pth_files[:5]:
            diagnose_checkpoint(pf)

        # 检查 result 目录中的权重历史
        result_dir = os.path.join(target, 'result')
        if os.path.isdir(result_dir):
            check_weight_history(result_dir)

    print("\n" + "="*60)
    print("诊断完成。关键判断标准：")
    print("  - Gate bias softmax 表达侧 > 0.3 → 双模态正常")
    print("  - Gate bias softmax 图像侧 > 0.75 → 门控已坍塌")
    print("  - 训练日志中 expr_weight > 0.3 → 修复成功")
    print("="*60)


if __name__ == '__main__':
    main()
