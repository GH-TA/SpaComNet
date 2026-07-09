#!/bin/bash
for i in 1 2 3
do
    echo "========== 第 $i 遍开始 =========="
    python train_v4.py
    echo "========== 第 $i 遍结束 =========="
done