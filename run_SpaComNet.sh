#!/bin/bash
#SBATCH --gpus=8
module load miniforge/24.1.2
module load cuda/11.8
module load cudnn/8.7.0_cuda11.x gcc/9.3
source activate SpaComNet
python SpaComNet_DDP.py