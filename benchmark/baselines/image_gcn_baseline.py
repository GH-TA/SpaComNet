"""ImageGCN wrapper — calls spatial_baselines.py with --method image_gcn."""
import subprocess, sys, os
SCRIPT = os.path.join(os.path.dirname(__file__), 'spatial_baselines.py')
args = sys.argv[1:] + ['--method', 'image_gcn']
subprocess.run([sys.executable, SCRIPT] + args)
