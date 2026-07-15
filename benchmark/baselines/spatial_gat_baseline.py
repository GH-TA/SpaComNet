"""SpatialGAT wrapper — calls spatial_baselines.py with --method spatial_gat."""
import subprocess, sys, os
SCRIPT = os.path.join(os.path.dirname(__file__), 'spatial_baselines.py')
args = sys.argv[1:] + ['--method', 'spatial_gat']
subprocess.run([sys.executable, SCRIPT] + args)
