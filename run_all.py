"""VisionPort - Run complete data & docs pipeline.

Generates:
1. data/idd/ (sample images and annotations)
2. data/audit/ (100 images and annotations)
3. docs/audit_report.md & docs/audit_charts.png (audit analysis)
4. docs/coco_preview_2.jpg (visual bounding box preview)
"""
import subprocess
import sys
from pathlib import Path

def run_script(script_name: str):
    print(f"\n--- Running {script_name} ---")
    script_path = Path(__file__).parent / script_name
    result = subprocess.run([sys.executable, str(script_path)], capture_output=False)
    if result.returncode != 0:
        print(f"Error executing {script_name} (exit code {result.returncode})")
        sys.exit(result.returncode)

if __name__ == "__main__":
    run_script("make_sample_idd.py")
    run_script("make_audit_dataset.py")
    run_script("audit_dataset.py")
    run_script("explore_coco.py")
    print("\n All data and docs generated successfully!")
