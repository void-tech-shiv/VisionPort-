"""VisionPort Main Execution Script for PyCharm.

Press Shift+F10 (or click the green 'Run' button) to run this script in PyCharm.
This automatically generates:
  - 100 images dataset with annotations in data/audit/
  - Sample IDD dataset in data/idd/
  - Visual bounding box preview in docs/coco_preview_2.jpg
  - Statistical charts in docs/audit_charts.png
  - Comprehensive audit report in docs/audit_report.md
"""

import subprocess
import sys
from pathlib import Path


def run_step(script_name: str, description: str):
    print("=" * 60)
    print(f"[*] Step: {description} ({script_name})")
    print("=" * 60)
    script_path = Path(__file__).resolve().parent / script_name
    result = subprocess.run([sys.executable, str(script_path)])
    if result.returncode != 0:
        print(f"\n[!] Error running {script_name} (code: {result.returncode})")
        sys.exit(result.returncode)
    print()


def main():
    print("Starting VisionPort pipeline in PyCharm...\n")

    # 1. Sample IDD dataset
    run_step("make_sample_idd.py", "Creating synthetic sample IDD traffic dataset")

    # 2. 100 Audit images dataset
    run_step("make_audit_dataset.py", "Generating 100 audit images & COCO annotations")

    # 3. Audit dataset & generate reports
    run_step("audit_dataset.py", "Auditing dataset & generating charts and report")

    # 4. Explore COCO annotations & preview
    run_step("explore_coco.py", "Drawing bounding box visual preview")

    print("=" * 60)
    print("[SUCCESS] All images and documentation generated successfully!")
    print("=" * 60)
    print("Outputs created:")
    print("  -> Data folder : data/audit/images (100 images)")
    print("  -> Annotations : data/audit/annotations/instances.json")
    print("  -> IDD sample  : data/idd/images")
    print("  -> Docs report : docs/audit_report.md")
    print("  -> Docs chart  : docs/audit_charts.png")
    print("  -> Docs preview: docs/coco_preview_2.jpg\n")


if __name__ == "__main__":
    main()
