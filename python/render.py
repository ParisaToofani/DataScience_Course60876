# -*- coding: utf-8 -*-
"""
Created on Fri Feb  6 13:30:01 2026

@author: HIPAD155
"""

import subprocess

from pathlib import Path

qmd_path = Path(r"E:\Users\HIPAD155\Desktop\lab1\python\lab1_PT.qmd")  # <-- change to your .qmd filename

p = subprocess.run(["quarto", "render", qmd_path], text=True , capture_output=True)

print("RETURN CODE:", p.returncode)
print("STDOUT:\n", p.stdout)
print("STDERR:\n", p.stderr)

p.check_returncode()