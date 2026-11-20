"""Run the SM harness (run_sm8.py: arms A0, PO_LR, PO_LR_ALL, PS_LR, ...) on a LAION-C stream.
Usage: python -B -m research_integration.laion_c.run_sm_laion --stream places365 --run A0 --seed 1 --tag L_main --domain-index 0
P1 reference cache: E:/DOCO_PREPROCESSING/LAION_P1/P1/<stream> (built by laion_c/run_p1.py)."""
import os
import runpy
os.environ["SM_P1ROOT"] = r"E:\DOCO_PREPROCESSING\LAION_P1\P1"
from research_integration.laion_c import sm_patch  # noqa: E402,F401
runpy.run_module("research_integration.strong_method.run_sm8", run_name="__main__", alter_sys=True)
