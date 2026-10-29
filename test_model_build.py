import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import sys
sys.path.insert(0, r"C:\Users\s2\cl try\DOCO\imagenet")
import torch
torch.use_deterministic_algorithms(True)
import torch
from robustbench.utils import load_model
from robustbench.model_zoo.enums import ThreatModel
from octta_methods import build_adaptation_model
from conf import cfg, load_cfg_from_args

sys.argv = ['test', '--cfg', r'C:\Users\s2\cl try\DOCO\imagenet\cfgs\ood_doco.yaml', '--data_dir', r'D:\datasets\DOCO',
    'CORRUPTION.ID_BENCHMARK', 'imagenet_c',
    'CORRUPTION.TYPE', "['gaussian_noise']",
    'CORRUPTION.SEVERITY', '[5]',
    'CORRUPTION.OOD_DATASET', 'places365',
    'CORRUPTION.NUM_EX', '5000',
    'CORRUPTION.NUM_OOD_SAMPLES', '5000',
    'TEST.BATCH_SIZE', '64',
    'OPTIM.DOCO_BETA', '0.5',
    'OPTIM.DOCO_PROMPT_NUM', '8',
    'OPTIM.DOCO_EMA_ALPHA', '0.999',
    'OPTIM.DOCO_GMM_POOL_SIZE', '512',
    'RNG_SEED', '1',
    'SAVE_DIR', r'D:\DOCO_ROUTING_AUDIT\runs',
]

cli_args = load_cfg_from_args('test')
print('Config loaded')

base_model = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR, cfg.CORRUPTION.DATASET, ThreatModel.corruptions).cuda()
print('Base model loaded')

model = build_adaptation_model(cfg, cli_args, base_model)
print('Adaptation model built')

print('Testing obtain_src_stat...')
model.obtain_src_stat(r'D:\datasets\DOCO', num_samples=300)
print('obtain_src_stat completed')