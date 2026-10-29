"""Configuration for the native KMeans routing audit across all OCTTA benchmark datasets."""

# ImageNet-C corruptions (15)
IMAGENET_C_CORRUPTIONS = [
    'gaussian_noise',
    'shot_noise',
    'impulse_noise',
    'defocus_blur',
    'glass_blur',
    'motion_blur',
    'zoom_blur',
    'snow',
    'frost',
    'fog',
    'brightness',
    'contrast',
    'elastic_transform',
    'pixelate',
    'jpeg_compression',
]

# LAION-C corruptions (6)
LAION_C_CORRUPTIONS = [
    'mosaic',
    'vertical_lines',
    'glitched',
    'luminance',
    'geometric_shapes',
    'sticker',
]

# OOD datasets (6)
OOD_DATASETS = [
    'places365',
    'textures',
    'inaturalist',
    'sun',
    'ninco_ood_classes',
    'ssb-hard',
]

# ImageNet-C: 15 corruptions × 6 OOD datasets = 90 combinations
# Severity 5, OOD ratio 0.5 (5000 ID, 5000 OOD)
IMAGENET_C_CONFIG = {
    'id_benchmark': 'imagenet_c',
    'severity': 5,
    'num_id': 5000,
    'num_ood': 5000,
    'ood_ratio': 0.5,
}

# LAION-C: 6 corruptions × 6 OOD datasets = 36 combinations
# Severity 3, benchmark-native OOD ratio (5000 ID, 5000 OOD)
LAION_C_CONFIG = {
    'id_benchmark': 'laion_c',
    'severity': 3,
    'num_id': 5000,
    'num_ood': 5000,
    'ood_ratio': 1.0,  # benchmark-native (5000/5000)
}

# Total: 90 + 36 = 126 combinations

# DOCO config
DOCO_CONFIG = {
    'model_arch': 'Standard_VITB',
    'batch_size': 64,
    'doco_beta': 0.5,
    'doco_prompt_num': 8,
    'doco_ema_alpha': 0.999,
    'doco_gmm_pool_size': 512,
    'rng_seed': 1,
}

# Output directory
# SEMUA keluaran audit (runs, cache, progress, laporan) berada di satu root di drive D
# agar drive C (sistem + repo) tidak menampung artefak besar.
# Layoutnya identik dengan layout lama di repo:
#   <OUTPUT_ROOT>\runs\      -> <combo_id>_state.json, audit_summary.json, log DOCO
#   <OUTPUT_ROOT>\cache\     -> <combo_id>_cache.npz / _meta.jsonl / _prompts.npy
#   <OUTPUT_ROOT>\progress\  -> progress.json, events.jsonl, logs\, summaries\
OUTPUT_ROOT = r'D:\DOCO_ROUTING_AUDIT'
OUTPUT_DIR = OUTPUT_ROOT  # nama lama, dipertahankan agar kode lama tetap konsisten
DATA_DIR = r'D:\datasets\DOCO'
CFG_PATH = r'C:\Users\s2\cl try\DOCO\imagenet\cfgs\ood_doco.yaml'


def get_all_combinations():
    """Return list of all (benchmark, corruption, ood_dataset) combinations."""
    combinations = []
    
    # ImageNet-C
    for corruption in IMAGENET_C_CORRUPTIONS:
        for ood in OOD_DATASETS:
            combinations.append({
                'benchmark': 'imagenet_c',
                'corruption': corruption,
                'ood_dataset': ood,
                'severity': IMAGENET_C_CONFIG['severity'],
                'num_id': IMAGENET_C_CONFIG['num_id'],
                'num_ood': IMAGENET_C_CONFIG['num_ood'],
            })
    
    # LAION-C
    for corruption in LAION_C_CORRUPTIONS:
        for ood in OOD_DATASETS:
            combinations.append({
                'benchmark': 'laion_c',
                'corruption': corruption,
                'ood_dataset': ood,
                'severity': LAION_C_CONFIG['severity'],
                'num_id': LAION_C_CONFIG['num_id'],
                'num_ood': LAION_C_CONFIG['num_ood'],
            })
    
    return combinations


def get_combination_id(combo):
    """Generate unique ID for a combination."""
    return f"{combo['benchmark']}_{combo['corruption']}_{combo['ood_dataset']}_sev{combo['severity']}"