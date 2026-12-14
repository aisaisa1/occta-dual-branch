# PART 11: env_5080.sh plus the data roots on the mounted disk (/mnt/data_recovery is not mounted on this machine;
# the same read-only disk is at /media/aisya/Data). env_5080.sh itself is not edited.
source "$(dirname "${BASH_SOURCE[0]}")/../env_5080.sh"
export VRDD_DATA_ROOT="/media/aisya/Data/Dual Branch/data"
export VRDD_P1_ROOT="/media/aisya/Data/DOCO_5080/P1CACHE/P1"
