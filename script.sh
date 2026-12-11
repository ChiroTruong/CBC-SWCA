pip install -r mmrotate_cbcswa/requirements_cbcswa.txt   # torch + mmcv-full, không có mmdet
pip install -v -e ./mmdetection_cbcswa --no-deps
pip install -v -e ./mmrotate_cbcswa --no-deps
pip install timm
pip install einops
pip install spconv
pip install gdown
gdown 1iwwbXu4mKZ7jZ7y3A26FyJ3bZl_x0I9h -O ckpt/swin_small_patch4_window7_224_22k.pth
mkdir data
gdown 16wBIbJNORWjeeiixpiKj1sbDV8V2H1Oi -O data/DroneVehicle_DOTA.tar.gz
tar -xf data/DroneVehicle_DOTA.tar.gz data/DroneVehicle_DOTA


