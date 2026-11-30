pip install -r mmrotate_cbcswa/requirements_cbcswa.txt   # torch + mmcv-full, không có mmdet
pip install -v -e ./mmdetection_cbcswa --no-deps
pip install -v -e ./mmrotate_cbcswa --no-deps
python -c "import mmdet, mmrotate; print('ok', mmdet.__file__)"
cd mmrotate_cbcswa
python tools/train.py cbcswa_configs/rotated_atss_f_obb_swins_fpn_qls_1x_dv_tref_le90.py
