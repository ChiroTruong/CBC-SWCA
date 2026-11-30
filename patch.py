"""Patch a pristine CBC-SWCA checkout so that it imports and trains.
Idempotent: safe to run more than once.

usage:  python patch_cbcswa.py [path/to/CBC-SWCA]      (default: current dir)

Fixes (all are packaging bugs in the released repo, not environment issues):
 1. mmdetection_cbcswa: __all__ lists names that do not exist (ATSSKD, MyATSS)
    and a missing comma glues 'NOAAPair' + 'VTUAVdet' together.
 2. mmrotate_cbcswa registers TwoStreamResNet / C2FormerResNet which the mmdet
    fork already registers (same registry) -> "already registered" error.
 3. mmrotate_cbcswa imports two CSL heads whose files are absent. No CBC config
    uses them, so the imports are commented out.
 4. mmrotate_cbcswa has no requirements/ folder, so `pip install -e .` fails.
    The folder is copied from mmdetection_cbcswa.
"""
import os
import re
import shutil
import sys

root = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else '.')
det = os.path.join(root, 'mmdetection_cbcswa')
rot = os.path.join(root, 'mmrotate_cbcswa')
assert os.path.isdir(det) and os.path.isdir(rot), f'run from CBC-SWCA root (got {root})'


def edit(path, fn, label):
    s = open(path, newline='', encoding='utf8').read()
    new = fn(s)
    if new != s:
        open(path, 'w', newline='', encoding='utf8').write(new)
        print('patched ', label)
    else:
        print('ok      ', label, '(nothing to change)')


# 1a. undefined names in detectors __all__
edit(os.path.join(det, 'mmdet/models/detectors/__init__.py'),
     lambda s: s.replace("'Mask2Former', 'ATSSKD', 'MyATSS',", "'Mask2Former',"),
     'mmdet detectors/__init__.py  (ATSSKD, MyATSS)')

# 1b. missing comma in datasets __all__
edit(os.path.join(det, 'mmdet/datasets/__init__.py'),
     lambda s: re.sub(r"'NOAAPair'([ \t]*\r?\n)", r"'NOAAPair',\1", s),
     'mmdet datasets/__init__.py   (missing comma)')

# 2. duplicate registrations
for rel, cls in [('mmrotate/models/backbones/ts_resnet.py', 'TwoStreamResNet'),
                 ('mmrotate/models/backbones/c2former_resnet.py', 'C2FormerResNet'),
                 ('mmrotate/datasets/pipelines/loading.py', 'LoadImagePairFromFile'),
                 ('mmrotate/datasets/pipelines/multispectral_transforms.py', 'MultiNormalize')]:
    edit(os.path.join(rot, rel),
         lambda s, c=cls: re.sub(r'@ROTATED_\w+\.register_module\([^)]*\)[ \t]*\r?\n(class ' + c + r'\b)', r'\1', s),
         f'mmrotate {rel}  ({cls})')

# 3. CSL heads (files missing, unused by CBC configs)
def comment_csl(s):
    out = []
    for line in s.split('\n'):
        if re.match(r'\s*from \.csl_rotated_(fcos|retina)_head import', line):
            line = '# ' + line
        out.append(line)
    s = '\n'.join(out)
    s = s.replace("'CSLRRetinaHead',", "").replace("'CSLRFCOSHead',", "")
    return s
dh = os.path.join(rot, 'mmrotate/models/dense_heads')
if not (os.path.isfile(os.path.join(dh, 'csl_rotated_fcos_head.py')) and
        os.path.isfile(os.path.join(dh, 'csl_rotated_retina_head.py'))):
    edit(os.path.join(dh, '__init__.py'), comment_csl,
         'mmrotate dense_heads/__init__.py  (CSL imports)')
else:
    print('ok       CSL head files exist, imports left as they are')

# 4. requirements folder for mmrotate
src, dst = os.path.join(det, 'requirements'), os.path.join(rot, 'requirements')
if not os.path.isdir(dst):
    shutil.copytree(src, dst)
    print('copied   requirements/ -> mmrotate_cbcswa/requirements')
else:
    print('ok       mmrotate_cbcswa/requirements exists')
print('done')
