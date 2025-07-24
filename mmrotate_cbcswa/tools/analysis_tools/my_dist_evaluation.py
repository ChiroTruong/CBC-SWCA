import cv2
import os
import os.path as osp
import glob
import json
import pickle as pkl
import numpy as np
# from mmdet.datasets.api_wrappers import COCO
import torch
from scipy.optimize import linear_sum_assignment
from mmrotate.core.bbox.iou_calculators import RBboxOverlaps2D
from mmrotate.core import poly2obb_np, norm_angle, bbox_flip, poly2obb_np

CLASSES = ('car', 'truck', 'bus', 'van', 'freight_car')
VERSION = 'le90'
# dp: 1306,2909,
# def filter_anno(anno, img_info, cat_ids):
#     x1, y1, w, h = anno['bbox']
#     inter_w = max(0, min(x1 + w, img_info['width']) - max(x1, 0))
#     inter_h = max(0, min(y1 + h, img_info['height']) - max(y1, 0))
#     if inter_w * inter_h == 0:
#         return True
#     if anno['area'] <= 0 or w < 1 or h < 1:
#         return True
#     if anno['category_id'] not in cat_ids:
#         return True


def load_annotations(ann_folder):
    """
        Args:
            ann_folder: folder that contains DOTA v1 annotations txt files
    """
    cls_map = {c: i
                for i, c in enumerate(CLASSES)
                }  # in mmdet v2.0 label is 0-based
    ann_files = glob.glob(ann_folder + '/*.txt')
    data_infos = []
    if not ann_files:  # test phase
        ann_files = glob.glob(ann_folder + '/*.jpg')
        for ann_file in ann_files:
            data_info = {}
            img_id = osp.split(ann_file)[1][:-4]
            img_name = img_id + '.jpg'
            data_info['filename'] = img_name
            data_info['ann'] = {}
            data_info['ann']['bboxes'] = []
            data_info['ann']['labels'] = []
            data_infos.append(data_info)
    else:
        for ann_file in ann_files:
            data_info = {}
            img_id = osp.split(ann_file)[1][:-4]
            img_name = img_id + '.jpg'
            data_info['filename'] = img_name
            data_info['ann'] = {}
            gt_bboxes = []
            gt_labels = []
            gt_polygons = []
            gt_bboxes_ignore = []
            gt_labels_ignore = []
            gt_polygons_ignore = []

            with open(ann_file) as f:
                s = f.readlines()
                for si in s:
                    bbox_info = si.split()
                    poly = np.array(bbox_info[:8], dtype=np.float32)
                    try:
                        x, y, w, h, a = poly2obb_np(poly, VERSION)
                    except:  # noqa: E722
                        continue
                    cls_name = bbox_info[8]
                    difficulty = int(bbox_info[9])
                    label = cls_map[cls_name]

                    gt_bboxes.append([x, y, w, h, a])
                    gt_labels.append(label)
                    gt_polygons.append(poly)
            
            if gt_bboxes:
                data_info['ann']['bboxes'] = np.array(
                    gt_bboxes, dtype=np.float32)
                data_info['ann']['labels'] = np.array(
                    gt_labels, dtype=np.int64)
                data_info['ann']['polygons'] = np.array(
                    gt_polygons, dtype=np.float32)
            else:
                data_info['ann']['bboxes'] = np.zeros((0, 5),
                                                        dtype=np.float32)
                data_info['ann']['labels'] = np.array([], dtype=np.int64)
                data_info['ann']['polygons'] = np.zeros((0, 8),
                                                        dtype=np.float32)

            if gt_polygons_ignore:
                data_info['ann']['bboxes_ignore'] = np.array(
                    gt_bboxes_ignore, dtype=np.float32)
                data_info['ann']['labels_ignore'] = np.array(
                    gt_labels_ignore, dtype=np.int64)
                data_info['ann']['polygons_ignore'] = np.array(
                    gt_polygons_ignore, dtype=np.float32)
            else:
                data_info['ann']['bboxes_ignore'] = np.zeros(
                    (0, 5), dtype=np.float32)
                data_info['ann']['labels_ignore'] = np.array(
                    [], dtype=np.int64)
                data_info['ann']['polygons_ignore'] = np.zeros(
                    (0, 8), dtype=np.float32)

            data_infos.append(data_info)

    return data_infos

def filterout_dark(filename, dataset='dv'):
    if dataset == 'dv':
        dark_files = list(range(7,106)) + list(range(109,123)) + list(range(129,213)) \
         + list(range(815,844)) + list(range(971,975)) + list(range(986,997)) + list(range(1046,1055)) \
          + list(range(1310,1318)) + [1346,1350,1351] + list(range(1381,1397)) + list(range(1497,1500)) \
           + list(range(1681,1728)) + list(range(1763,1773)) + list(range(1841,1859)) + list(range(2190,2193)) \
            + list(range(2201,2204)) + list(range(2704,2712)) + list(range(2791,2802)) + list(range(2818,2826)) \
             + list(range(2857,2864)) + [2923] + list(range(2997,3049)) + list(range(3176,3211)) + list(range(5125,5143)) \
              + list(range(5169,5195)) + list(range(5215,5242)) + list(range(5279,5283)) + list(range(5366,5390)) \
              + [9841,9850,9853,9858,9860,9862,9869,9870,9873,9886,9888,9889,9892,9893,9895,9899,9903,9906,9907,9908] \
              + [9931,9946,9958,9961,9964,9965,9979,9985,9990,9998] + list(range(10000,10004)) + [10005,10006,10009] \
              + [10011,10012,10025,10027,10037,10038,10041,10050,10055,10056,10057,10064,10066,10068,10069]
    else:
        dark_files = []
    filename = os.path.splitext(filename)[0]
    if int(filename) in dark_files:
        return True
    else:
        return False


if __name__ == '__main__':
    data_dir = '/home/aaai2026_4269/data/DroneVehicle'
    work_dir = '/home/aaai2026_4269/mmrotate/work_dirs/rotated_atss_mtbcsw_obb_swins_fpn_qls_1x_dv_tref_le90'
    # prediction
    pred_filepath = os.path.join(work_dir, 'data/new_data_23.pkl')
    pred_file = open(pred_filepath, 'rb')
    split = 'train'
    # original
    # pred_filepath = data_dir+f'/{split}/thermal_shift_label_dota'

    output_path = os.path.join(work_dir, 'dist_'+split+'_'+os.path.splitext(os.path.split(pred_filepath)[-1])[0]+'.pkl')

    # gt_jsonfile = open('/home/aaai2026_4269/data/DroneVehicle/train/train_visible_cropped.json', 'rb')
    gtfile_path = data_dir+f'/{split}/visible_label_dota'

    num_classes = len(CLASSES)

    pred_type = os.path.splitext(pred_filepath)[-1]
    if pred_type == '.json':
        preds = json.load(pred_file)
    elif pred_type == '.pkl':
        preds = pkl.load(pred_file)
    else:
        preds = load_annotations(pred_filepath)

    # gts = json.load(gt_jsonfile)
    gts = load_annotations(gtfile_path)
    metric = 'iou'
    # cat_ids = (0,)

    dist_calculator = RBboxOverlaps2D()
    num_images = len(gts)
    sim = torch.zeros((num_images,))
    img_ids = torch.zeros((num_images,))
    mask = torch.zeros((num_images,), dtype=torch.long)
    dark_mask = torch.zeros((num_images,), dtype=torch.long)
    for i, anno_per_img in enumerate(gts):
        filename = anno_per_img['filename']
        img_id = int(filename[:-4]) - 1
        if filterout_dark(filename):
            dark_mask[i] = 1

        gt_bboxes = torch.from_numpy(anno_per_img['ann']['bboxes']).to(device='cuda')
        gt_labels = torch.from_numpy(anno_per_img['ann']['labels']).to(device='cuda')
        if len(gt_bboxes) == 0:
            # print(f'{filename} with no gt.')
            continue
        
        if pred_type == '.pkl':
            if filename not in preds['gt_bboxes'].keys():
                print(f'{filename} not in preds\' image metas.')
                continue
            pred_bboxes = preds['gt_bboxes'][filename].clone()
            pred_labels = preds['gt_labels'][filename].clone()
            img_meta = preds['img_metas'][filename]
            img_shape = img_meta['img_shape']
            scale_factor = img_meta['scale_factor'][0]
            if img_meta['flip']:
                flip_dir = img_meta['flip_direction']
                pred_bboxes = bbox_flip(pred_bboxes, img_shape, flip_dir, version=VERSION)
            # import pdb; pdb.set_trace()
        elif pred_type == '.json':
            # pred type
            # TODO: consider the category
            # pred_bboxes = []
            # for pred in preds:
            #     if pred['image_id'] == img_id:
            #         pred_bbox = torch.tensor(pred['bbox'])
            #         pred_bboxes.append(pred_bbox)
            # pred_bboxes = torch.stack(pred_bboxes, dim=0)

            # anno type
            pred_bboxes = []
            for j, pred in enumerate(preds['annotations']):
                if pred['image_id'] == i:
                    x1, y1, w, h = pred['bbox']
                    bbox = torch.zeros((4,), device='cuda:0')
                    bbox[0] = x1
                    bbox[1] = y1
                    bbox[2] = x1 + w
                    bbox[3] = y1 + h
                    pred_bboxes.append(bbox)
            if len(pred_bboxes) == 0:
                print(f'{filename} with no pred gt.')
                continue
            pred_bboxes = torch.stack(pred_bboxes, dim=0)
            scale_factor = 1.
        else:
            for pred in preds:
                pred_img_id = int(pred['filename'][:-4]) - 1
                if pred_img_id == img_id:
                    break
            pred_bboxes = torch.from_numpy(pred['ann']['bboxes']).to(device='cuda')
            pred_labels = torch.from_numpy(pred['ann']['labels']).to(device='cuda')
            scale_factor = 1.
        sim_per_img = 0
        cnt = 0
        # import pdb; pdb.set_trace()
        for k in range(num_classes):
            gt_idxes = gt_labels == k
            gt_bboxes_k = gt_bboxes[gt_idxes, :] * scale_factor
            if gt_bboxes_k.size(0) > 0:
                pred_idxes = pred_labels == k
                pred_bboxes_k = pred_bboxes[pred_idxes, :]
                if pred_bboxes_k.size(0) > 0:
                    sim_per_img_k = dist_calculator(pred_bboxes_k, gt_bboxes_k, mode=metric, version=VERSION)
                    sim_per_img_k_np = sim_per_img_k.cpu().detach().numpy()
                    row_ind, col_ind = linear_sum_assignment(sim_per_img_k_np, maximize=True) # hungarian alg
                    sim_per_img_k_np = sim_per_img_k_np[row_ind, col_ind].mean()
                    sim_per_img_k = torch.tensor(sim_per_img_k_np).to(device='cuda')
                else:
                    sim_per_img_k = torch.tensor(0.).to(device='cuda')
                cnt += 1
                sim_per_img += sim_per_img_k
        sim_per_img = sim_per_img / cnt
        if not torch.isnan(sim_per_img):
            sim[i] = sim_per_img
            mask[i] = 1
            img_ids[i] = img_id

        print(f'{i}/{num_images}', end='\r')
    print('\n')
    mask = mask.bool()
    masked_sim = sim[mask]
    masked_img_ids = img_ids[mask]
    print(f'average {metric}: {masked_sim.mean()}')
    dark_mask = dark_mask.bool()
    dark_mask = sim[dark_mask]
    print(f'dark scene average {metric}: {dark_mask.mean()}')

    output_file = open(output_path, 'wb')
    pkl.dump(dict(sim=masked_sim, img=masked_img_ids), output_file)
