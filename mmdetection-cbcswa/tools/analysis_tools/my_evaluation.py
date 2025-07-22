import cv2
import os
import json
import pickle as pkl
# from mmdet.datasets.api_wrappers import COCO
import torch
import numpy as np
from scipy.optimize import linear_sum_assignment
from mmdet.core.bbox.iou_calculators import BboxDistanceMetric

# dp: 1306,2909,
def filter_anno(anno, img_info, cat_ids):
    x1, y1, w, h = anno['bbox']
    inter_w = max(0, min(x1 + w, img_info['width']) - max(x1, 0))
    inter_h = max(0, min(y1 + h, img_info['height']) - max(y1, 0))
    if inter_w * inter_h == 0:
        return True
    if anno['area'] <= 0 or w < 1 or h < 1:
        return True
    if anno['category_id'] not in cat_ids:
        return True

def flip_bboxes(pred_bboxes, flip_dir, img_shape):
    if flip_dir == 'horizontal':
            pred_bboxes[:, 0] = img_shape[1] - pred_bboxes[:, 0]
            pred_bboxes[:, 2] = img_shape[1] - pred_bboxes[:, 2]
            pred_bboxes[:, [0, 1, 2, 3]] = pred_bboxes[:, [2, 1, 0, 3]]
            # temp = pred_bboxes[:, 0] # 指针？？
            # pred_bboxes[:, 0] = pred_bboxes[:, 2]
            # pred_bboxes[:, 2] = temp
    elif flip_dir == 'vertical':
            pred_bboxes[:, 1] = img_shape[0] - pred_bboxes[:, 1]
            pred_bboxes[:, 3] = img_shape[0] - pred_bboxes[:, 3]
            pred_bboxes[:, [0, 1, 2, 3]] = pred_bboxes[:, [0, 3, 2, 1]]
    else:
        raise NotImplementedError(flip_dir)
    return pred_bboxes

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
    work_dir = '/home/zhangyan/mmdetection/work_dir/atss_swint_fpn_qls_swa_mtbc2/dp'
    pred_filepath = os.path.join(work_dir, 'data/new_data_23topk10000mtbc.pkl')
    # pred_filepath = '/home/zhangyan/data/RGBTDronePerson/sub_train_thermal.json'
    pred_file = open(pred_filepath, 'rb')
    # gt_jsonfile = open('/home/zhangyan/data/DroneVehicle/train_visible_shift.json', 'rb')
    gt_jsonfile = open('/home/zhangyan/data/RGBTDronePerson/sub_train_visible.json', 'rb')
    output_file = open(os.path.join(work_dir, 'dist_'+os.path.split(pred_filepath)[-1]), 'wb')

    pred_type = os.path.splitext(pred_filepath)[-1]
    if pred_type == '.json':
        preds = json.load(pred_file)
    elif pred_type == '.pkl':
        preds = pkl.load(pred_file)
    else:
        raise NotImplementedError(pred_type)

    gts = json.load(gt_jsonfile)
    metric = 'siwd'
    cat_ids = (0,1,2)

    dist_calculator = BboxDistanceMetric()
    images = gts['images']
    num_images = len(images)
    sim = torch.zeros((num_images,))
    img_ids = torch.arange(num_images)
    mask = torch.zeros((num_images,), dtype=torch.long)
    for i, img_info in enumerate(images):
        filename = img_info['file_name']
        img_id = img_info['id']
        # if filterout_dark(filename, 'dv'):
        #     continue
        gt_bboxes = []
        for j, anno in enumerate(gts['annotations']):
            if anno['image_id'] == i:
                x1, y1, w, h = anno['bbox']
                if filter_anno(anno, img_info, cat_ids):
                    continue
                bbox = torch.zeros((4,), device='cuda:0')
                bbox[0] = x1
                bbox[1] = y1
                bbox[2] = x1 + w
                bbox[3] = y1 + h
                gt_bboxes.append(bbox)
        if len(gt_bboxes) == 0:
            # print(f'{filename} with no gt.')
            continue
        gt_bboxes = torch.stack(gt_bboxes, dim=0)
        
        if pred_type == '.pkl':
            if filename not in preds['gt_bboxes'].keys():
                # print(f'{filename} not in preds\' image metas.')
                continue
            pred_bboxes = preds['gt_bboxes'][filename].clone()
            preds_imgmetas = preds['img_metas']
            img_meta = preds_imgmetas[filename]
            img_shape = img_meta['img_shape']
            scale_factor = img_meta['scale_factor'][0]
            flip_dir = img_meta['flip_direction'] if img_meta['flip'] else None

            if img_meta['flip']:
                pred_bboxes = flip_bboxes(pred_bboxes, flip_dir, img_shape)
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
                    if filter_anno(anno, img_info, cat_ids):
                        continue
                    bbox = torch.zeros((4,), device='cuda:0')
                    bbox[0] = x1
                    bbox[1] = y1
                    bbox[2] = x1 + w
                    bbox[3] = y1 + h
                    pred_bboxes.append(bbox)
            if len(pred_bboxes) == 0:
                # print(f'{filename} with no pred gt.')
                continue
            pred_bboxes = torch.stack(pred_bboxes, dim=0)
            scale_factor = 1.

        gt_bboxes = gt_bboxes * scale_factor
        sim_per_img = dist_calculator(gt_bboxes, pred_bboxes, mode=metric)
        dist_per_img = 1-sim_per_img
        dist_per_img_np = dist_per_img.cpu().detach().numpy()
        row_ind, col_ind = linear_sum_assignment(dist_per_img_np) # hungarian alg
        # import pdb; pdb.set_trace()
        dist_per_img_np = dist_per_img_np[row_ind, col_ind].mean()
        sim_per_img = gt_bboxes.new_tensor(1-dist_per_img_np)
        # dist_per_img = torch.max(dist_per_img, dim=1)[0]
        # dist_per_img = dist_per_img[~torch.isnan(dist_per_img)]
        if not torch.isnan(sim_per_img):
            sim[i] = sim_per_img
            # import pdb; pdb.set_trace()
            mask[i] = 1
        print(f'{i}/{num_images}', end='\r')
    mask = mask.bool()
    masked_sim = sim[mask]
    masked_img_ids = img_ids[mask]
    print(f'average {metric}: {masked_sim.mean()}')
    pkl.dump(dict(sim=masked_sim, img=masked_img_ids), output_file)
