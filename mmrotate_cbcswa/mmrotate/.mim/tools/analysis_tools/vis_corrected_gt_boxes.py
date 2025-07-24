import torch
import pickle as pkl
import cv2
import os
import numpy as np
from mmrotate.core import obb2poly, bbox_flip

CLASSES = ('car', 'truck', 'bus', 'van', 'freight_car')
VERSION = 'le90'

def draw_box(img, bbox, thickness=1, mode='xywha', color='blue', version='oc'):
    if mode == 'xywha':
        poly = obb2poly(bbox.unsqueeze(0), version=version).squeeze()
        x1, y1, x2, y2, x3, y3, x4, y4 = int(poly[0]), int(poly[1]), int(poly[2]),\
         int(poly[3]), int(poly[4]), int(poly[5]), int(poly[6]), int(poly[7])
    else:
        x1, y1, x2, y2, x3, y3, x4, y4 = int(bbox[0]), int(bbox[1]), int(bbox[2]),\
         int(bbox[3]), int(bbox[4]), int(bbox[5]), int(bbox[6]), int(bbox[7])
    if color == 'blue':
        c = (255, 0, 0)
    elif color == 'green':
        c = (0, 255, 0)
    elif color == 'red':
        c = (0, 0, 255)
    else:
        c = color
    pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], np.int32)
    pts = pts.reshape((-1,1,2))
    img = cv2.polylines(img, [pts], True, c, thickness=thickness)
    return img

def img_metas_sort(e):
    return e['ori_filename']

if __name__ == '__main__':
    base_path = '/home/aaai2026_4269/mmrotate/work_dirs/rotated_atss_mtbcsw_obb_swins_fpn_qls_1x_dvshift_tref_le90/data'
    new_data_num = 2
    if new_data_num == 1:
        data_filename = 'new_data_0.pkl'
        data_file = open(os.path.join(base_path, data_filename), 'rb')
        new_data = pkl.load(data_file)

        save_path = os.path.join(base_path, os.path.splitext(data_filename)[0])
        if not os.path.exists(save_path):
            os.mkdir(save_path)

        gt_bboxes = new_data['gt_bboxes']
        img_metas = new_data['img_metas']
        num_images = len(img_metas)
        for i in range(num_images):
            filename = str(i+1).zfill(5)+'.jpg'
            if filename not in gt_bboxes.keys():
                print(f'{filename} not in new data.')
                continue
            bboxes = gt_bboxes[filename]
            img_meta = img_metas[filename]
            img = cv2.imread(img_meta['filename'][0])
            img_shape = img_meta['img_shape']
            img = cv2.resize(img, (img_shape[1], img_shape[0]))
            out_filename = os.path.join(save_path, img_meta['ori_filename'])
            if img_meta['flip']:
                bboxes = bbox_flip(bboxes, img_shape, img_meta['flip_direction'], version=VERSION)

            for bbox in bboxes:
                img = draw_box(img, bbox, mode='xywha', version=VERSION)
            cv2.imwrite(out_filename, img)
            print(f'{i}/{num_images}', end='\r')
    elif new_data_num == 2:
        data_filename1 = 'new_data_0.pkl'
        data_filename2 = 'new_data_22.pkl'
        data_file1 = open(os.path.join(base_path, data_filename1), 'rb')
        data_file2 = open(os.path.join(base_path, data_filename2), 'rb')
        new_data1 = pkl.load(data_file1)
        new_data2 = pkl.load(data_file2)

        save_path = os.path.join(base_path, 
                                 os.path.splitext(data_filename1)[0]+'+'+os.path.splitext(data_filename2)[0].split('_')[-1])
        if not os.path.exists(save_path):
            os.mkdir(save_path)

        gt_bboxes1 = new_data1['gt_bboxes']
        img_metas1 = new_data1['img_metas']
        gt_bboxes2 = new_data2['gt_bboxes']
        img_metas2 = new_data2['img_metas']
        # img_metas1.sort(key=img_metas_sort)
        # img_metas2.sort(key=img_metas_sort)
        num_images = len(img_metas1.keys())
        assert img_metas1.keys() == img_metas2.keys()
        i = 0
        for ori_filename in img_metas1.keys():
            bboxes1 = gt_bboxes1[ori_filename]
            bboxes2 = gt_bboxes2[ori_filename]
            img_meta1 = img_metas1[ori_filename]
            img_meta2 = img_metas2[ori_filename]
            img = cv2.imread(img_meta1['filename'][0])
            img_shape = img_meta1['img_shape']
            img = cv2.resize(img, (img_shape[1], img_shape[0]))
            out_filename = os.path.join(save_path, ori_filename)
            if img_meta1['flip']:
                bboxes1 = bbox_flip(bboxes1, img_shape, direction=img_meta1['flip_direction'], version=VERSION)
            if img_meta2['flip']:
                bboxes2 = bbox_flip(bboxes2, img_shape, direction=img_meta2['flip_direction'], version=VERSION)

            for bbox1, bbox2 in zip(bboxes1, bboxes2):
                img = draw_box(img, bbox1, mode='xywha', color='red', version=VERSION)
                img = draw_box(img, bbox2, mode='xywha', color='green', version=VERSION)
            cv2.imwrite(out_filename, img)
            i+=1
            print(f'{i}/{num_images}', end='\r')
