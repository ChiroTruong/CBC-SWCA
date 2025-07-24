import torch
import pickle as pkl
import cv2
import os


def draw_box(img, bbox, thickness=1, mode='xyxy', color='blue'):
    if mode == 'xyxy':
        x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    else:
        x1, y1, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        x2, y2 = x1 + w, y1 + h
    if color == 'blue':
        c = (255, 0, 0)
    elif color == 'green':
        c = (0, 255, 0)
    elif color == 'red':
        c = (0, 0, 255)
    else:
        c = color
    img = cv2.rectangle(img, (x1, y1), (x2, y2), c, thickness=thickness)
    return img

if __name__ == '__main__':
    base_path = '../../work_dir/atss_swins_fpn_qls_swa_mtbc/noaa/data'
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
        i = 0
        num_images = len(img_metas)
        for img_meta in img_metas:
            bboxes = gt_bboxes[img_meta['ori_filename']]
            img = cv2.imread(img_meta['filename'][0])
            img_shape = img_meta['img_shape']
            img = cv2.resize(img, (img_shape[1], img_shape[0]))
            out_filename = os.path.join(save_path, img_meta['ori_filename'])
            for bbox in bboxes:
                if img_meta['flip']:
                    if img_meta['flip_direction'] == 'horizontal':
                        bbox[0] = img_shape[1] - bbox[0]
                        bbox[2] = img_shape[1] - bbox[2]
                        bbox[[0, 1, 2, 3]] = bbox[[2, 1, 0, 3]]
                    elif img_meta['flip_direction'] == 'vertical':
                        bbox[1] = img_shape[0] - bbox[1]
                        bbox[3] = img_shape[0] - bbox[3]
                        bbox[[0, 1, 2, 3]] = bbox[[0, 3, 2, 1]]
                    else:
                        raise NotImplementedError()
                img = draw_box(img, bbox, mode='xyxy')
            # if img_meta['ori_filename'] == '01306.jpg':
            #     import pdb; pdb.set_trace()
            cv2.imwrite(out_filename, img)
            i+=1
            print(f'{i}/{num_images}\r')
    elif new_data_num == 2:
        data_filename1 = 'new_data_tgt.pkl'
        data_filename2 = 'new_data_23.pkl'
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

            for bbox1, bbox2 in zip(bboxes1, bboxes2):
                if img_meta1['flip']:
                    if img_meta1['flip_direction'] == 'horizontal':
                        bbox1[0] = img_shape[1] - bbox1[0]
                        bbox1[2] = img_shape[1] - bbox1[2]
                    elif img_meta1['flip_direction'] == 'vertical':
                        bbox1[1] = img_shape[0] - bbox1[1]
                        bbox1[3] = img_shape[0] - bbox1[3]
                    else:
                        raise NotImplementedError()
                if img_meta2['flip']:
                    if img_meta2['flip_direction'] == 'horizontal':
                        bbox2[0] = img_shape[1] - bbox2[0]
                        bbox2[2] = img_shape[1] - bbox2[2]
                    elif img_meta2['flip_direction'] == 'vertical':
                        bbox2[1] = img_shape[0] - bbox2[1]
                        bbox2[3] = img_shape[0] - bbox2[3]
                    else:
                        raise NotImplementedError()
                img = draw_box(img, bbox1, mode='xyxy', color='red')
                img = draw_box(img, bbox2, mode='xyxy', color='green')
            cv2.imwrite(out_filename, img)
            i+=1
            print(f'{i}/{num_images}', end='\r')
