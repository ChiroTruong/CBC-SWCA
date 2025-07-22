import json
import shutil
import cv2
import os

def draw(json_path, outpath, image_path, predictions=False, gt_jsonfile=None, color=(255, 0, 0), line_width=1):
    if not os.path.exists(outpath):
        os.mkdir(outpath)
    if not os.path.exists(os.path.join(outpath, image_path.split('/')[-1])):
        os.mkdir(os.path.join(outpath, image_path.split('/')[-1]))

    json_file = open(json_path)
    infos = json.load(json_file)
    n = len(infos)
    if predictions:
        assert gt_jsonfile is not None
        with open(gt_jsonfile, 'r') as f:
            annos = json.load(f)
        img_dict = get_image_dict(annos, 'id2name')
        img_ids = img_dict.keys()
        bboxes = [[] for _ in range(len(img_ids))]
        for i in range(n):
            info = infos[i]
            img_id = info["image_id"]
            if info["score"] > 0.1:
                bboxes[img_id].append(info["bbox"])   
        
        for img_id in range(len(img_ids)):
            filename = img_dict[img_id]
            img_path = os.path.join(image_path, filename+'.jpg')
            assert os.path.exists(img_path)
            img = cv2.imread(img_path)
            for bbox in bboxes[img_id]:
                img = draw_box(img, bbox, color, thickness=line_width)
            img_name = os.path.join(outpath, image_path.split('/')[-1], filename+'.jpg')
            print(img_name)
            cv2.imwrite(img_name, img)
    else:
        images = infos["images"]
        annos = infos["annotations"]
        assert len(images) == len(images)
        for i in range(len(images)):
            im_id = images[i]["id"]
            im_path = image_path + "/" + images[i]["file_name"]
            img = cv2.imread(im_path)
            for j in range(len(annos)):
                if annos[j]["image_id"] == im_id:
                    img = draw_box(img, annos[j]["bbox"], color, thickness=line_width)
                    img_name = os.path.join(outpath, image_path.split('/')[-1], images[i]["file_name"])
                    cv2.imwrite(img_name, img)
                print(img_name)

            print(i)


def draw_box(img, bbox, color=(255, 0, 0), thickness=1):
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    x2, y2 = x + w, y + h
    img = cv2.rectangle(img, (x, y), (x2, y2), color, thickness=thickness)
    return img

def get_image_dict(annos, mode='name2id'):
    img_infos = annos["images"]
    img_dict = dict()
    for img_info in img_infos:
        img_name = os.path.splitext(img_info['file_name'])[0]
        if mode == 'name2id':
            img_dict[img_name] = img_info['id']
        elif mode == 'id2name':
            img_dict[img_info['id']] = img_name
    return img_dict

if __name__ == "__main__":
    # exp_path = '/home/zhangyan/mmdetection/work_dir/atss_swins_fpn_qls/dp'
    exp_path = '/home/zhangyan/data/RGBTDronePerson'
    data_path = '/home/zhangyan/data/RGBTDronePerson'
    # json_path = os.path.join(exp_path, 'baseline_t2v.bbox.json')
    gt_json_path = '/home/zhangyan/data/RGBTDronePerson/val_thermal.json'
    # json_path = '/home/zhangyan/mmdetection/atss_swin_qls_vv.bbox.json'
    out_path = os.path.join(exp_path, 'vis') #结果放的地址
    # out_path = os.path.join(data_path, 'labeled_train_img')

    image_path = os.path.join(data_path, 'val/visible')
    # image_path = out_path + '/visible'
    draw(gt_json_path, out_path, image_path, color=(6, 166, 249), predictions=False, gt_jsonfile=gt_json_path, line_width=1) # (B,G,R)
    # draw(json_path, out_path, image_path, color=(249, 89, 6), predictions=False)
