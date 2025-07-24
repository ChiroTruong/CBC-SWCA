import pickle as pkl
import torch
import shutil
import os


if __name__ == '__main__':
    sets = ('train', 'test')
    for s in sets:
        file = open(f'dist_{s}_thermal_label_dota.pkl', 'rb')
        dist_per_img = pkl.load(file)

        img_info = dist_per_img['img']
        dist = dist_per_img['sim']
        shift_idx = dist<dist.mean() - dist.var()
        shift_dist = dist[shift_idx]
        shift_img_info = img_info[shift_idx]

        if not os.path.exists(f'{s}/thermal_shift_label_dota'):
            os.mkdir(f'{s}/thermal_shift_label_dota')
        if not os.path.exists(f'{s}/visible_shift_label_dota'):
            os.mkdir(f'{s}/visible_shift_label_dota')

        for i in range(shift_img_info.size(0)):
            img_id = int(shift_img_info[i])
            txt_name = str(img_id + 1).zfill(5) + '.txt'
            shutil.copy(f'{s}/thermal_label_dota/{txt_name}', f'{s}/thermal_shift_label_dota/{txt_name}')
            shutil.copy(f'{s}/visible_label_dota/{txt_name}', f'{s}/visible_shift_label_dota/{txt_name}')

