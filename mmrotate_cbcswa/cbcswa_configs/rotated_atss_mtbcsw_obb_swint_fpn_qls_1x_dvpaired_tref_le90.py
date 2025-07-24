_base_ = [
    # '../configs/_base_/schedules/schedule_1x.py',
    # '../configs/_base_/default_runtime.py',
    '../configs/rotated_retinanet/rotated_retinanet_obb_r50_fpn_1x_dota_le90.py'
]
angle_version = 'le90'
model = dict(
    type='RotatedRetinaNetMTBCSWOrac',
    backbone=dict(
        _delete_=True,
        type='SwinTransformer',
        pretrain_img_size=224, 
        embed_dims=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.2,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        with_cp=False,
        convert_weights=True,
        init_cfg=dict(type='Pretrained', checkpoint='/home/aaai2026_4269/ckpt/swin_tiny_patch4_window7_224.pth'),
        ),
    neck=dict(
        type='FPN',
        in_channels=[96, 192, 384, 768],
        out_channels=256,
        start_level=1,
        add_extra_convs='on_input',
        num_outs=5),
    bbox_head=dict(
        type='RotatedATSSQHead',
        num_classes=5,
        in_channels=256,
        assign_by_circumhbbox=None,
        anchor_generator=dict(
            type='RotatedAnchorGenerator',
            octave_base_scale=4,
            scales_per_octave=1,
            ratios=[1.0],
            strides=[8, 16, 32, 64, 128])),
    bc_head=dict(
        type='RotatedATSSQPreBCHead',
        num_classes=5,
        in_channels=256,
        stacked_convs=4,
        feat_channels=256,
        assign_by_circumhbbox=None,
        bc_cfg=None,
        # bc_cfg=dict(beta=1., 
        #             gamma=0.5,
        #             score='prob',
        #             sample_selection=['topk', 'at']),
        anchor_generator=dict(
            type='RotatedAnchorGenerator',
            octave_base_scale=4,
            scales_per_octave=1,
            ratios=[1.0],
            strides=[8, 16, 32, 64, 128]),
        bbox_coder=dict(
            type='DeltaXYWHAOBBoxCoder',
            angle_range=angle_version,
            norm_factor=None,
            edge_swap=True,
            proj_xy=True,
            target_means=(.0, .0, .0, .0, .0),
            target_stds=(1.0, 1.0, 1.0, 1.0, 1.0)),
        loss_cls=dict(
            type='FocalLoss',
            use_sigmoid=True,
            gamma=2.0,
            alpha=0.25,
            loss_weight=0.5),
        loss_bbox=dict(type='L1Loss', loss_weight=0.5),
            ),
    sw_align=True,
    train_cfg=dict(
        assigner=dict(
            _delete_=True,
            type='QLSObbAssigner',
            topk=9,
            alpha=0.8,
            angle_version=angle_version,
            iou_calculator=dict(type='RBboxOverlaps2D', mode='iou')),
        allowed_border=-1,
        pos_weight=-1,
        debug=False
            ),
    test_cfg=dict(
        nms_pre=2000,
        min_bbox_size=0,
        score_thr=0.05,
        nms=dict(iou_thr=0.1),
        max_per_img=2000))

dataset_type = 'DroneVehicleRPaired'
data_root = '/home/aaai2026_4269/data/DroneVehicle/'
img_norm_cfg = dict(
    mean_list=([161.05, 160.62, 159.68], [187.02, 187.02, 187.02]),
    std_list=([98.49, 98.22, 98.53], [74.67, 74.67, 74.67]), to_rgb=True)
train_pipeline = [
    dict(type='LoadImagePairFromFile', spectrals=('visible_cropped', 'thermal_cropped')),
    dict(type='LoadAnnotationPairs', with_bbox=True),
    dict(type='RResize', img_scale=(640, 512)),
    dict(
        type='RRandomFlip',
        flip_ratio=[0.25, 0.25, 0.25],
        direction=['horizontal', 'vertical', 'diagonal'],
        version=angle_version),
    dict(type='MultiNormalize', **img_norm_cfg),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes1', 'gt_labels1', 'gt_bboxes2', 'gt_labels2'],
         meta_keys=('filename', 'ori_filename', 
                    'ori_shape', 'img_shape', 'pad_shape', 'scale_factor', 
                    # 'ori_shape1', 'img_shape1', 'pad_shape1', 'scale_factor1', 
                    # 'ori_shape2', 'img_shape2', 'pad_shape2', 'scale_factor2',
                    'flip', 'flip_direction', 'img_norm_cfg'))
]
test_pipeline = [
    dict(type='LoadImagePairFromFile', spectrals=('visible_cropped', 'thermal_cropped')),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(640, 512),
        flip=False,
        transforms=[
            dict(type='RResize'),
            dict(type='MultiNormalize', **img_norm_cfg),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundle'),
            dict(type='Collect', keys=['img'])
        ])
]

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=8,
    train=dict(
        _delete_=True,
        type=dataset_type,
        ann_file1=data_root + 'train/visible_label_dota',
        ann_file2=data_root + 'train/thermal_label_dota',
        img_prefix=data_root + 'train/',
        pipeline=train_pipeline,
        version=angle_version),
    val=dict(
        _delete_=True,
        type=dataset_type,
        ann_file1=data_root + 'test/visible_label_dota',
        ann_file2=data_root + 'test/thermal_label_dota',
        img_prefix=data_root + 'test/',
        pipeline=test_pipeline,
        version=angle_version),
    test=dict(
        _delete_=True,
        type=dataset_type,
        ann_file1=data_root + 'test/visible_label_dota',
        ann_file2=data_root + 'test/thermal_label_dota',
        img_prefix=data_root + 'test/',
        pipeline=test_pipeline,
        version=angle_version))

optimizer = dict(_delete_=True, type='AdamW', lr=0.0001, betas=(0.9, 0.999), weight_decay=0.05,
                 paramwise_cfg=dict(custom_keys={'absolute_pos_embed': dict(decay_mult=0.),
                                                 'relative_position_bias_table': dict(decay_mult=0.),
                                                 'norm': dict(decay_mult=0.)}))
lr_config = dict(step=[16, 22])
runner = dict(type='EpochBasedRunner', max_epochs=24)

work_dir='work_dirs/rotated_atss_mtbcsw_obb_swins_fpn_qls_1x_dvpair_tref_le90'

# custom_hooks = [
#         dict(type='SetEpochInfoHook'),
#         dict(type='SetInnerIterInfoHook'),
#         dict(type='MTBCUpdateHook', momentum=0.0003),
#         dict(type='UpdateDataHook', save_path=work_dir+'/data',
#             # load_from=work_dir+'/data/new_data_13.pkl',
#             ),
# ]

# load_from = '/home/aaai2026_4269/ckpt/pretrained_reference_model_bchead_wtc_dvobb_tref.pth'
# resume_from = work_dir+'/epoch_15.pth'