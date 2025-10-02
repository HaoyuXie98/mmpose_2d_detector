_base_ = ["../../../../_base_/default_runtime.py"]


used_data_keys=[
        "1", "2", "3", "4", "5", "6", "7", "8", "9", "10",
        "11", "12", "13", "14", "15", "16", "17", "18", "19", "20",
        "21", "22", "23", "24", "25", "26", "27", "28", "29", "30",
        "31", "32", "33", "34", "35", "36", "37", "38", "39", "40",
        "41", "42", "43", "44",
        "sternum",
        "rshoulder",
        "lshoulder",
        "r_lelbow",
        "l_lelbow",
        "r_melbow",
        "l_melbow",
        "r_lwrist",
        "l_lwrist",
        "r_mwrist",
        "l_mwrist",
        "r_ASIS",
        "l_ASIS",
        "r_PSIS",
        "l_PSIS",
        "r_knee",
        "l_knee",
        "r_mknee",
        "l_mknee",
        "r_ankle",
        "l_ankle",
        "r_mankle",
        "l_mankle",
        "r_5meta",
        "l_5meta",
        "r_toe",
        "l_toe",
        "r_big_toe",
        "l_big_toe",
        "l_calc",
        "r_calc",
        "C7",
        "L2",
        "T11",
        "T6",
    ]

# runtime
train_cfg = dict(max_epochs=30, val_interval=3)

# optimizer
optim_wrapper = dict(
    optimizer=dict(
        type="Adam",
        lr=5e-4,
        weight_decay=1e-4,
    )
)

# learning policy
param_scheduler = [
    dict(
        type="LinearLR", begin=0, end=500, start_factor=0.001, by_epoch=False
    ),  # warm-up
    dict(
        type="MultiStepLR",
        begin=0,
        end=30,
        milestones=[14, 20],
        gamma=0.1,
        by_epoch=True,
    ),
]

# automatically scaling LR based on the actual training batch size
auto_scale_lr = dict(base_batch_size=512)

# hooks
default_hooks = dict(
    checkpoint=dict(save_best="at0.05_/PCK", rule="greater", max_keep_ckpts=2)
)

# codec settings
codec = dict(
    type="MSRAHeatmap",
    input_size=(288, 384),
    heatmap_size=(72, 96),
    sigma=3,
    unbiased=True,
)

# model settings
model = dict(
    type="TopdownPoseEstimator",
    data_preprocessor=dict(
        type="PoseDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
    ),
    backbone=dict(
        type="HRNet",
        in_channels=3,
        frozen_stages=2,  # Freeze all 4 stages (entire backbone)
        extra=dict(
            stage1=dict(
                num_modules=1,
                num_branches=1,
                block="BOTTLENECK",
                num_blocks=(4,),
                num_channels=(64,),
            ),
            stage2=dict(
                num_modules=1,
                num_branches=2,
                block="BASIC",
                num_blocks=(4, 4),
                num_channels=(48, 96),
            ),
            stage3=dict(
                num_modules=4,
                num_branches=3,
                block="BASIC",
                num_blocks=(4, 4, 4),
                num_channels=(48, 96, 192),
            ),
            stage4=dict(
                num_modules=3,
                num_branches=4,
                block="BASIC",
                num_blocks=(4, 4, 4, 4),
                num_channels=(48, 96, 192, 384),
            ),
        ),
        init_cfg=dict(
            type="Pretrained",
            checkpoint="/data/hxie3/ckpts/hrnet/"
            "td-hm_hrnet-w48_dark-8xb32-210e_coco-384x288-39c3c381_20220916.pth",
            prefix="backbone",
        ),
    ),
    head=dict(
        type="HeatmapHead",
        in_channels=48,
        out_channels=len(used_data_keys),
        deconv_out_channels=None,
        loss=dict(type="KeypointMSELoss", use_target_weight=True),
        decoder=codec,
    ),
    test_cfg=dict(
        flip_test=True,
        flip_mode="heatmap",
        shift_heatmap=True,
    ),
)


dataset_type = "InfinityDataset"
data_mode = "topdown"
data_root = "/data/swap/GenHMR2.0/GenHMR/genhmr_data/train/bedlam/"

# dataset_bedlam_train = dict(
#     type=dataset_type,
#     data_root=data_root,
#     data_mode=data_mode,
#     ann_file="annotations_train_corrected.json",
#     data_prefix=dict(img="extracted_images/"),
#     pipeline=[],
#     used_data_keys=used_data_keys,
# )

# pipelines
train_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="RandomFlip", direction="horizontal"),
    dict(type="RandomHalfBody"),
    dict(type="RandomBBoxTransform"),
    dict(type="TopdownAffine", input_size=codec["input_size"]),
    dict(type="GenerateTarget", encoder=codec),
    dict(type="PackPoseInputs"),
]
val_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="TopdownAffine", input_size=codec["input_size"]),
    dict(type="PackPoseInputs"),
]
test_pipeline = val_pipeline

custom_metainfo = dict(
    dataset_name="custom_bedlam",
    keypoint_info={i: dict(name=n, id=i, swap=n) for i, n in enumerate(used_data_keys)},
    skeleton_info={},                    # no links -> nothing to map
    joint_weights=[1.0] * len(used_data_keys),
    sigmas=[0.05] * len(used_data_keys),
)

train_dataset = dict(
    type=dataset_type,
    data_root=data_root,
    data_mode=data_mode,
    ann_file="annotations_train_corrected.json",
    data_prefix=dict(img="extracted_images/"),
    pipeline=train_pipeline,
    used_data_keys=used_data_keys,
    metainfo=custom_metainfo,            # ← add this
    test_mode=False,
)

# data loaders
train_dataloader = dict(
    batch_size=32,
    num_workers=4,
    persistent_workers=True,
    shuffle=True,
    dataset=train_dataset,
)

val_dataloader = dict(
    batch_size=32,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type="DefaultSampler", shuffle=False, round_up=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_mode=data_mode,
        ann_file="annotations_val_corrected.json",
        data_prefix=dict(img="extracted_images/"),
        test_mode=True,
        pipeline=val_pipeline,
        metainfo=custom_metainfo,
        used_data_keys=used_data_keys,
    ),
)
test_dataloader = val_dataloader

# evaluators
val_evaluator = [
    # dict(
    #     type="InfinityMetric",
    #     ann_file=data_root + "/scratch/users/yonigoz/RICH/downsampled/val_annotations.json",
    #     use_area=False,
    #     used_data_keys=used_data_keys,
    # ),
    # dict(
    #     type="InfinityCocoMetric",
    #     ann_file=data_root + "/scratch/users/yonigoz/RICH/downsampled/val_annotations.json",
    #     use_area=False,
    #     used_data_keys=used_data_keys,
    # ),
    # dict(
    #     type="InfinityAnatomicalMetric",
    #     ann_file=data_root + "/scratch/users/yonigoz/RICH/downsampled/val_annotations.json",
    #     use_area=False,
    #     used_data_keys=used_data_keys,
    # ),
    dict(
        type="PCKAccuracy", thr=0.05, prefix="at0.05_",
    ),
    dict(
        type="PCKAccuracy", thr=0.1, prefix="at0.1_"
    ),
    dict(
        type="PCKAccuracy", thr=0.2, prefix="at0.2_"
    ),
]

test_evaluator = val_evaluator

# visualizer
vis_backends = [
    dict(type="LocalVisBackend"),
    dict(type='TensorboardVisBackend'),
    # dict(
    #     type="WandbVisBackend",
    #     init_kwargs=dict(
    #         project="dense_pose_2d_estimation",
    #         entity="hxie3",
    #         # name="hrnet/w48_dark_pretrained",
    #     ),
    # ),
]
visualizer = dict(
    type="PoseLocalVisualizer", vis_backends=vis_backends, name="visualizer"
)

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=500),
    param_scheduler=dict(type="ParamSchedulerHook"),
    checkpoint=dict(save_best="at0.05_/PCK", rule="greater", max_keep_ckpts=2),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    visualization=dict(type="PoseVisualizationHook", enable=True, interval=1000),
)

work_dir = "/data/hxie3/ckpts/hrnet/train_with_freeze_stages_2"
