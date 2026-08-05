"""FELA-aligned Oriented R-CNN Swin-Tiny+xView reproduction config.

Requires MMRotate dev-1.x/1.x.  The base is the official MMRotate Oriented R-CNN
Swin-Tiny recipe; xView boxes are represented as zero-angle quadrilaterals by the
included converter. Four workers with batch_size=2 reproduce total batch size 8.
"""

_base_ = (
    "mmrotate::oriented_rcnn/"
    "oriented-rcnn-le90_swin-tiny_fpn_1x_dota.py"
)

xview_classes = (
    "fixed_wing_aircraft", "small_aircraft", "passenger_cargo_plane", "helicopter",
    "passenger_vehicle", "small_car", "bus", "pickup_truck", "utility_truck", "truck",
    "cargo_truck", "truck_tractor_w_box_trailer", "truck_tractor", "trailer",
    "truck_tractor_w_flatbed_trailer", "truck_tractor_w_liquid_tank", "crane_truck",
    "railway_vehicle", "passenger_car", "cargo_container_car", "flat_car", "tank_car",
    "locomotive", "maritime_vessel", "motorboat", "sailboat", "tugboat", "barge",
    "fishing_vessel", "ferry", "yacht", "container_ship", "oil_tanker",
    "engineering_vehicle", "tower_crane", "container_crane", "reach_stacker",
    "straddle_carrier", "mobile_crane", "dump_truck", "haul_truck", "scraper_tractor",
    "front_loader_bulldozer", "excavator", "cement_mixer", "ground_grader", "hut_tent",
    "shed", "building", "aircraft_hangar", "damaged_building", "facility",
    "construction_site", "vehicle_lot", "helipad", "storage_tank",
    "shipping_container_lot", "shipping_container", "pylon", "tower",
)
metainfo = dict(
    classes=xview_classes,
    palette=[((37 * i) % 255, (67 * i) % 255, (97 * i) % 255) for i in range(60)],
)
data_root = "data/xview_dota/"

model = dict(roi_head=dict(bbox_head=dict(num_classes=len(xview_classes))))

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    dataset=dict(
        data_root=data_root,
        ann_file="train/annfiles/",
        data_prefix=dict(img_path="train/images/"),
        metainfo=metainfo,
        img_suffix="tif",
    ),
)
val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file="val/annfiles/",
        data_prefix=dict(img_path="val/images/"),
        metainfo=metainfo,
        img_suffix="tif",
    )
)
test_dataloader = val_dataloader

# FELA paper setup: AdamW, 12 epochs, total batch 8, LR 2e-4.
optim_wrapper = dict(
    optimizer=dict(type="AdamW", lr=2e-4, betas=(0.9, 0.999), weight_decay=0.05)
)
train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=12, val_interval=1)
auto_scale_lr = dict(enable=False, base_batch_size=8)
