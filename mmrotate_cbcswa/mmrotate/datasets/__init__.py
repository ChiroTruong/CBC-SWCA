# Copyright (c) OpenMMLab. All rights reserved.
from .builder import build_dataset  # noqa: F401, F403
from .dota import DOTADataset  # noqa: F401, F403
from .hrsc import HRSCDataset  # noqa: F401, F403
from .pipelines import *  # noqa: F401, F403
from .sar import SARDataset  # noqa: F401, F403
from .dota_v2 import DOTAv2Dataset
from .fair1m import FAIR1MDataset
from .dronevehicle import DroneVehicleR
from .dronevehiclePaired import DroneVehicleRPaired

__all__ = ['SARDataset', 'DOTADataset', 'DOTAv2Dataset', 'build_dataset', 'HRSCDataset', 
           'DroneVehicleR', 'DroneVehicleRPaired', 'FAIR1MDataset']
