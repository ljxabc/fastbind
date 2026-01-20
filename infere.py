import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import pickle
import argparse
import time


from multiprocessing import Pool

import torch
torch.multiprocessing.set_sharing_strategy('file_system')
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr, spearmanr

from utils import set_global_seed
from data.graph_dataset import DockingValDataset
from data.collator import collator_3d
from option import set_args
from models.DockingPoseModel import DockingPoseModel

from docking.docking_utils import (
    docking_data_pre,
    ensemble_iterations,
)

from rdkit import Chem

import warnings
warnings.filterwarnings("ignore")


def run_inference(args, device):
    
    if not os.path.exists(args.output_path):
        os.mkdir(args.output_path)
    save_path = os.path.join(args.output_path, 'inference.out.pkl')
    set_global_seed(args.seed)
    
    ckpt_path = args.ckpt_path
    # state_dict = torch.load(ckpt_path, map_location='cpu') #module.holo_distance_project.out_proj.bias
    state_dict = torch.load("/home/2023/23ljx/GAABind/saved_model/best_epoch.pt", map_location='cpu') #module.holo_distance_project.out_proj.bias
    new_state_dict = dict()
    for key in state_dict.keys():
        name = key[7:]
        new_state_dict[name] = state_dict[key]

    model = DockingPoseModel(args).to(device)
    model.load_state_dict(new_state_dict)
    # total = sum(p.numel() for p in model.parameters())
    # print("Total params:%.2fM" % (total/1e6))

    test_dataset = DockingValDataset(args.input_path, args.complex_list, conf_size=args.conf_size)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False, collate_fn=collator_3d)

    # with torch.no_grad():
    #     model.eval()
    #     with torch.profiler.profile(
    #     activities=[
    #         torch.profiler.ProfilerActivity.CPU,
    #         torch.profiler.ProfilerActivity.CUDA,
    #     ],
    #     schedule=torch.profiler.schedule(wait=1, warmup=1, active=10, repeat=1),
    #     on_trace_ready=torch.profiler.tensorboard_trace_handler('profile'),
    #     record_shapes=True,
    #     with_stack =False) as prof:
    #         for batch in tqdm(test_dataloader):
    #             for dicts in batch[:2]:
    #                 for key in dicts.keys():
    #                     dicts[key] = dicts[key].to(device)
    #             # prof.start()
    #             with torch.cuda.amp.autocast():
    #                 pred = model(batch)
    #             prof.step()
    #             # prof.stop()
    end = 0
    with torch.no_grad():
        model.eval()
        for batch in tqdm(test_dataloader):
            for dicts in batch[:2]:
                for key in dicts.keys():
                    dicts[key] = dicts[key].to(device)
            with torch.cuda.amp.autocast():
                pred = model(batch)
            end = end + 1
            if(end==1):
                break

if __name__ == '__main__':
    
    parser = set_args()
    parser.add_argument("--input_path", type=str, default="../GAABind/dataset/PDBBind/processed", help="Path of input dataset")
    parser.add_argument("--complex_list", type=str, default="../GAABind/dataset/PDBBind/test.txt", help="Path of file contains the complex IDs that need to be predicted")
    parser.add_argument("--ckpt_path", type=str, default="saved_model/best_epoch.pt", help="Model path")
    parser.add_argument("--nthreads", type=int, default=8, help="Number of threads")
    parser.add_argument("--output_path", type=str, default="casf2016_predict_result", help="Location of the prediction file")
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = f'cuda:{str(args.gpu)}' if torch.cuda.is_available() else 'cpu'
    
    run_inference(args, device)