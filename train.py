#!/usr/bin/env python3

import torch
import torch.utils.data 
from torch.nn import functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning import Callback
import os
import json, csv
import time
from tqdm.auto import tqdm
from einops import rearrange, reduce
import numpy as np
import warnings

# add paths in model/__init__.py for new models
from models import *
from diff_utils.helpers import * 

from dataloader.modulation_loader import ModulationLoader
from dataloader.gaussian_loader import GaussianLoader



def train():
    
    # initialize dataset and loader
    if specs['training_task'] in ('diffusion', 'flowgs', 'flowgs_e2e', 'flowgs_distill'):
        train_dataset = ModulationLoader(specs["Data_path"], context_path=specs.get("context_path",None))
    else:
        train_dataset = GaussianLoader(specs["Data_path"])
    # Batch size: prefer specs.json, fall back to command line arg
    batch_size = specs.get("batch_size", args.batch_size)
    print(f"[Config] batch_size={batch_size}  (specs.json={'batch_size' in specs})")

    train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=batch_size, num_workers=args.workers,
            drop_last=True, shuffle=True, pin_memory=True, persistent_workers=True
        )

    # creates a copy of current code / files in the config folder
    save_code_to_conf(args.exp_dir) 
    
    # pytorch lightning callbacks 
    callback = ModelCheckpoint(dirpath=args.exp_dir, filename='{epoch}', save_top_k=-1, save_last=False, every_n_epochs=specs["log_freq"])
    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    callbacks = [callback, lr_monitor]

    if specs['training_task'] == 'flowgs_distill':
        from models.flowgs_distill_combined import FlowGSDistillCombinedModel
        model = FlowGSDistillCombinedModel(specs, args.point2gs)
    elif specs['training_task'] in ('flowgs', 'flowgs_e2e'):
        from models.flowgs_combined_model import FlowGSCombinedModel
        model = FlowGSCombinedModel(specs, args.point2gs)
    else:
        model = CombinedModel(specs, args.point2gs)
    # note on loading from checkpoint:
    # if resuming from training modulation, diffusion, or end-to-end, just load saved checkpoint 
    # however, if fine-tuning end-to-end after training modulation and diffusion separately, will need to load sdf and diffusion checkpoints separately
    if args.resume == 'finetune':
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = model.load_from_checkpoint(specs["modulation_ckpt_path"], specs=specs, strict=False)
            # loads the diffusion model; directly calling diffusion_model.load_state_dict to prevent overwriting sdf and vae params
            ckpt = torch.load(specs["diffusion_ckpt_path"])
            new_state_dict = {}
            for k,v in ckpt['state_dict'].items():
                new_key = k.replace("diffusion_model.", "") # remove "diffusion_model." from keys since directly loading into diffusion model
                new_state_dict[new_key] = v
            model.diffusion_model.load_state_dict(new_state_dict, strict=False)
        resume = None
    elif args.resume is not None:
        ckpt = "{}.ckpt".format(args.resume) if args.resume=='last' else "epoch={}.ckpt".format(args.resume)
        resume = os.path.join(args.exp_dir, ckpt)
    else:
        resume = None  

    print("start training")
    # Gradient clipping (optional, from specs.json)
    grad_clip = specs.get("grad_clip_norm", 0.0)
    trainer = pl.Trainer(accelerator='gpu', devices=-1, precision=32, max_epochs=specs["num_epochs"], callbacks=callbacks, log_every_n_steps=1,
                        gradient_clip_val=grad_clip if grad_clip > 0 else None,
                        gradient_clip_algorithm='norm' if grad_clip > 0 else None,
                        default_root_dir=os.path.join("tensorboard_logs", args.exp_dir))
    trainer.fit(model=model, train_dataloaders=train_dataloader, ckpt_path=resume)
    
if __name__ == "__main__":

    import argparse

    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument(
        "--exp_dir", "-e", required=True,
        help="This directory should include experiment specifications in 'specs.json,' and logging will be done in this directory as well.",
    )
    arg_parser.add_argument(
        "--resume", "-r", default=None,
        help="continue from previous saved logs, integer value, 'last', or 'finetune'",
    )

    arg_parser.add_argument("--batch_size", "-b", default=32, type=int)
    arg_parser.add_argument("--workers", "-w", default=8, type=int)
    arg_parser.add_argument("--point2gs", action="store_true", default=False)


    args = arg_parser.parse_args()
    specs = json.load(open(os.path.join(args.exp_dir, "specs.json")))
    print(specs["Description"])

    train()
