# Excerpt from the paper appendix: transfer-mode timing functions
base  = torch.from_numpy(img_np)[None, None]       # pageable host tensor
x_dev = base.to(device)
x_pin = base.contiguous().pin_memory()            # page-locked input
y_pin = torch.empty(x_dev.shape, pin_memory=True) # page-locked output
y_pre = torch.empty(x_dev.shape)                  # pageable, reused
 
def gpu_only(): func(x_dev)                                     # T_GPU
def tr_pageable(): base.to(device).cpu()                        # T_Transfer
def tot_A(): func(base.to(device)).cpu()                        # pageable, fresh
def tot_B(): y_pre.copy_(func(base.to(device)))                 # pageable, reused
def tot_C(): y_pin.copy_(func(x_pin.to(device)))                # pinned, sync
def tot_D(): y_pin.copy_(func(x_pin.to(device, non_blocking=True)),
                         non_blocking=True)                     # pinned, async
def tr_pinned(): y_pin.copy_(x_pin.to(device, non_blocking=True),
                             non_blocking=True)                 # T_Transfer pinned
