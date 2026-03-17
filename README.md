## Open Problems

lars updates?
wandb only runs in offline mode
transforms not decided on



MAE: GPU Hang warning, Batchsize scaling tests: on h100 horeka used 1600

Barlow Twins - works, vit upgrade and adamw, layerwise lr shedule stilll wonky, optimizer state broken when loading an RGB checkpoint while using grayscale, return Variable._execution_engine.run_backward(  # Calls into the C++ engine to run the backward pass

SimCLR: still converts unecessarily to pil, wandb

iJEPA: OOM on VITH needs fsdp or h100, ~~still converts unecessarily to pil~~, ~~wandb,~~ memory leak, Results seem off

svaw - not startet yet

~~Dino- not startet yet~~

DinoV2 eval seems broken

DinoV3 - fp8 error on a100, check if the collate changes make sense

SimDINO - wierd swiglu errors when using /Beyond-DinoV2/SimDINO/simdinov2/configs/train/vitg14.yaml, had to reduce batchsize to below 16 to train on A100, check if this makes sense, default vitl config was not used to train their checkpoint since size mismatch for patch_embed.proj.weight: copying a param with shape torch.Size([1024, 3, 16, 16]) from checkpoint, the shape in current model is torch.Size([1024, 3, 14, 14]).


## Linear summary

iBOT: multi crop augmentation strategy -> gap over last block for ViT B/L for ViT S over last 4 blocks
MAE: cls token or full finetune
i JEPA: single crop augmentation pipeline -> no cls token avg over last patches (no code given)
Le-JEPA: single crop -> batchnorm followed by single layer
DinoV2: single crop augmentation pipeline -> gap over last 4 blocks
DinoV3: single crop augmentation pipeline -> gap over last 4 blocks
SwaV:  "ImageNet linear evaluation protocol" -> no code given
SimCLR: single layer
SimDino: see Dinov2


## Mean Tracking:
'phytodive_data': ([0.16, 0.1596, 0.1536], [0.2141, 0.2048, 0.1842]),
'huwo_data': ([0.1439, 0.1213, 0.0955], [0.1304, 0.1049, 0.0738]),
'huwo_data_12mp': ([0.126928, 0.142129, 0.149772], [0.152881, 0.161894, 0.166550])
'mvco': ([0.722636], [0.154484]),
'MedPlanktonSet': ([0.655190], [0.086897]),
'cend10-24-meggs-summer-northsea': ([0.805750, 0.809000, 0.805325],[0.281697, 0.270231, 0.265940]),
'cend17-24-peltic-autumn-celticsea': ([0.649709, 0.644232, 0.638603],[0.403604, 0.399700, 0.394237]),
'cend06-25-herring-south-northsea-spring': ([0.612377, 0.608399, 0.606649],[0.213455, 0.203371, 0.200689])


## Main Training
swav = /home/nick.lechtenboerger/Beyond-DinoV2/swav/logs/swav_log_93695.err