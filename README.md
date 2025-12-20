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

linear: ~~current code is retarded. I just need to do forward pass once and then sample from the resulting embeddings. no stupid dataloader shit~~



TODO:
normalization sucks. need to do it on a per dataset basis but doesnt work with multiple devices per batch
Train from pre-trained checkpoint
entropy and cosine logging
Visualize first batch of each epoch to check randomness