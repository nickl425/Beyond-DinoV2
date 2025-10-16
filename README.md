## Open Problems

wandb only runs in offline mode
transforms not decided on


MAE: GPU Hang warning, Batchsize scaling tests: on h100 horeka used 1600

SimCLR: still converts unecessarily to pil, wandb
iJEPA: OOM on VITH needs fsdp or h100, still converts unecessarily to pil, wandb
svaw - not startet yet
Dino- not startet yet
DinoV3 - not startet yet
SimDINO - wierd swiglu errors when using /Beyond-DinoV2/SimDINO/simdinov2/configs/train/vitg14.yaml, had to reduce batchsize to below 16 to train on A100, check if this makes sense

