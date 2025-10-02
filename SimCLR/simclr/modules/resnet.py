import torchvision
import torch


def get_resnet(name, pretrained=False):
    resnets = {
        "resnet18": torchvision.models.resnet18(pretrained=pretrained),
        "resnet50": torchvision.models.resnet50(pretrained=pretrained),
    }
    if name not in resnets.keys():
        raise KeyError(f"{name} is not a valid ResNet version")
    return resnets[name]


def get_grayscale_resnet(name, pretrained=False):
    if name == "resnet18":
        model = torchvision.models.resnet18(pretrained=pretrained)
    elif name == "resnet50":
        model = torchvision.models.resnet50(pretrained=pretrained)
    else:
        raise KeyError(f"{name} is not a valid ResNet version")

    original_conv1 = model.conv1
    

    model.conv1 = torch.nn.Conv2d(
        in_channels=1, 
        out_channels=original_conv1.out_channels, 
        kernel_size=original_conv1.kernel_size, 
        stride=original_conv1.stride, 
        padding=original_conv1.padding, 
        bias=False
    )
    
    return model
