"""ResNet descriptor scaffold with GeM or average pooling."""

import torch
import torch.nn.functional as F
from torchvision import models


from models.netvlad import NetVLAD
from models.salad import SALAD

class ResNetDescriptor(torch.nn.Module):


    FINETUNE = {
     
        "frozen": [],
        "conv4": ["layer3"],
        "conv3,conv4": ["layer2", "layer3"],
        "full": ["conv1", "bn1", "layer1", "layer2", "layer3"],
    }

    def __init__(
        self,
        aggregation="gem",
        pretrained=False,
        backbone_training="full",
        backbone_name="resnet50",
        last_block="conv4",
    ):
        super().__init__()
        
        # if backbone_training not in {"frozen", "full"}:
        if backbone_training not in self.FINETUNE:
            raise ValueError(f"Unsupported backbone training mode: {backbone_training}")
        
        if aggregation not in {"gem", "avg", "netvlad", "salad"}:
            raise ValueError(f"Unsupported aggregation: {aggregation}")

        if backbone_name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            resnet = models.resnet50(weights=weights)
            self.output_dim = 1024  # Layer3 Output in ResNet50

        elif backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            self.output_dim = 256   # Layer3 Output in ResNet18
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.last_block = last_block
        if last_block == "conv5":
            self.output_dim = 2 * self.output_dim

        self.backbone_training = backbone_training
        self.backbone_name = backbone_name
        self.backbone = resnet
        self.aggregation = aggregation

        """
        GeM power p: 

            learned during training. (3.0 is the starting value from the GeM paper)
        """
        if aggregation == "gem":
            self.GeM_p = torch.nn.Parameter(
                torch.tensor(3.0)
            )

        if aggregation == "netvlad":
            
            self.aggregator = NetVLAD(
                num_clusters=64, dim=self.output_dim
            )

            self.output_dim = 64 * self.output_dim

        # SALAD: 64 clusters x 128 numbers + a 256-number global vector
        if aggregation == "salad":
            self.aggregator = SALAD(dim=self.output_dim)
            self.output_dim = 64 * 128 + 256


        # for parameter in self.backbone.parameters():
        #     parameter.requires_grad_(backbone_training == "full")
        for block_name, block in self.backbone.named_children():
            trainable = block_name in self.FINETUNE[backbone_training]
            for parameter in block.parameters():
                parameter.requires_grad_(trainable)

    def forward(self, images):

        """
            images: [batch_size=128, 3, 224, 224]

            features: [batch_size, 256, 14, 14] 
                --> 14x14=196 patch per image

            descriptors: [batch_size, 256, 1, 1]
                --> convert 196 patch of each photo to 1 descriptor
            
                .flatten --> [batch_size, 256]
        """
        features = self.extract_features(images)
        descriptors = self.pool_features(features)
        return F.normalize(descriptors.flatten(1), p=2, dim=1)

    def extract_features(self, images):
        """Return the required spatial feature map from the ResNet backbone."""


        """
            conv1 --> conv1 + bn1 + relu + maxpool
            
            images:     [batch_size, 3, 224, 224]
            conv1:      [batch_size, 64, 112, 112]
            bn1, relu:  [batch_size, 64, 112, 112]
            maxpool:    [batch_size, 64, 56, 56]
            layer1:     [batch_size, 64, 56, 56]
            layer2:     [batch_size, 128, 28, 28]
            layer3:     [batch_size, 256, 14, 14] --> 196 patch with 256 numbers each 
            
        """
        x1_1 = self.backbone.conv1(images)
        x1_2 = self.backbone.bn1(x1_1)
        x1_3 = self.backbone.relu(x1_2)
        x1_4 = self.backbone.maxpool(x1_3)

        """
            conv2
        """
        x2 = self.backbone.layer1(x1_4)

        """
            conv3
        """
        x3 = self.backbone.layer2(x2)

        """
            conv4
        """
        x4 = self.backbone.layer3(x3)

        if self.last_block == "conv5":
            return self.backbone.layer4(x4)

        return x4

    def pool_features(self, features):
        """Aggregate a spatial feature map into one vector per image."""
        
        if self.aggregation == "avg":
            return F.adaptive_avg_pool2d(features, 1)

        if self.aggregation == "gem":
            return self.gem_pool(features)

        # NetVLAD
        return self.aggregator(features)

    def gem_pool(self, features, eps=1e-6):

        """
            Generalize Mean Pooling:
                [batch_size, C, H, W] ---> [batch_size, C, 1, 1]
        """
        x = features.float().clamp(min=eps)
        x = x.pow(self.GeM_p)
        x = x.mean(dim=(2, 3), keepdim=True)
        x = x.pow(1.0 / self.GeM_p)

        return x

    def train(self, mode=True):
        
        """
            During training, we don't want the BatchNormalization layers
            use the mean and variance of the current batch, we want them
            to use the saved statistics so we put them in eval mode.
        """
        super().train(mode)
        for module in self.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
