import torch
import torch.nn as nn
from torch.nn import functional as F

import math

class NetVLAD(nn.Module):
    """
        NetVLAD :

            [batch, C, H, W] ------> [batch, K * C].
    """

    def __init__(self, num_clusters=64, dim=256):
        super().__init__()

        """
            Every Patch --> one score per each cluster
        """
        self.assign = nn.Linear(dim, num_clusters)

        """
            Cluster Centers:

                Each cluser has one center, represented with a 256 length vector
        """
        self.centers = nn.Parameter(
            torch.randn(num_clusters, dim) * 0.1
        )

    def kmeans_init(self, centers, patches):

        """
            centers: 64 centers --> [64, 256]
            patches: [#Training Patches, 256]
        """

        centers_norm = F.normalize(centers, dim=1)

        sim = patches @  centers_norm.T
        scores = sim.sort(dim=1, descending=True).values

        first = scores[:, 0]
        second = scores[:, 1]
        gap = ( first - second ).mean()   
        a = math.log(100) / gap

        with torch.no_grad():                        
            self.centers.copy_(centers)
            self.assign.weight.copy_(a * centers_norm)
            self.assign.bias.zero_()

    def forward(self, features):

        """
            features (grid 14x14) come from ResNet 18: 
                
                [batch_size, 256, 14, 14]

            
            flatten(2): grid --> list of patches
                
                [batch_size, 256, 14, 14] ---> [batch_size, 256, 196]

                
            transpose(1, 2): 
                [batch_size, 256, 196] ---> [batch_size, 196, 256]
        """
        x = features.float().flatten(2).transpose(1, 2)

        """
            Every Patch Vector gets a length=1
            [batch_size, 196, 256]
        """
        x = F.normalize(x, dim=2)                        

        """
            Every Patch has 64 fractiosn which sum to 1
            [batch_size, 196, 64]
        """
        weights = F.softmax(
            self.assign(x), dim=2
        )

        # For every cluster k: sum over patches of  weight * (patch - center_k)
        """
            [batch_size, 64, 196] @ [batch_size, 196, 256] = [batch_size, 64, 256]
        """
        weighted_patches = weights.transpose(1, 2) @ x                      

        """
            Total weight each cluster receive from all patches
                [batch_size, 196, 64] ---> [batch_size, 64]

                [batch_size, 64] ---> [B, 64, 1]

                [batch_size, 64, 1] * [64, 256] = [batch_size, 64, 256]
        """
        weighted_centers = weights.sum(dim=1).unsqueeze(2) * self.centers 


        """
            [batch_size, 64, 256] - [batch_size, 64, 256]
            
        """
        vlad = weighted_patches - weighted_centers

        """
            [batch_size, 64, 256] --> length of each cluster's vector become 1

        Join all the cluster's vector and normalize them:

            [batch_size, 64, 256] --> [batch_size, 16384]
        """
        vlad = F.normalize(vlad, dim=2)                  
        return F.normalize(vlad.flatten(1), dim=1)       