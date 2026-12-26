import torch
from torch.nn import functional as F
import torch.nn as nn


def sinkhorn_assignment(scores, dustbin, iters):
    
    """
        Share n=196 patches per each photo between m=64 clusters + 1 dustbin
         
           scores: 

            [batch_size, m=64, n=196] ---> returns [batch_size, m, n]
    """

    batch_size, m, n = scores.shape


    """
    Every patch dustbin score:
        
        [batch_size, 1, 196]
    """
    dustbin_row = dustbin * torch.ones(batch_size, 1, n, device=scores.device) 


    """
    
    64 cluster rows + dustbin row:

        [batch_size, 64, 196] Concatenate [batch_size, 1, 196] ---> [batch_size, 65, 196]
       
    """
    S = torch.cat([scores, dustbin_row], dim=1)                        



    """
    Subtract largest score in the photo from all the scores for each photo:
        [batch_size, 65, 196] - [batch_size, 1, 1]

    """
    table = torch.exp(
        S - S.amax(dim=(1, 2), keepdim=True)
    )           


    """
            [1, 1, 1, ..., 1, 132]
            <─ 64 clusters ─>  |__ dustbin
    """

    row_target = torch.ones(batch_size, m + 1, 1, device=scores.device)
    row_target[:, -1] = n - m

    
    for _ in range(iters):

        """
            [batch_size, 65, 196] --> [batch_size, 65, 1]

            [batch_size, 65, 1] --> [batch_size, 65, 1]
        """
        row_totals = table.sum(dim=2, keepdim=True) + 1e-8      
        table = table * (row_target / row_totals)               

        
        """
            [batch_size, 65, 196] --> [batch_size, 1, 196]

            [batch_size, 1, 196] --> [batch_size, 1, 196]
        """
        column_totals = table.sum(dim=1, keepdim=True) + 1e-8   
        table = table / column_totals                          

    return table[:, :m, :]                                              



class SALAD(nn.Module):
    
    """ 
        SALAD: 
            
            [batch, C, H, W] ----> [batch_size, token_dim + clusters * cluster_dim]
    """

    def __init__(
        self, dim=256, num_clusters=64, cluster_dim=128, token_dim=256, hidden=512, sinkhorn_iters=3
    ):
        super().__init__()
        
        
        self.sinkhorn_iters = sinkhorn_iters

        
        """
            MLP: dim --> hidden --> cluster_dim

                256 --> 512 --> 128

            makes each patch smaller
        """
        self.cluster_features = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, cluster_dim)
        )


        """
            MLP: dim --> hidden --> num_cluster
            
                256 --> 512 --> 64
        
            Gives each patch its scores (64 scores each patch)
        """
        self.scores = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_clusters)
        )

        
        """
            MLP: dim --> hidden --> token_dim

                256 --> 512 --> 256

            Summary of the whole photo
        """
        self.token_features = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, token_dim)
        )

        
        # The dustbin's score: one learnable number
        self.dustbin = nn.Parameter(
            torch.tensor(1.0)
        )

    def forward(self, features):

        """
            [batch_size, 256, 14, 14] --> [batch_size, 256, 196] --> [barch_size, 196, 256]
        """
        x = features.float().flatten(2).transpose(1, 2)    


        """
            Each patch shrunk from 256 to 128:
                [batch_size, 196, 256] --> [batch_size, 196, 128]
        """
        f = self.cluster_features(x)                       

        """
        Score of each patch for each cluster:
            [batch_size, 196, 256] --> [batch_size, 196, 64] --> [batch_size, 64, 196]
        """
        s = self.scores(x).transpose(1, 2)                 
        

        """
            Average over 196 patches of each photo and give one 256-number vector:

                [batch_size, 196, 256] --> [batch_size, 256] 

                
            Global Summary:

                [batch_size, 256] --> [batch_size, 256]
        """
        t = self.token_features(
            x.mean(dim=1)
        )             


        """
            [batch_size, 64, 196]
        """
        p = sinkhorn_assignment(s, self.dustbin, self.sinkhorn_iters)   


        """
        Each cluster becomes a weighted mix of the patches it collected:

            one 128-number vector per cluster

            [batch_size, 64, 196] @ [batch_size, 196, 128] = [batch_size, 64, 128]

        Sum of weight x patch, per word
        """
        v = p @ f                            


        """
        Each cluster's 128 numbers get length 1
            [batch_size, 64, 128] --> [batch_size, 8192]
        """    
        v = F.normalize(v, dim=2).flatten(1)       


        """
            Global summary gets length 1
        """       
        t = F.normalize(t, dim=1)                          

        """
        [batch_size, 256 + 8192] = [barch_size, 8448]
        """
        return F.normalize(torch.cat([t, v], dim=1), dim=1)   