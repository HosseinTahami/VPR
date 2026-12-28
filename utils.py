"""Training helpers, reproducibility, and checkpoint persistence."""

import random

import numpy as np
import torch
from torch.nn import functional as F

def seed_everything(seed):
    """Set seed for reproducibility across common Python ML libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)  # for multi-GPU

    # Ensure deterministic behavior in cuDNN (at the cost of performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def contrastive_loss(descriptors, labels, margin=0.5, epsilon=0.1):
    # """TODO: implement the project's contrastive objective and return a scalar loss."""
    # raise NotImplementedError(
    #     "Students should implement the contrastive loss using descriptors, labels, and margin."
    # )

    """
        Contrastive Loss:

            - Same Place: loss = 1 - similarity
            
            - Different Place: loss = max(0, similarity - margin)

            similarity = 1 --> Identical Direction
            similarity = 0 --> Unrelated
    """
    
    descriptors = F.normalize(
        descriptors.float(), dim=1
    )    

    # Similarity of each photo with all photos --> [N, N]
    sim = descriptors @ descriptors.T                 

    """
        [N, N] --> [N, 1]
        [N, N] --> [1, N]

        Compare Every Label with Every Label

        same[i,j] = True if photo i and photo j are the same palce
    """
    same = (labels[:, None] == labels[None, :])


    """
        Diagonal [N x N], True only on the Diagonal
    """
    itself = torch.eye(
        len(labels), dtype=torch.bool, device=labels.device
    )



    positive = same & ~itself
    negative = ~same


    """
        - Weakest Positive: 
            Least Similar Same Place Photo
       
        - Strongest Negative: 
            Most Similar Non Same Place Photo
    """
    hardest_pos = sim.masked_fill(~positive, 2.0).min(dim=1, keepdim=True).values
    hardest_neg = sim.masked_fill(~negative, -2.0).max(dim=1, keepdim=True).values  


    """
        Keep Middle Cases:

            - Sim + eps > Strongest Positive

            - Sim - eps < Strongest Negative
    """
    hard_positive = positive & (sim - epsilon < hardest_neg)
    hard_negative = negative & (sim + epsilon > hardest_pos)

    positive_losses = 1 - sim[hard_positive]
    negative_losses = (sim[hard_negative] - margin).clamp(min=0)

    positive_loss = positive_losses.mean() if positive_losses.numel() > 0 else sim.sum() * 0
    negative_loss = negative_losses.mean() if negative_losses.numel() > 0 else sim.sum() * 0

    total_loss = positive_loss + negative_loss
    return total_loss

def standard_contrastive_loss(descriptors, labels, margin=0.5):
    """Contrastive loss: the mean over the pairs that still have an error"""
    descriptors = F.normalize(descriptors.float(), dim=1)
    sim = descriptors @ descriptors.T
    same = labels[:, None] == labels[None, :]
    itself = torch.eye(len(labels), dtype=torch.bool, device=labels.device)

    positive_loss = 1 - sim[same & ~itself]
    negative_loss = sim[~same] - margin
    negative_loss = negative_loss[negative_loss > 0]

    if len(negative_loss) == 0:
        return positive_loss.mean()
    return positive_loss.mean() + negative_loss.mean()


def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregation": args.aggregation,
        "similarity_margin": args.similarity_margin,
        "training_split_hash": getattr(args, "training_split_hash", None),
        "training_config": {
            "batch_size": args.batch_size,
            "images_per_place": args.images_per_place,
            "min_images_per_place": args.min_images_per_place,
            "val_fraction": args.val_fraction,
            "steps_per_epoch": args.steps_per_epoch,
            "learning_rate": args.learning_rate,
            "aggregator_learning_rate": args.aggregator_learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
