import torch
import torch.nn.utils.prune as prune
import ref

# LOAD MODEL

model = torch.load(
    "model_full.pth",
    map_location="cpu",
    weights_only=False
)

model.eval()

print("Original model loaded!")


# APPLY LIGHT PRUNING

for name, module in model.named_modules():

    if isinstance(module, torch.nn.Conv2d):

        prune.l1_unstructured(
            module,
            name="weight",
            amount=0.10
        )

        prune.remove(module, "weight")

print("\nPruning completed!")


# SAVE CLEAN PRUNED MODEL

torch.save(
    model,
    "pruned_model.pth"
)

print("\nPruned model saved!")