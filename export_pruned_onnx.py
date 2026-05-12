import torch

# LOAD PRUNED MODEL

model = torch.load(
    "pruned_model.pth",
    map_location="cpu",
    weights_only=False
)

model.eval()

print("Pruned model loaded!")


# DUMMY INPUT


dummy_input = torch.randn(1, 3, 512, 512)


# EXPORT ONNX


torch.onnx.export(
    model,
    dummy_input,
    "pruned_model.onnx",

    export_params=True,

    opset_version=17,

    do_constant_folding=True,

    input_names=['input'],
    output_names=['output'],

    dynamic_axes={
        'input': {0: 'batch_size'},
        'output': {0: 'batch_size'}
    },

    dynamo=False
)

print("\nPruned ONNX export successful!")