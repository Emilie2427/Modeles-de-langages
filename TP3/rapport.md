> AI was used to proofread the English and format this report.

For setup, `RANDOM_STATE` is set to 42.

## Exercise 1

LoRA multiplies two smaller matrices, A and B.
A is a compression matrix. It takes `in_dim` inputs and maps them to `rank`.
B is a reconstruction matrix. It maps `rank` back to `out_dim`.

A uses `kaiming_uniform_` with `a=math.sqrt(5)`.
`kaiming_uniform_` fills the matrix with random numbers between `-in_dim` and `in_dim`.
B is initialized to zeros to avoid noise.

The forward pass computes the matrix product.

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank  # Scaling factor per LoRA paper

        # ---------------------------------------------------------
        # TODO: Initialize A and B
        # A maps from in_dim -> rank
        # B maps from rank -> out_dim
        # Hint: use nn.Parameter
        # ---------------------------------------------------------
        self.A = nn.Parameter(torch.empty(rank, in_dim))
        self.B = nn.Parameter(torch.empty(out_dim, rank))

        # ---------------------------------------------------------
        # TODO: Apply Initializations
        # A: Kaiming Uniform (a=sqrt(5))
        # B: Zeros
        # ---------------------------------------------------------
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        # ---------------------------------------------------------
        # TODO: Calculate the LoRA output
        # ---------------------------------------------------------
        result = self.scaling * (x @ self.A.T) @ self.B.T
        return result

```

## Exercise 2

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear_layer, rank, alpha):
        super().__init__()
        self.linear = linear_layer

        # ---------------------------------------------------------
        # TODO: Instantiate the LoRALayer
        # Use linear_layer.in_features and linear_layer.out_features
        # ---------------------------------------------------------
        self.lora = LoRALayer(
            in_dim=linear_layer.in_features,
            out_dim=linear_layer.out_features,
            rank=rank,
            alpha=alpha,
        )

    def forward(self, x):
        # ---------------------------------------------------------
        # TODO: Combine Frozen + LoRA paths
        # ---------------------------------------------------------
        return self.linear(x) + self.lora(x)

# --- Sanity Check ---
# Create a dummy layer to test
input_x = torch.randn(1, 128)
original_layer = nn.Linear(128, 64)
lora_wrapped = LinearWithLoRA(original_layer, rank=4, alpha=8)

# Because B is initialized to zeros, the outputs should be identical initially
assert torch.allclose(original_layer(input_x), lora_wrapped(input_x))
print("Test Passed: Wrapper acts identically to original layer at initialization.")

```

`in_dim = linear_layer.in_features` matches the original layer input.
`out_dim = linear_layer.out_features` matches the original layer output.
`return self.linear(x) + self.lora(x)` applies $h = W_0 x + \Delta W x$.

</br>![check](2.png)

## Exercise 3

```python
def replace_linear_with_lora(model, rank, alpha):
    """
    Recursively replaces nn.Linear with LinearWithLoRA.
    """
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            # ---------------------------------------------------------
            # TODO: Add logic to skip the final output head
            # ---------------------------------------------------------
            if name == "out_head":
                continue

            # ---------------------------------------------------------
            # TODO: Replace the layer
            # 1. Wrap the current module (sing LinearWithLoRA)
            # 2. Assign it back to the model using setattr()
            # ---------------------------------------------------------
            new_layer = LinearWithLoRA(module, rank=rank, alpha=alpha)
            setattr(model, name, new_layer)
        else:
            # Recursive call for nested modules (like TransformerBlocks)
            replace_linear_with_lora(module, rank, alpha)

```

`if name == "out_head": continue` skips the final output head.
`new_layer = LinearWithLoRA(module, rank=rank, alpha=alpha)` adds LoRA with `rank` and `alpha`.
`setattr(model, name, new_layer)` replaces the old layer.

## Exercise 4

```python
def freeze_and_activate_lora(model):
    # ---------------------------------------------------------
    # TODO: Freeze ALL parameters in the model
    # ---------------------------------------------------------
    for param in model.parameters():
        param.requires_grad = False

    # ---------------------------------------------------------
    # TODO: Unfreeze only LoRA A and B matrices
    # Hint: you have to iterate through model.modules(), and check if module is LinearWithLoRA.
    # ---------------------------------------------------------
    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.lora.A.requires_grad = True
            module.lora.B.requires_grad = True

```

`param.requires_grad = False` freezes all parameters and stops autograd from computing gradients.
`module.lora.A.requires_grad = True` and `module.lora.B.requires_grad = True` unfreeze LoRA matrices.

The rest of the lab ran on Colab due to local resource limits.

### Question 1

* Attention `att`: `W_query`, `W_key`, `W_value`, and `out_proj` change from `Linear` to `LinearWithLoRA`.
* Feed-Forward `ff.layers`: layers 0 (`768 -> 3072`) and 2 (`3072 -> 768`) change to `LinearWithLoRA`.
* Inside each `LinearWithLoRA`:
* `linear` keeps the original linear layer with `bias=True`, which stays frozen.
* `lora`: `LoRALayer` adds matrices A and B in parallel.



Highlighted LoRA layers come from Exercise 2.

</br>![results](1.png)

### Question 2

![results](2_.png) </br>
`trainable params: 1,327,104 || all params: 164,364,288 || trainable%: 0.81%`

</br>![Training loop verification](3.png)

### Question 3

`trainable params: 1,328,642 || all params: 125,768,450 || trainable%: 1.06%`

Trainable parameters increase, total parameters decrease, and the trainable share rises. The new classification head adds trainable parameters, and binary classification uses a smaller head than the original one.

### Question 4

![results](4.png)</br>
Loss drops from 1.9097 to 0.0003 at batch 50. It then fluctuates with peaks at 0.3996, 0.3110, and 0.4641, averaging 0.2432.

Final accuracy reaches 90.60% in 48.98 seconds.

### Question 5

Test Set Accuracy: 97.99%. Accuracy improves.

### Question 6

My tests: </br>
![results](6.png) </br>

The first message is spam, not ham. The last message is a real Netflix authentication email, not spam. I increased the number of epochs.

Increasing the number of epochs from 1 to 3 improves model confidence and prediction accuracy. Average training loss drops from 0.2432 to 0.0150, and training accuracy reaches 99.50%. The model fixes its error on the cash prize message and predicts SPAM with 0.92 confidence. Confidence also rises on the parcel and air fryer spam examples. However, the Netflix verification code is still classified as SPAM with 1.00 confidence. This error occurs because the training dataset lacks examples of legitimate verification codes. Finally, reaching 99.50% training accuracy suggests a risk of overfitting, so test set performance should be checked.

Results after 3 epochs:

```text
Epoch 1 | Batch 0 | Loss: 0.0257
Epoch 1 | Batch 10 | Loss: 0.0063
Epoch 1 | Batch 20 | Loss: 0.3746
Epoch 1 | Batch 30 | Loss: 0.0026
Epoch 1 | Batch 40 | Loss: 0.0181
Epoch 1 | Batch 50 | Loss: 0.0708
Epoch 1 | Batch 60 | Loss: 0.0054
Epoch 1 | Batch 70 | Loss: 0.0053
Epoch 1 | Batch 80 | Loss: 0.1029
Epoch 1 | Batch 90 | Loss: 0.0123
Epoch 1 | Batch 100 | Loss: 0.0061
Epoch 1 | Batch 110 | Loss: 0.0133
Epoch 1 | Batch 120 | Loss: 0.1046
Epoch 1 | Batch 130 | Loss: 0.0029
Epoch 1 | Batch 140 | Loss: 0.0040
Epoch 1 Finished | Avg Loss: 0.0635 | Acc: 98.07% | Time: 50.14s
Epoch 2 | Batch 0 | Loss: 0.0012
Epoch 2 | Batch 10 | Loss: 0.0007
Epoch 2 | Batch 20 | Loss: 0.0027
Epoch 2 | Batch 30 | Loss: 0.0831
Epoch 2 | Batch 40 | Loss: 0.0012
Epoch 2 | Batch 50 | Loss: 0.0028
Epoch 2 | Batch 60 | Loss: 0.0010
Epoch 2 | Batch 70 | Loss: 0.0010
Epoch 2 | Batch 80 | Loss: 0.0007
Epoch 2 | Batch 90 | Loss: 0.0005
Epoch 2 | Batch 100 | Loss: 0.1189
Epoch 2 | Batch 110 | Loss: 0.0010
Epoch 2 | Batch 120 | Loss: 0.0022
Epoch 2 | Batch 130 | Loss: 0.2529
Epoch 2 | Batch 140 | Loss: 0.0013
Epoch 2 Finished | Avg Loss: 0.0347 | Acc: 98.57% | Time: 52.67s
Epoch 3 | Batch 0 | Loss: 0.0051
Epoch 3 | Batch 10 | Loss: 0.0029
Epoch 3 | Batch 20 | Loss: 0.0013
Epoch 3 | Batch 30 | Loss: 0.0007
Epoch 3 | Batch 40 | Loss: 0.0002
Epoch 3 | Batch 50 | Loss: 0.0002
Epoch 3 | Batch 60 | Loss: 0.0002
Epoch 3 | Batch 70 | Loss: 0.0000
Epoch 3 | Batch 80 | Loss: 0.0001
Epoch 3 | Batch 90 | Loss: 0.0001
Epoch 3 | Batch 100 | Loss: 0.0193
Epoch 3 | Batch 110 | Loss: 0.0000
Epoch 3 | Batch 120 | Loss: 0.0000
Epoch 3 | Batch 130 | Loss: 0.0138
Epoch 3 | Batch 140 | Loss: 0.0941
Epoch 3 Finished | Avg Loss: 0.0150 | Acc: 99.50% | Time: 55.26s

```