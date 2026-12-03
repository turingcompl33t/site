+++
title = 'Network Robustness and Normalization'
date = 2026-12-02
slug = 'makemore-batchnorm'
description = 'Implementing Batch Normalization for a Small Network, and Exploring Network Robustness with Some Visualization Tools'
tags = ['ai', 'language-models', 'neural-networks']
+++

In the [prior post]({{< relref "2026-11-17-makemore-init" >}}) in this series, I improved the performance of a neural network by correcting initialization issues. The post explored the idea that initialization is an important factor in the overall performance of the network, and I looked at specific interventions to apply to achieve better performance through proper initialization. 

The post concluded that initialization is important, but it's brittle, and in practice it's hard to arrive at good initialization settings for deep networks. The example worked well because the network is small (only a single hidden layer). Deriving similarly-optimized values empirically for deeper networks would be much harder (if not infeasible).

In this post, we'll explore a more scalable approach to robust optimization with neural networks: normalization. We'll implement the influential [batch normalization](https://arxiv.org/abs/1502.03167) technique from scratch with our toy network, and then we'll analyze how interventions like initialization settings and normalization influence the network's internals to improve performance. 

All of the code for this post is in my [`makemore-and-friends` repository](https://github.com/turingcompl33t/makemore-and-friends/tree/master) on GitHub. As before, I derived the content for this post by following along with Andrej Karpathy's [YouTube series](https://www.youtube.com/watch?v=P6sfmUTpUmc&t=6304s) on neural networks and language models.

## TL;DR

- We [implement batch normalization](#implementing-batch-normalization) for a toy network, and discuss the ramifications of the coupling it introduces between examples in the forward pass
- We discuss a [real-world example](#a-real-world-example-resnet) of batch normalization in ResNet, and [review PyTorch's implementation](#pytorchs-batchnorm1d) of `BatchNorm1d`
- We [modularize our own network implementation](#modularizing-the-implementation) to allow for more interesting experiments with deeper networks
- We [analyze the statistical properties](#analyzing-the-network) of a deeper network, [examine](#an-integration-test) how initialization errors manifest in these analyses, and [observe](#bringing-back-batchnorm) how batch normalization makes the network more robust to these kinds of errors 

## Implementing Batch Normalization

In the [previous post]({{< relref "2026-11-17-makemore-init" >}}) in this series, I worked through the process of deriving the optimal initialization settings for a small neural network. This initialization configuration came in the form of scaling, where we initialize parameter values randomly (e.g. sampled from a gaussian) and then multiply them by some scaling factor to update their magnitude. Scaling in this way allowed us to avoid high initial loss values and saturated activations.

In practice, the precise settings of such initialization scales are not as important today as they used to be, thanks to innovations in network architectures and training techniques. One such innovation is [normalization](https://en.wikipedia.org/wiki/Normalization_(machine_learning)), a technique that rescales the activation of hidden neurons within the network. 

To see how normalization helps train deep networks, consider the discussion from the previous post. We saw that it's desirable to have hidden-state pre-activations that are in a "Goldilocks zone"--not too small, and not too large. Values on the extremes produce activations that saturate, and ultimately lead to weaker optimization because gradients are lost during backpropagation.

[Batch normalization](https://arxiv.org/abs/1502.03167) is one example of a normalization technique that addresses this problem. The insight of batch normalization (or batch norm) is that **if we want the pre-activations to have a specific distribution, like unit gaussian, we can just normalize them** to have this property. Instead of searching for optimal values for the network's initialization in order to make the pre-activations look nice, we can just run a normalization step between the pre-activations and the activation function to ensure that the inputs look the way we want them to. 

Below, we'll implement batch norm on top of the neural network implementation from [last time]({{< relref "2026-11-17-makemore-init" >}}). The code for the first part of this post is in the [`mlp_batchnorm.ipynb`](https://github.com/turingcompl33t/makemore-and-friends/blob/master/makemore/src/notebooks/mlp_batchnorm.ipynb) notebook.

### The Forward Pass

The current state of our forward pass looks like:

```python
# embed the characters into vectors
emb = C[Xb]
# concatenate the vectors
embcat = emb.view(emb.shape[0], -1)
# hidden layer pre-activation
hpreact = embcat @ W1 + b1
# non-linearity (complete hidden layer)
h = torch.tanh(hpreact)
# output layer
logits = h @ W2 + b2
loss = F.cross_entropy(logits, Yb)  # loss function
```

As I alluded to above, the goal with batch norm is to normalize the hidden layer's pre-activations to ensure that the inputs to the activation function (in this case, tanh) are well-behaved. Therefore, we're interested in applying normalization to `hpreact`. This is a tensor that has shape:

```python
hpreact.shape
# torch.Size([32, 200])
```

This is the batch size (32) by the number of neurons in the hidden layer (200). The transformation that we want to implement for batch norm, as described in the [original paper](https://arxiv.org/abs/1502.03167), looks like this:

![Algorithm 1 from the batch normalization paper: compute the mini-batch mean and variance, normalize each input by subtracting the mean and dividing by the square root of the variance plus epsilon, then scale by gamma and shift by beta](img/batchnorm.png)
_Source: [Ioffe and Szegedy](https://arxiv.org/abs/1502.03167), Algorithm 1._

First we compute the mean across all pre-activations in the batch:

```python
hpreact.mean(dim=0, keepdim=True)
```

Here, `dim=0` selects the dimension that we reduce across, in this case the batch, which is dimension 0 of the tensor. `keepdim=True` prevents torch from squeezing out the leftover dimension:

```python
hpreact.mean(dim=0, keepdim=True).shape
# torch.Size([1, 200])
```

We can compute the standard deviation of the pre-activations analogously[^std-vs-var]:

```python
hpreact.std(dim=0, keepdim=True)
```

[^std-vs-var]: I use standard deviation here instead of variance, even though the paper explicitly computes variance. This is really just a shortcut. In the normalization step, the square root of the variance is taken (the denominator). Computing the standard deviation initially just cuts out this additional square root. [Later](#modularizing-the-implementation), I adopt the variance-based calculation to match the paper and PyTorch.

Now we can apply the transformation by subtracting the mean and dividing by the standard deviation, element-wise:

```python
hpreact = (hpreact - hpreact.mean(dim=0, keepdim=True)) / hpreact.std(dim=0, keepdim=True)
```

Notice that all of these operations are differentiable, so we can continue to optimize via gradient descent in the presence of batch norm.

The first three steps of the algorithm in the figure are now complete. We could in principle train with this transformation as-is. But we won't achieve a good result because it continues to force the distribution to be unit gaussian throughout training. In practice, we only want it to be this way at initialization. After the first forward pass, we want the optimization process to be able to guide how the distribution should look, within the confines of being roughly unit gaussian.

This is where the last component of the algorithm comes in: scale and shift. We add two additional trainable parameters to the network, thereby allowing the optimization process to guide the normalization layer:

```python
# in network initialization
bngain = torch.ones((1, hidden_layer_size))
bnbias = torch.zeros((1, hidden_layer_size))
```

We integrate these with the calculation:

```python
hpreact = (hpreact - hpreact.mean(dim=0, keepdim=True)) / hpreact.std(dim=0, keepdim=True)
hpreact = bngain * hpreact + bnbias
```

This completes the implementation of batch norm for this small network. Now we can optimize and compare the performance with our previous runs. With batch normalization applied, I achieve the following train and validation losses:

```
train = 2.0668270587921143
val   = 2.104844808578491
```

The results are comparable to what we've observed previously (see the [loss log](#unabridged-loss-log)). We shouldn't expect to see huge changes here, though, because this network is so simple. In the [previous post]({{< relref "2026-11-17-makemore-init" >}}) we were able to efficiently compute the way the initialization should look in order to make the pre-activations behave, which is the same thing that batch normalization achieves here. In a deeper network, however, such a manual calculation would likely be infeasible, and this is where the real benefit of this technique would show. Where well-behaved pre-activations might be difficult or impossible to obtain through initialization alone in such a situation, applying a batch norm layer remains straightforward.

### The Cost of Stability

Batch normalization adds a strange feature to our network: coupling between the individual examples in a batch.

Originally, we added batches to make training more efficient. Without a normalization step, the batch computation effectively treated each example independently, and the batch was merely an efficiency addition.

Now, however, with batch norm, examples are no longer independent. The pre-activations, and therefore the final logits the network produces, are now a function of both an individual example and all of the other examples that are included in its batch, via the mean and standard deviation calculations.

This coupling introduces a kind of "jitter" for the activations. The activation values for a particular example now depend on the other examples that are included in the same batch, thanks to the normalization step. This ultimately influences the logits produced by the network's output layer as well.

This sounds like a bad thing, and conceptually it is. In practice, however, this "jitter" introduces a kind of regularization. It's harder for the network to overfit, and it reduces the need for explicit regularizers like [dropout](https://dl.acm.org/doi/10.5555/2627435.2670313)[^paper].

[^paper]: See the [batch norm paper](https://arxiv.org/pdf/1502.03167), section 3.4.

### Sampling with Batch Norm

The coupling that batch norm introduces among the examples in a batch creates another problem. How do we sample from this network now that the concept of the batch is baked into the forward pass? If we only have a single example, what values do we use for the batch mean and standard deviation when we apply batch normalization?

The [paper](https://arxiv.org/abs/1502.03167) suggests the following answer: calibrate the batch norm for the entire training set one time, at the end of training. That is, compute the mean and standard deviation of the examples over the entire training set, and then save these values to use later during inference. In our setup, computing these values looks like:

```python
with torch.no_grad():
    emb = C[X_train]
    embcat = emb.view(emb.shape[0], -1)
    hpreact = embcat @ W1 + b1
    # measure mean / std over the entire training set
    bnmean = hpreact.mean(dim=0, keepdim=True)
    bnstd = hpreact.std(dim=0, keepdim=True)
```

Essentially, we run the forward pass for the entire training set, up to the pre-activations, and then calculate the batch norm statistics from this. We can then use these calibrated values in our evaluation code to compute the loss over a specified split:

```python
def split_loss(split) -> float:
    # ...
    # hpreact = (hpreact - hpreact.mean(dim=0, keepdim=True)) / hpreact.std(dim=0, keepdim=True)
    hpreact = (hpreact - bnmean) / bnstd
    # ...
```

This works, but it's inconvenient to have to run this separate step after training completes to calibrate the network's batch norm. An alternative solution is to compute the mean and standard deviation in a "running" manner, during training, updating them with each optimization step.

At network initialization, we establish tensors to track the mean and standard deviation for each activation in the hidden layer:

```python
# network initialization
bnmean_running = torch.zeros((1, hidden_layer_size))
bnstd_running = torch.ones((1, hidden_layer_size))
```

Then, in the training loop, we update these values by a small amount based on the batch mean and standard deviation computed in this iteration:

```python
# in training loop
with torch.no_grad():
    bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
    bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi
```

Note that we're not learning these running values with gradient descent (the `no_grad()` context manager makes that even more explicit). Instead, we're just updating them via small nudges in each iteration[^momentum].

[^momentum]: The magnitude of this nudge is called the [_momentum_](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html) in the context of batch normalization. I describe this value in more detail [later](#pytorchs-batchnorm1d).

Now we can compare what we get from this method against the batch computation over the entire training set:

```python
(bnmean.abs() - bnmean_running.abs()).mean()
# tensor(0.0010)
(bnstd.abs() - bnstd_running.abs()).mean()
# tensor(0.0231)
```

The values are nearly identical. This is the way batch norm is implemented in PyTorch, and it will serve as the basis for our own implementation [later in this post](#modularizing-the-implementation).

## A Real World Example: ResNet

Now that we've completed a simple implementation of batch normalization, and explored its utility in the training process, it's useful to take a step back and examine how the technique is employed in a "real world" neural network. Doing so confirms the faithfulness of our implementation, and also provides an opportunity to discuss some of the distinctions between it and a production version.

We'll use the Residual Neural Network (ResNet) as this production exemplar. ResNet was introduced by the paper [_Deep Residual Learning for Image Recognition_](https://arxiv.org/abs/1512.03385) by He et al. in 2015. The architecture was revolutionary at the time it was introduced, and it won first place in both the 2015 [ILSVRC](https://www.reddit.com/r/MachineLearning/comments/3w88it/imagenet_ilsvrc_2015_results/) and [COCO](http://mscoco.org/dataset/#detections-challenge2015) computer vision competitions.

Our goal is to examine the implementation of ResNet and cross-reference it with our simple network that now includes batch normalization. For this, we'll reference the implementation of ResNet from [torchvision](https://github.com/pytorch/vision/tree/main) on [GitHub](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py).

The architecture diagram from the [original paper](https://arxiv.org/abs/1512.03385) compares ResNet (far right) with two alternative architectures for the ImageNet competition:

![Side-by-side architecture diagrams from the ResNet paper: VGG-19, a 34-layer plain network, and a 34-layer residual network whose stacked convolutional layers are bridged by skip connections](img/resnet_architecture.png)
_Source: [He et al.](https://arxiv.org/abs/1512.03385), Figure 3._

The architectural differences between ResNet and the others are unimportant for our purposes here. What is important is the fact that each box in the architecture diagram for ResNet, which represents a collection of layers in the network, is implemented by an instance of the [`Bottleneck`](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L108) class from the torchvision implementation[^basicblock].

[^basicblock]: The torchvision implementation also contains a [`BasicBlock`](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L59). The block that is utilized as the building block for the larger network is determined at construction time, via an [argument](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L169) passed to the constructor. The [comment](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L109) at the top of the `Bottleneck` class suggests that the `Bottleneck` implementation is a slightly refined version of `BasicBlock` that achieves better performance in practice.

There are a couple of different aspects of the implementation of `Bottleneck` relevant to the comparison with our implementation and employment of batch normalization. The first is the [class constructor](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L117) (`__init__`):

```python
class Bottleneck(nn.Module):

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        width = int(planes * (base_width / 64.0)) * groups
        # Both self.conv2 and self.downsample layers downsample the input when stride != 1
        self.conv1 = conv1x1(inplanes, width)
        self.bn1 = norm_layer(width)
        self.conv2 = conv3x3(width, width, stride, groups, dilation)
        self.bn2 = norm_layer(width)
        self.conv3 = conv1x1(width, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
```

This is where network initialization takes place, at the block level. The normalization step for the block is configured by the `norm_layer` parameter. If no explicit `norm_layer` is passed by the caller, the implementation defaults to an instance of `BatchNorm2d`--a two-dimensional implementation of batch normalization commonly used for image data.

So ResNet uses batch normalization, but the way it actually employs it is only evident in the forward pass, implemented by [`.forward()`](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L143):

```python
def forward(self, x: Tensor) -> Tensor:
    identity = x

    out = self.conv1(x)
    out = self.bn1(out)
    out = self.relu(out)

    out = self.conv2(out)
    out = self.bn2(out)
    out = self.relu(out)

    out = self.conv3(out)
    out = self.bn3(out)

    if self.downsample is not None:
        identity = self.downsample(x)

    out += identity
    out = self.relu(out)

    return out
```

The block structure is visible here in the forward pass, and a pattern repeats three times:

1. convolution
2. batch normalization
3. ReLU

This structure is analogous to the implementation in our simple network[^sanitized]:

[^sanitized]: The snippet below is sanitized a bit to focus only on the details relevant to this discussion.

```python
# linear
hpreact = embcat @ W1 + b1
# batchnorm
bnmeani = hpreact.mean(dim=0, keepdim=True)
bnstdi = hpreact.std(dim=0, keepdim=True)
hpreact = (hpreact - bnmeani) / bnstdi
hpreact = bngain * hpreact + bnbias
# nonlinearity
h = torch.tanh(hpreact)
```

Where ResNet employs a convolution, we use a linear layer because we're working with text data instead of images. Similarly, where ResNet uses ReLU for its nonlinearity, we use tanh.

It turns out that this is an archetypal structure in the forward pass of a neural network, reflected in both ResNet and our implementation:

1. transformation
2. normalization
3. nonlinearity

Furthermore, our preliminary results above point towards _why_ such a structure is common. A normalization step like batch normalization stabilizes the training process for a network; it allows us to achieve good behavior during optimization even when we can't determine an ideal initial setting for the network's parameters. Later on, we'll discuss stability in more detail, and look specifically at how normalization helps us achieve it.

## PyTorch's `BatchNorm1d`

We saw above that the default normalization layer in ResNet is `BatchNorm2d`, automatically applied in the constructor for `Bottleneck` if no caller-supplied normalization callback is provided. ResNet uses a two-dimensional implementation of batch normalization because the network is designed for computer vision tasks where the input has two-dimensional spatial structure. Our network is designed for text, and our implementation of batch normalization has only a single dimension. Luckily, PyTorch includes the implementation of a number of different [normalization layers](https://docs.pytorch.org/docs/2.15/nn.html#normalization-layers), including the one-dimensional implementation of batch normalization, [`BatchNorm1d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html#torch.nn.BatchNorm1d). 

Comparing our implementation with PyTorch's is instructive because it shows how our concepts are mapped onto a production machine learning library.

The signature for the class constructor looks like:

```python
class BatchNorm1d(num_features, eps=1e-05, momentum=0.1, affine=True, track_running_stats=True, device=None, dtype=None, *, bias=True)
```

The class documentation states that the module applies batch normalization over the input, according to the formula:

$$y = \frac{x - E[x]}{\sqrt{Var[x] + \epsilon}} * \gamma + \beta$$

A difference to notice between the PyTorch implementation and ours is that PyTorch expresses the normalization in terms of the mean and variance, whereas we do so in terms of mean and standard deviation. 

The only required, positional argument to the constructor is `num_features`, which determines the number of features in the input. In our implementation, we specified this dimension when initializing the gain and bias tensors:

```python
# initialization
bngain = torch.ones((1, hidden_layer_size))
bnbias = torch.zeros((1, hidden_layer_size))
```

And again when initializing the running estimates for batch mean and standard deviation:

```python
# initialization
bnmean_running = torch.zeros((1, hidden_layer_size))
bnstd_running = torch.ones((1, hidden_layer_size))
```

The `momentum` parameter controls the updates to the running mean and variance. In our implementation, we used a momentum of `0.001`:

```python
# in forward pass
with torch.no_grad():
    bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
    bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi
```

In `BatchNorm1d`, the default value for `momentum` is `0.1`, or 100x larger than our value. A heuristic that we can use here is that momentum can be larger with larger batch sizes. In our case, the small batch size of 32 suggests that a smaller value for `momentum` is appropriate.

The `affine` parameter controls whether the batch normalization layer contains learnable parameters. In our implementation, we called these gain (`bngain`) and bias (`bnbias`), while in PyTorch they are referred to as $\gamma$ and $\beta$. Our implementation always assumes that the normalization layer contains learnable parameters.

Finally, the `track_running_stats` parameter controls whether running estimates for batch mean and variance (or standard deviation) are kept during training. If this is disabled, we have to compute batch statistics at evaluation time. 

## Modularizing the Implementation

Now that we understand how both initialization and normalization are implemented for a neural network, we'll turn to a slightly-larger scale exploration of optimization stability and network robustness. To do this, we'll analyze how initialization and normalization influence different statistical properties of a network. 

Currently, the network architecture itself contains only a single hidden layer, but these properties are more evident once the network grows in depth. We'll therefore refactor the current network implementation to modularize it and make it easier to stack the layers we've already built into a deeper architecture.

All of the code for this portion of the post is in [`mlp_pytorch.ipynb`](https://github.com/turingcompl33t/makemore-and-friends/blob/master/makemore/src/notebooks/mlp_pytorch.ipynb) in my [`makemore`](https://github.com/turingcompl33t/makemore-and-friends/tree/master/makemore) repository.

### Refactoring the Linear Layer

First, we'll refactor our linear layer implementation to resemble the [`Linear`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html) layer from PyTorch:

```python
class Linear:

    def __init__(
        self,
        fan_in: int,
        fan_out: int,
        bias: bool = True,
        generator: Generator = Generator().manual_seed(1337),
    ) -> None:
        self.weight = (
            torch.randn((fan_in, fan_out), generator=generator) / fan_in**0.5
        )
        self.bias = torch.zeros(fan_out) if bias else None

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.out = x @ self.weight
        if self.bias is not None:
            self.out += self.bias
        return self.out

    def parameters(self) -> list[torch.Tensor]:
        return [self.weight] + ([] if self.bias is None else [self.bias])
```

Previously, the initialization for our hidden layer parameters looked like:

```python
kaiming_init_scale = (5 / 3) / ((BLOCK_SIZE * embedding_dimension) ** 0.5)
W1 = (
    torch.randn(
        (
            BLOCK_SIZE * embedding_dimension,
            hidden_layer_size,
        ),
        generator=g,
    )
    * kaiming_init_scale
)
b1 = torch.randn(hidden_layer_size, generator=g) * 0.01
```

The dimensions of the weight matrix and the bias vector are now specified explicitly by the parameters `fan_in` and `fan_out`; this keeps knowledge of the higher-level architecture out of the implementation of the layer. 

To initialize the weight matrix, we sample randomly from a gaussian and then scale by dividing by the square root of the `fan_in`. This is identical to the initialization performed previously through the `kaiming_init_scale`, apart from the fact that we don't apply the _gain_ (5/3) in the numerator[^previous]. We'll apply this later when we construct the network, outside of the layer itself.

[^previous]: See the [previous post]({{< relref "2026-11-17-makemore-init" >}}) for more details on Kaiming initialization.

### Refactoring the BatchNorm Layer

Next up is the implementation of the batch normalization layer. We've already discussed the signature of PyTorch's [`BatchNorm1d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html#torch.nn.BatchNorm1d) (see [above](#pytorchs-batchnorm1d)), and the refactor here is modeled on that implementation:

```python
class BatchNorm1d:
    def __init__(
        self, dim: int, eps: float = 1e-5, momentum: float = 0.1
    ) -> None:
        self.eps = eps
        self.momentum = momentum
        self.training = True
        # parameters (trained with gradient descent)
        self.gamma = torch.ones(dim)
        self.beta = torch.zeros(dim)
        # buffers (trained with running momentum update)
        self.running_mean = torch.zeros(dim)
        self.running_var = torch.ones(dim)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        # batch mean
        xmean = x.mean(0, keepdim=True) if self.training else self.running_mean
        # batch variance
        xvar = x.var(0, keepdim=True) if self.training else self.running_var

        xhat = (x - xmean) / torch.sqrt(xvar + self.eps)
        self.out = self.gamma * xhat + self.beta

        # update the buffers
        if self.training:
            with torch.no_grad():
                self.running_mean = (
                    1 - self.momentum
                ) * self.running_mean + self.momentum * xmean
                self.running_var = (
                    1 - self.momentum
                ) * self.running_var + self.momentum * xvar

        return self.out

    def parameters(self) -> list[torch.Tensor]:
        return [self.gamma, self.beta]
```

Our _gain_ and _bias_ parameters for the batch normalization layer are now called `gamma` and `beta` to match the implementation in PyTorch, but their initialization is identical. The implementation of the forward pass is also identical, apart from the fact that we now express the standard deviation in terms of the variance, and add an epsilon term to the normalization step to provide numerical stability.

This implementation always assumes that the layer has learnable parameters (`affine=True` in PyTorch) and that running stats for batch mean and variance are maintained (`track_running_stats=True`).

### Refactoring the Nonlinearity

Finally, we pull out the nonlinearity, hyperbolic tangent, to its own layer:

```python
class Tanh:
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.out = torch.tanh(x)
        return self.out

    def parameters(self) -> list[torch.Tensor]:
        return []
```

This layer doesn't need any initialization because it doesn't have any proper state, like learnable parameters. It does have an instance variable, `out`, which stores the output after applying the `tanh` function. We'll use this variable later to extract the activations of our network.

## Analyzing the Network

Now that all of the individual network layers are modularized, we can construct deeper networks and examine them in more detail to see how factors like initialization and normalization influence stability.

To construct our network, we set some fixed values for the embedding dimension and the hidden layer size. See my post on [makemore MLP]({{< relref "2026-08-22-makemore-mlp" >}}) for further details on what aspects of the architecture these variables control.

```python
# the character embedding dimension
embedding_dimension = 10
# the number of neurons in the hidden layer
hidden_layer_size = 100

g = torch.Generator().manual_seed(2147483647)
```

Then, we construct the network itself out of the components we just defined. For now we elide normalization layers to assess the properties of the network without them. [Later](#bringing-back-batchnorm), we'll add them back in and observe how it changes things.

```python
# embedding layer
C = torch.randn((len(vocab), embedding_dimension), generator=g)
layers = [
    Linear(embedding_dimension * BLOCK_SIZE, hidden_layer_size, generator=g),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    Tanh(),
    Linear(hidden_layer_size, len(vocab), generator=g),
]
```

The network has five hidden layers, arranged sequentially, following the "linear then nonlinearity" motif describe [previously](#a-real-world-example-resnet).

To complete network initialization, we apply some of the initialization tweaks discussed in the [previous post]({{< relref "2026-11-17-makemore-init" >}}):

```python
with torch.no_grad():
    # make last layer less confident
    layers[-1].weight *= 0.1
    # all other layers, apply gain
    for layer in layers[:-1]:
        if isinstance(layer, Linear):
            layer.weight *= 5 / 3

parameters = [C] + [p for layer in layers for p in layer.parameters()]
print(sum(p.nelement() for p in parameters))
for p in parameters:
    p.requires_grad = True
```

Scaling down the initial parameters for the final layer fixes the network's high initial loss. For all linear layers that are not the output layer, we apply a _gain_ to the layer's parameters. The general principle of applying a gain here comes from [_Delving Deep into Rectifiers_](https://arxiv.org/abs/1502.01852), and some of the intuition surrounding it is discussed in my [previous post]({{< relref "2026-11-17-makemore-init" >}}). The specific value of `5/3` for _gain_ comes from PyTorch's [initialization implementation](https://docs.pytorch.org/docs/2.14/nn.init.html#torch.nn.init.calculate_gain) where it is the recommended gain value for the tanh activation function.

The optimization loop code is effectively unchanged from the hand-rolled version shown earlier in this post. The complete source is available [on GitHub](https://github.com/turingcompl33t/makemore-and-friends/blob/master/makemore/src/notebooks/mlp_pytorch.ipynb).

With the network initialized and the optimization steps available, we can start to analyze our network with an eye towards how initialization influences various statistical properties. The following sections each describe an individual property we can examine and how it can be used to detect improper initialization.

### The Activation Distribution

The first property we can examine is the _activation distribution_. This is the distribution of values produced by each of the network's tanh layers. We can run optimization for a single step and then plot the distribution of these activations for each tanh layer in the network:

![Histogram of tanh activations for layers 1, 3, 5, 7, and 9 with gain 5/3. Layer 1 spikes sharply at -1 and 1, while the deeper layers have similar, roughly flat distributions with mild bumps at the extremes](img/activation_baseline_initial.png)

We can see a couple of things in this initial plot. Layer 1 has the highest proportion of activations that are saturated at the extremes (-1 and 1). After this, the remaining four layers show relatively similar distributions for their activations. 

We haven't applied batch normalization yet, so the reason that the distribution of our activations looks reasonable is because we applied scaling to the weights in each linear layer of the network. Specifically, we initialize the weights to be randomly sampled from a gaussian (mean 0, variance 1), and then scaled according to [Kaiming init](https://docs.pytorch.org/docs/2.14/nn.init.html#torch.nn.init.kaiming_normal_).

We can see the effect of this initialization by updating the scaling and re-plotting the activations. For instance, if we set the gain to `1` instead of `5/3` (effectively, no gain) the distribution looks like:

![Histogram of tanh activations for layers 1 through 9 with gain 1. Layer 1 is spread across the full range from -1 to 1, and each deeper layer is progressively more concentrated around zero](img/activation_baseline_low.png)

Now the activations trend towards zero as we progress deeper into the network in the forward pass. tanh is a "squashing" function, so without the gain applied at each layer, the values continue to get smaller through each layer.

Setting the gain to a value that is too high, like `3`, is also problematic:

![Histogram of tanh activations for layers 1 through 9 with gain 3. Every layer has tall spikes at -1 and 1 and very few values in between, showing heavy saturation](img/activation_baseline_high.png)

Now the inputs to the activation function are too high in magnitude, resulting in most of the activations being saturated at the extremes of the distribution (-1 and 1).

### Activation Gradient Distribution

We can perform the same analysis on the backward pass of the network by inspecting the distribution of the gradients. Here, we plot the distribution of the gradients for each of the tanh layers in the network:

![Histogram of gradients for tanh layers 1 through 9 with gain 5/3. All five layers overlap as similar bell-shaped curves centered at zero, spanning roughly -0.001 to 0.001](img/gradient_baseline_initial.png)

The gradient distribution looks reasonable. In general, the property we hope to observe is that all of the layers here have roughly the same distribution, and the gradients are not shrinking or exploding as we progress backward through the network.

We can again play with the gain here to see how an improperly initialized network manifests in the gradients. With a gain of `0.5` (too low):

![Histogram of gradients for tanh layers 1 through 9 with gain 0.5. Layer 9 has the widest, flattest distribution, and each earlier layer is progressively narrower and taller, with layer 1 a sharp spike at zero](img/gradient_baseline_low.png)

The final layer has the widest, flattest distribution, and each earlier layer is progressively narrower, concentrating around zero. Gradients vanish as they flow backward. With a gain of `3` (too high):

![Histogram of gradients for tanh layers 1 through 9 with gain 3. Layer 1 has the widest, flattest distribution, and each later layer is progressively narrower and taller, with layer 9 peaking sharply near zero](img/gradient_baseline_high.png)

The opposite occurs. The first layer has the widest, flattest distribution and each later layer is progressively narrower and taller, with the final layer concentrating near zero. Gradients explode as we progress through the backward pass. In both cases, the gradient distributions change as we progress backwards through the network, and this phenomenon indicates instability.

### Weight Gradient Distribution

We can perform the same analysis of the gradient distribution for the weight matrices in the network's linear layers. Where the gradient distribution for the activations looked good with a gain of `5/3`, the same distribution for the weight matrices tells a different story:

![Histogram of weight gradients for the linear layers 0 through 11 at initialization. Layers 0 through 9 are narrow spikes at zero, while the final layer 11, shaped 100 by 27, spreads far wider, from about -0.14 to 0.15](img/weight_baseline.png)

The final layer has gradients that are much larger in magnitude than the remainder of the layers. We can see this more clearly in a tabular representation of the analysis:

| Layer | Shape | Std | Grad:Data Ratio |
|------:|:------|----:|----------------:|
| 0 | (27, 10) | 1.365078e-03 | 1.364090e-03 |
| 1 | (30, 100) | 1.207430e-03 | 3.871660e-03 |
| 3 | (100, 100) | 1.096730e-03 | 6.601988e-03 |
| 5 | (100, 100) | 9.893572e-04 | 5.893091e-03 |
| 7 | (100, 100) | 8.623432e-04 | 5.158124e-03 |
| 9 | (100, 100) | 7.388576e-04 | 4.415211e-03 |
| 11 | (100, 27) | 2.364824e-02 | 2.328203e+00 |

The gradients in the last layer are about 10x greater than those for the remainder of the layers, meaning that we would be training this layer 10x faster than the others.

Another way of seeing this is the _gradient to data ratio_: what is the scale of the gradient relative to the scale of the data? This focuses the analysis on the thing that actually matters, because the magnitude of the gradient matters only insofar as it influences the parameter update that will occur. When we look at this ratio, we see that the values of the gradients are generally 1000x smaller than the values in the data, apart from the final layer, which has gradients that are slightly larger than the data.

In this particular instance, we introduced this problem by scaling the final linear layer in order to fix the high initial loss. Luckily, the problem largely fixes itself after a small number of iterations (here, after 1,000):

![Histogram of weight gradients for linear layers 0 through 11 after 1,000 training iterations. Most layers now share a similar bell-shaped distribution centered at zero, and the final layer is much closer to the others](img/weight_baseline_fixed.png)

### Update to Data Ratio

As a final analysis, we can refine the gradient to data ratio from above to examine the _update to data ratio_. I said there that the magnitude of the gradient only matters insofar as it influences the parameter update that occurs. The update to data ratio measures this explicitly, by accounting for both the gradient magnitude relative to the data as well as the learning rate, thereby capturing exactly the feature that we'd like to examine.

To enable this analysis, we add a new statistic-tracking line in the optimization loop:

```python
with torch.no_grad():
    ud.append([(lr*p.grad.std() / p.data.std()).log10().item() for p in parameters])
```

We compare the standard deviation of the update with the standard deviation of the data; we apply a logarithm to make the resulting plot nicer to look at. Now we can visualize how this ratio changes, for each of the weight parameter tensors, over 1000 iterations of optimization:

![Log10 update-to-data ratio over 1,000 iterations for weight parameters 0 through 11, with a black reference line at -3. The embedding, param 0, tracks the reference line, the hidden layers sit slightly above it around -2.5, and the final layer, param 11, starts near -0.8 and drifts down to about -1.5](img/udr_baseline_initial.png)

The plot includes a reference line at `1e-3`, which represents the case where updates are 1000x smaller in magnitude than the data[^udr]. We see that the embedding matrix follows this reference quite closely and the hidden layers are nearby, but the final linear layer has a ratio that is much higher than the rest (although it does fall off after several hundred iterations). This layer is an outlier for the same reason discussed above: we artificially shrunk the weights in this tensor to shrink the logits and avoid high initial loss.

[^udr]: `1e-3` is a heuristic. It means each step changes a weight by about 0.1% of its scale, which is small enough that noisy mini-batch updates average out and large enough that weights can move substantially over a few thousand steps.

We determined our learning rate in the [previous post]({{< relref "2026-11-17-makemore-init" >}}) through some experimentation; we know the value is reasonable, so it's not surprising that our ratios here look good. We can examine how this plot changes when we tweak the learning rate. With a learning rate that is too low (`0.001`), the ratio for most of the layers falls well under the reference:

![Log10 update-to-data ratio over 1,000 iterations with learning rate 0.001. Params 0 through 9 sit far below the -3 reference line, between about -6 and -5, while the final layer, param 11, stays just above it near -2.7](img/udr_baseline_low.png)

And if the learning rate is too high (`1`) they all sit well above it:

![Log10 update-to-data ratio over 1,000 iterations with learning rate 1. Every parameter sits far above the -3 reference line: params 0 through 9 around -1.5, and the final layer, param 11, near -0.5](img/udr_baseline_high.png)

## An Integration Test

We've now seen four different analysis tools we can use to diagnose issues in a neural network:

- The [activation distribution](#the-activation-distribution) produced by the network's nonlinearities
- The [gradient distribution](#activation-gradient-distribution) for these same nonlinearities
- The gradient distribution for the weight matrices maintained by the [linear layers](#weight-gradient-distribution)
- The [update-to-data ratio](#update-to-data-ratio) for the network's weight matrices as a function of training step

Each of these tools inspects a different part of the network's architecture, and reveals faulty design and configurations in slightly different ways. Put another way, errors in the network _manifest_ differently across these four analyses. We've seen some examples of how these errors manifest in isolation above. Now, I want to look at how a single initialization error manifests across all four of the tools.

[He et al.](https://arxiv.org/abs/1502.01852) tell us to scale our weights at initialization time by dividing by the square root of the layer's fan-in[^in-or-out]. Suppose that we neglect to apply this scaling:

[^in-or-out]: This is a simplification. The [paper](https://arxiv.org/abs/1502.01852) actually describes how we can scale by dividing by the square root of the fan-in or the square root of the fan-out. The former optimizes for stability in the forward pass while the latter for stability in the backward pass. They find that, in practice, both work.

```python
class Linear:
    def __init__(self, ...) -> None:
        # ...
        self.weight = (
            torch.randn((fan_in, fan_out), generator=generator) # / fan_in**0.5
        )
```

The error manifests across all four analyses. The activations are clearly saturated at the extremes:

![Histogram of tanh activations for layers 1 through 9 without fan-in scaling. Every layer has towering spikes at -1 and 1 and almost nothing in between, showing near-total saturation](img/activation_integration.png)

The gradients for the activations differ significantly in magnitude across the layers:

![Histogram of activation gradients for tanh layers 1 through 9 without fan-in scaling. Layer 9 is a tall, narrow spike at zero, while layer 1 is nearly flat and stretches from about -3.4 to 2.3, so gradient scale differs enormously across layers](img/gradient_integration.png)

As do the gradients for the network's weight matrices:

![Histogram of weight gradients for linear layers 0 through 11 without fan-in scaling. Most layers are a narrow spike at zero, but layer 0 spreads from about -11 to 7 and layer 1 from about -2.4 to 2.5](img/weight_integration.png)

And finally, after 1000 iterations of optimization, the layers in our network are clearly learning at very different rates:

![Log10 update-to-data ratio over 1,000 iterations without fan-in scaling. The parameters fan out into separate bands spanning three orders of magnitude, from param 11 and param 0 near -1.5 down to param 9 near -4, with the -3 reference line in the middle](img/udr_integration.png)

## Bringing Back BatchNorm

Finally, we'll now update the network architecture to implement batch normalization, and look at how this stabilizes the network.

The construction of the network now looks like:

```python
# embedding layer
C = torch.randn((len(vocab), embedding_dimension), generator=g)
layers = [
    Linear(embedding_dimension * BLOCK_SIZE, hidden_layer_size, generator=g),
    BatchNorm1d(hidden_layer_size),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    BatchNorm1d(hidden_layer_size),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    BatchNorm1d(hidden_layer_size),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    BatchNorm1d(hidden_layer_size),
    Tanh(),
    Linear(hidden_layer_size, hidden_layer_size, generator=g),
    BatchNorm1d(hidden_layer_size),
    Tanh(),
    Linear(hidden_layer_size, len(vocab), generator=g),
    BatchNorm1d(len(vocab)),
]
```

We follow the transform, normalization, nonlinearity motif described [earlier](#a-real-world-example-resnet). We also have to change one line in the initialization scaling setup to account for the fact that the final layer is now a `BatchNorm1d`:

```python
with torch.no_grad():
    # make last layer less confident
    # was: layers[-1].weight *= 0.1
    layers[-1].gamma *= 0.1
```

Now, suppose that we make two errors in our initialization:

- We don't apply the scaling to the weight matrices of the linear layers
- We don't apply any gain to the scaling of these same weight matrices

Now, the weight matrices for our linear layers are just initialized as random samples from a unit gaussian. We saw before that just applying one of these errors (failing to scale by the square root of the fan-in) caused errors to manifest across all of the various analyses we performed. Now, in the presence of normalization, the network still largely behaves.

The activations look good:

![Histogram of tanh activations for layers 2 through 14 with batch normalization and no weight scaling. All five layers overlap with a broad, fairly even spread across -1 to 1 and only mild bumps toward the extremes](img/activation_batchnorm.png)

As do the gradients for the activations:

![Histogram of activation gradients for tanh layers 2 through 14 with batch normalization. All five layers are similar bell-shaped curves centered at zero within about ±0.01, with deeper layers slightly taller and narrower](img/gradient_batchnorm.png)

The gradients for the weight matrices are not ideal, but they don't explode or vanish completely like we saw previously:

![Histogram of weight gradients for the linear layers with batch normalization. Most layers overlap as narrow peaks at zero within about ±0.005, while the final layer, param 21, is a much taller spike and the embedding, param 0, has wide tails out to about ±0.025](img/weight_batchnorm.png)

The biggest issue arises in the updates. With poor initialization, our updates are about 10x smaller than we want:

![Log10 update-to-data ratio over 1,000 iterations with batch normalization and the original learning rate. Every parameter sits below the -3 reference line: the embedding, param 0, climbs to about -3.25, and the rest settle between about -4.25 and -3.75](img/udr_batchnorm.png)

We can recover solid performance here by updating the learning rate (multiplying it by 10):

![Log10 update-to-data ratio over 1,000 iterations with batch normalization and a 10x higher learning rate. The hidden layers settle just above the -3 reference line, params 1 and 21 near -2.6, and the embedding, param 0, near -2.1](img/udr_batchnorm_fixed.png)

Now the updates are roughly in line with where they should be.

In general, in the presence of normalization, most of the network's statistical properties sit within a reasonable range, even when the network is initialized poorly. Even though the linear layers are not scaled properly here, we can still expect this network to optimize relatively efficiently. This demonstrates why normalization is key enabling factor in training deeper networks: it makes the network robust to non-ideal initial settings by stabilizing the optimization process.

## Appendix

This section contains additional content for this post.

### Unabridged Loss Log

This contains the unabridged loss log, with results continued from the [previous post]({{< relref "2026-11-17-makemore-init" >}}).

Baseline:

```
train = 2.1189258098602295
val   = 2.160738468170166
```

After fixing the initial loss:

```
train = 2.0693347454071045
val   = 2.1326169967651367
```

After fixing `tanh` saturation:

```
train = 2.036147117614746
val   = 2.101691484451294
```

After adding Kaiming initialization:

```
train = 2.0376644134521484
val   = 2.106989622116089
```

With batch normalization:

```
train = 2.0668270587921143
val   = 2.104844808578491
```
