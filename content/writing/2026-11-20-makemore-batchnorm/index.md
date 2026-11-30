+++
title = 'TODO'
date = 2026-11-20
slug = 'makemore-batchnorm'
description = 'TODO'
tags = ['ai', 'language-models', 'neural-networks']
draft = true
+++

In the [prior post]({{< relref "2026-11-17-makemore-init" >}}) in this series, we worked through (a simplification of) the techniques in [_A Neural Probabilistic Language Model_](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf) (Bengio et al., 2003) to build a multi-layer perceptron that performs next-token prediction.

## TL;DR

TODO

## Notes

the precise settings of the init scales are not as important today as they used to be, thanks to modern innovations

batch normalization is one such innovation; [batchnorm paper](https://arxiv.org/abs/1502.03167); makes it possible to train deep networks reliably

we saw before a desirable property of our hidden state pre-activations; not too small, and not too large; such values produce activations that saturate, and ultimately lead to weaker optimization (gradients are lost during backprop)

want this to be roughly unit gaussian (mean 0, variance 1)

insight from batchnorm -> just take hidden states and normalize them to be guassian because that is what we want

**starting work**

current state of the forward pass:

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

interested in the hidden states, pre-activation:

```python
hpreact = embcat @ W1 + b1
```

this has shape:

```python
hpreact.shape
# torch.Size([32, 200])
```

this is the batch size (32) by the number of neurons in the hidden layer (200)

the transformation that we want to implement looks like this:

![batchnorm](batchnorm.png)

first we compute the mean across all pre-activations in the batch:

```python
hpreact.mean(dim=0, keepdim=True)
```

`dim=0` selects the dimension that we reduce across, in this case the batch, which is dimension 0 of the tensor. `keepdim=True` prevents torch from squeezing out the leftover dimension:

```python
hpreact.mean(dim=0, keepdim=True).shape
# torch.Size([1, 200])
```

we can compute the standard deviation of the pre-activations analogously:

```python
hpreact.std(dim=0, keepdim=True)
```

now we need to apply the transformation:

```bash
hpreact = (hpreact - hpreact.mean(dim=0, keepdim=True)) / hpreact.std(dim=0, keepdim=True)
```

notice that all of these operations are differentiable, so this is valid from the perspective of we can continue to optimize via gradient descent in the presence of batchnorm.

we could in-principle train with this transformation as-is. but we wont achieve a good result because it continues to force the distribution to be unit guassian throughout training. we only want it to be this way at initialization. after this, we want the optimization process to be able to guide how the distribution should look.

this is where the last component of the algorithm comes from, scale and shift; we make this work by adding new parameters that are learned during the optimization process that control the scale and shift:

```python
bngain = torch.ones((1, hidden_layer_size))
bnbias = torch.zeros((1, hidden_layer_size))
```

and then we integrate these with the calculation:

```python
hpreact = (hpreact - hpreact.mean(dim=0, keepdim=True)) / hpreact.std(dim=0, keepdim=True)
hpreact = bngain * hpreact + bnbias
```

now the network has more ability to "play" with this distribution.

now we can optimize and check performance.

```
train = 2.0668270587921143
val   = 2.104844808578491
```

the results are comparable to what we've observed previously; see the [loss log](#unabridged-loss-log). we dont expect to see huge changes here though because this network is so simple. in the [previous post]({{< relref "2026-11-17-makemore-init" >}}) we were able to efficiently compute the way the initialization should look in order to make the pre-activations look the way they should. in a deeper network, however, such a manual calculation would likely be infeasible, and this is where the real benefit of this technique would show. applying a batchnorm layer in such cases is straightforward.

typical to apply batchnorm layers throughout the network after linear layers like we have here.

## the cost of stability

batchnorm added a strange feature to our network

we added batches to make training more efficient; this is fine. previously, the batch computation effectively treated each example independently, and the batch was merely an efficiency addition

now, however, with batchnorm, examples are no longer independent. the pre-activations, and therefore the final logits the network produces, are now a function of an individual example, and all of the other examples that are included in its batch

introduces "jitter" for the activations, and therefore the logits, that depends on the other examples

might think this is a bad thing, but actually ends up being a kind of regularization; makes it harder for the network to overfit

no one likes this fact that examples in a batch are coupled mathematically; people have been trying to remove it because they don't like this property, but its hard because it works well

## next thing

how do we sample from this network now that the concept of the batch is baked into the forward pass? the network expects batches

the paper suggests the following

calibrate the batchnorm for the entire training set one time, at the end of training.

```python
with torch.no_grad():
    emb = C[X_train]
    embcat = emb.view(emb.shape[0], -1)
    hpreact = embcat @ W1 + b1
    # measure mean / std over the entire training set
    bnmean = hpreact.mean(dim=0, keepdim=True)
    bnstd = hpreact.std(dim=0, keepdim=True)
```

we basically just run the forward pass for the entire training set, up to the pre-activations, and then calculate the batchnorm stats.

then we use these calibrated values in our evaluation code:

```python
def split_loss(split) -> float:
    # ...
    # hpreact = (hpreact - hpreact.mean(dim=0, keepdim=True)) / hpreact.std(dim=0, keepdim=True)
    hpreact = (hpreact - bnmean) / bnstd
    # ...
```

the result is essentially identical:

```
train = 2.0668270587921143
val   = 2.1049270629882812
```

we can also compute this in a running manner during training, instead of in a separate step after training:

```python
# network initialization
bnmean_running = torch.zeros((1, hidden_layer_size))
bnstd_running = torch.ones((1, hidden_layer_size))

# in training loop
with torch.no_grad():
    bnmean_running = 0.999 * bnmean_running + 0.001 * bnmeani
    bnstd_running = 0.999 * bnstd_running + 0.001 * bnstdi
```

the running values are not updated with gradient descent; they're just updated via small nudges in each iteration.

now we can compare what we get from this method vs the batch computation over the entire training set

```python
(bnmean.abs() - bnmean_running.abs()).mean()
# tensor(0.0010)
(bnstd.abs() - bnstd_running.abs()).mean()
# tensor(0.0231)
```

and they have almost no effect on the final loss values:

```
train = 2.066591501235962
val   = 2.1050572395324707
```

this is the way batchnorm is implemented in pytorch

## A Real World Example: ResNet

Now that we've completed a simple implementation of batch normalization, and explored its utility in the training process, its useful to take a step back and examine how the technique is employed in a "real world" neural network. Doing so confirms the faithfulness of our implementation, and also provides an opportunity to discuss some of the distinctions between it and a production version.

We'll use the Residual Neural Network (ResNet) as this production exemplar. ResNet was introduced by the paper [_Deep Residual Learning for Image Recognition_](https://arxiv.org/abs/1512.03385) by He et al. in 2015. The architecture won first place in both the 2015 [ILSVRC](https://www.reddit.com/r/MachineLearning/comments/3w88it/imagenet_ilsvrc_2015_results/) and [COCO](http://mscoco.org/dataset/#detections-challenge2015) computer vision competitions.

Our goal is to examine the implementation of ResNet and cross-reference it with our simple network that now includes batch normalization. For this, we'll reference the implementation of ResNet from [torchvision](https://github.com/pytorch/vision/tree/main) on [GitHub](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py).

The architecture diagram from the [original paper](https://arxiv.org/abs/1512.03385) compares ResNet (far right) with two alternative architectures for the ImageNet competition:

![resnet architecture](https://debuggercafe.com/wp-content/uploads/2021/04/resnet_architecture-2.png)

The architectural differences between ResNet and the others are unimportant for our purposes here. What is important is the fact that each box in the architecture diagram for ResNet, which represents a layer in the network, is implemented by an instance of the [`Bottleneck`](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L108) class from the torchvision implementation[^basicblock].

[^basicblock]: The torchvision implementation also contains a [`BasicBlock`](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L59). The block that is utilized as the building block for the larger network is determined at construction time, via an [argument](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L169) passed to the constructor. The [comment](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L109) at the top of the `Bottleneck` class suggests that the `Bottleneck` implementation is a slightly refined version of `BasicBlock` that achieves better performance in practice.

There are a couple different aspects of the implementation of `Bottleneck` relevant to the comparison with our implementation and employment of batch normalization. The first is the [class constructor](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L117) (`__init__`):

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

So ResNet uses batch normalization, but the way it actually employs it is only evident in the foward pass, implemented by [`.forward()`](https://github.com/pytorch/vision/blob/4174d08e42fb04453a373a1208bb086913347adf/torchvision/models/resnet.py#L143):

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

The block structure is visible here in the constructor, and a pattern repeats three times:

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

Where ResNet employs a convolution, we use a linear layer because we're working with text data instead of images. Similarly, where ResNet uses ReLU for its nonlinearity, we use hyberolic tangent.

It turns out that this is an archetypal structure in the forward pass of a neural network, reflected in both ResNet and our implementation:

1. transformation
2. normalization
3. nonlinearity

Furthermore, our prelimary results above point towards _why_ such a structure is common. A normalization step like batch normalization stabilizes the training process for a network; it allows us to achieve good behavior during optimization even when we can't determine an ideal initial setting for the network's parameters. In the next sections, we'll discuss stability in more detail, and look specifically at how normalization helps us achieve it.

## pytorch batchnorm comparison

link here: https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html

things to look at:

- number of features
- momentum: the `0.001` in our example, when using running stats for computing the mean and std over the entire training set; heuristic is can use a higher momentum with larger batch sizes
- affine controls whether we include the bngain and bnbias terms as learnable parameters
- track_running_stats does the obvious thing

## pytorch-ifying the code

linear layer from pytorch: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html

bathnorm 1d layer from pytorch: https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html#torch.nn.BatchNorm1d

the interaction between the gain setting (5/3) and the resulting distribution of the activations (outputs of the tanh layers)

no gain means that the values collapse to zero because we have all of these stacked linear layers with interspersed tanh
too much gain causes more saturation at the extremes of the distribution (-1 and 1)

**activation distirbution**

the plot shows the activation distribution from each of the tanh layers in the network; we can see what proportion of activations are saturated at the extremes (-1, 1)

the first tanh has the highest level of saturation, and then the distribution stabilizes

the reason this stabilizes is because gain is set to 5/3 (revist the kaiming init findings from the previous post)

explore how the output distribution looks when we play with gain:
- gain = 1 (no gain, too low) -> with no gain, the distribution starts to get squashed, tends toward 0
- gain = 3 (too high) -> saturated activations, inputs too high in magnitude

andrej doesn't know where the gain value of 5/3 comes from in pytorch

```
layer 1 (      Tanh): mean +0.023153 std 0.76 saturated: 19.81%
layer 3 (      Tanh): mean -0.040592 std 0.69 saturated: 10.03%
layer 5 (      Tanh): mean +0.000275 std 0.67 saturated: 7.56%
layer 7 (      Tanh): mean +0.000204 std 0.66 saturated: 5.97%
layer 9 (      Tanh): mean -0.023259 std 0.66 saturated: 5.81%
```

**gradient distribution**

gradient distribution looks reasonable; what we are looking for is that all of the layers here have roughly the same distribution, things are not shrinking or exploding as we progress backward through the network

again, play with the gain here again:
- gain (0.5) too small
- gain (3) too large

```
layer 1 (Tanh:>10): mean -0.000012, std 3.749618e-04
layer 3 (Tanh:>10): mean -0.000017, std 3.736345e-04
layer 5 (Tanh:>10): mean +0.000017, std 3.333670e-04
layer 7 (Tanh:>10): mean -0.000013, std 3.229552e-04
layer 9 (Tanh:>10): mean -0.000013, std 3.186029e-04
```

**weight gradient distribution**

looking at all of the parameters, but just those that are contained in 2d tensor (i.e. the weight tensors in the linear layers)

for these, we are looking at their gradients

gradient to data ratio: what is the scale of the gradient relative to the scale of the data; this matters for the update step

values in grad are 1000x smaller than the values in data, apart from the final layer

gradients in the last layer are about 10x greater than those for the remainder of the layers, meaning that we would be training this layer 10x faster than the others

this basically fixes itself after a small number of training steps

```
weight (27, 10) | mean +0.000134 | std 1.144639e-03 | grad:data ratio 1.143812e-03
weight (30, 100) | mean +0.000021 | std 1.148404e-03 | grad:data ratio 3.833732e-03
weight (100, 100) | mean -0.000022 | std 1.067873e-03 | grad:data ratio 6.388519e-03
weight (100, 100) | mean -0.000016 | std 9.835946e-04 | grad:data ratio 5.850365e-03
weight (100, 100) | mean +0.000001 | std 8.511993e-04 | grad:data ratio 5.088820e-03
weight (100, 100) | mean +0.000001 | std 8.098918e-04 | grad:data ratio 4.896487e-03
weight (100, 27) | mean +0.000000 | std 2.349310e-02 | grad:data ratio 2.231334e+00
```

**update to data ratio**

makes explicit part of the analysis from the previous plot; what we care about is not the gradient to data ratio, but rather the update to data ratio, this is the amount by which we will actually change the data in these tensors

```python
with torch.no_grad():
    ud.append([(lr*p.grad.std() / p.data.std()).log10().item() for p in parameters])
```

compare the stddev of the update with the stddev of the data, take the log for recording / visualization purposes

now we visualize this after 1000 iterations of optimization, and see how this looks over time

we plot this with a "guide" for what the value should be, based on some prior, in this case 1e-3 -> this represents the case where the updates are 1000x smaller in magnitude than the data

the last layer is an outlier here because we artificially shrunk down the weights here to make the softmax less confident; we did this to fix an error in intialization (high initial loss, last post)

in our initialization code, this looks like:

```python
layers[-1].weight *= 0.1
```

experiments to run here:
- learning rate too low
- learning rate too high

## bringing it all together: forgetting to apply fan-in in linear layer init

remove the line where we divide by sqrt(fan_in) in linear layer normalization

- activations are saturated
- gradients are messed up
- histogram for weights is messed up
- discrepancy in how fast layers are learning

## todo

how to organize these final sections?
- show the tools first -> the visualizations and what they show, on the baseline
- then explore how they can show issues with the network, primarily issues in the gain setting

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
