""" Parts of the U-Net model """

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """A two-stage convolutional block -- ``(Conv2d => BatchNorm2d => ReLU)
    x 2`` -- that forms the basic building block of the U-Net's encoder
    and decoder stages.

    Both convolutions use ``'same'`` padding (preserving spatial
    dimensions) and the configurable kernel size ``ksize``; the first
    convolution maps ``in_channels`` to ``mid_channels`` and the second
    maps ``mid_channels`` to ``out_channels``, with ``mid_channels``
    defaulting to ``out_channels`` when not given (the typical case for
    encoder/output blocks; the decoder's ``Up`` block overrides it to
    ``in_channels // 2`` in the bilinear-upsampling path).

    Args:
        in_channels (int): Number of input feature-map channels.
        out_channels (int): Number of output feature-map channels (and the
            channel count of the second convolution's output).
        mid_channels (int, optional): Number of channels produced by the
            first convolution (and consumed by the second). If ``None`` or
            falsy, defaults to ``out_channels``.
        ksize (tuple[int, int]): Convolution kernel size ``(kh, kw)``,
            used for both convolutions. Defaults to ``(3, 3)``.

    Attributes:
        double_conv (nn.Sequential): The composed
            ``Conv2d -> BatchNorm2d -> ReLU -> Conv2d -> BatchNorm2d ->
            ReLU`` pipeline applied by ``forward``.
    """

    def __init__(self, in_channels, out_channels, mid_channels=None, ksize=(3,3)):
        """Build the two-stage Conv-BatchNorm-ReLU pipeline.

        Args:
            in_channels (int): Number of input feature-map channels.
            out_channels (int): Number of output feature-map channels.
            mid_channels (int, optional): Number of intermediate-stage
                channels; defaults to ``out_channels`` when not given.
            ksize (tuple[int, int]): Convolution kernel size for both
                stages. Defaults to ``(3, 3)``.

        Returns:
            None: Initializes ``self.double_conv``; does not return a
            value.
        """
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=ksize, padding='same'),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=ksize, padding='same'),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        """Apply the two-stage Conv-BatchNorm-ReLU pipeline to the input
        feature map.

        Args:
            x (torch.Tensor): Input feature map of shape ``(N,
                in_channels, H, W)``.

        Returns:
            torch.Tensor: Output feature map of shape ``(N, out_channels,
            H, W)`` (spatial dimensions preserved by ``'same'`` padding).
        """
        return self.double_conv(x)


class Down(nn.Module):
    """A U-Net encoder downscaling stage: spatial max-pooling followed by
    a ``DoubleConv`` block.

    Reduces the spatial resolution by a factor of ``mp_size`` via
    ``nn.MaxPool2d`` and then applies a ``DoubleConv`` to expand/transform
    the channel dimension from ``in_channels`` to ``out_channels``.

    Args:
        in_channels (int): Number of input feature-map channels.
        out_channels (int): Number of output feature-map channels produced
            by the internal ``DoubleConv``.
        mp_size (int or tuple[int, int]): Max-pooling kernel size / stride,
            determining the spatial downscaling factor.
        ksize (tuple[int, int]): Convolution kernel size forwarded to the
            internal ``DoubleConv``. Defaults to ``(3, 3)``.

    Attributes:
        maxpool_conv (nn.Sequential): The composed ``MaxPool2d ->
            DoubleConv`` pipeline applied by ``forward``.
    """

    def __init__(self, in_channels, out_channels, mp_size, ksize=(3,3)):
        """Build the max-pool-then-double-conv downscaling pipeline.

        Args:
            in_channels (int): Number of input feature-map channels.
            out_channels (int): Number of output feature-map channels.
            mp_size (int or tuple[int, int]): Max-pooling kernel
                size/stride (spatial downscaling factor).
            ksize (tuple[int, int]): Convolution kernel size forwarded to
                the internal ``DoubleConv``. Defaults to ``(3, 3)``.

        Returns:
            None: Initializes ``self.maxpool_conv``; does not return a
            value.
        """
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(mp_size),
            DoubleConv(in_channels, out_channels, ksize=ksize)
        )

    def forward(self, x):
        """Apply max-pooling then ``DoubleConv`` to downscale the input
        feature map and transform its channel dimension.

        Args:
            x (torch.Tensor): Input feature map of shape ``(N,
                in_channels, H, W)``.

        Returns:
            torch.Tensor: Downscaled output feature map of shape ``(N,
            out_channels, H/mp_size, W/mp_size)`` (spatial dimensions
            reduced by the max-pooling factor).
        """
        return self.maxpool_conv(x)


class Up(nn.Module):
    """A U-Net decoder upscaling stage: spatial upsampling, skip-connection
    concatenation with the matching encoder feature map, and a
    ``DoubleConv`` block.

    Supports two upsampling strategies selected by ``bilinear``: bilinear
    interpolation via ``nn.Upsample`` (paired with a ``DoubleConv`` whose
    ``mid_channels`` is ``in_channels // 2``, since upsampling does not
    itself reduce the channel count), or a learned ``nn.ConvTranspose2d``
    that simultaneously upscales spatially and halves the channel count
    (paired with a standard ``DoubleConv``). After upsampling, the result
    is zero-padded as needed to match the spatial size of the
    skip-connection feature map ``x2`` (handling off-by-one size
    mismatches from odd input dimensions), concatenated with it along the
    channel axis, and passed through the ``DoubleConv``.

    Args:
        in_channels (int): Number of channels of the upsampling input
            ``x1`` (i.e. the channel count entering this stage from the
            previous, lower-resolution decoder stage).
        out_channels (int): Number of output feature-map channels produced
            by the internal ``DoubleConv``.
        scale (int or tuple[int, int]): Spatial upsampling factor passed
            to ``nn.Upsample`` when ``bilinear`` is True (ignored for the
            ``ConvTranspose2d`` path, which always upsamples by a factor
            of 2 via ``kernel_size=2, stride=2``).
        bilinear (bool): If True, upsample via bilinear interpolation
            (``nn.Upsample``, with ``align_corners=True``) and reduce
            channels in the subsequent ``DoubleConv`` (whose
            ``mid_channels`` is set to ``in_channels // 2``). If False,
            upsample (and halve the channel count) via a learned
            ``nn.ConvTranspose2d``. Defaults to True.
        ksize (tuple[int, int]): Convolution kernel size forwarded to the
            internal ``DoubleConv``. Defaults to ``(3, 3)``.

    Attributes:
        up (nn.Upsample or nn.ConvTranspose2d): The spatial upsampling
            module, chosen according to ``bilinear``.
        conv (DoubleConv): The double-convolution block applied to the
            concatenated (skip-connection + upsampled) feature map.
    """

    def __init__(self, in_channels, out_channels, scale, bilinear=True, ksize=(3,3)):
        """Build the upsampling module and the post-concatenation
        ``DoubleConv``, choosing between the bilinear and transposed-
        convolution upsampling strategies.

        Args:
            in_channels (int): Number of channels of the upsampling input
                ``x1``.
            out_channels (int): Number of output feature-map channels
                produced by the internal ``DoubleConv``.
            scale (int or tuple[int, int]): Spatial upsampling factor for
                the bilinear (``nn.Upsample``) path.
            bilinear (bool): Selects bilinear upsampling (``True``,
                paired with a channel-reducing ``DoubleConv``) or
                transposed-convolution upsampling (``False``, which itself
                halves the channel count). Defaults to True.
            ksize (tuple[int, int]): Convolution kernel size forwarded to
                the internal ``DoubleConv``. Defaults to ``(3, 3)``.

        Returns:
            None: Initializes ``self.up`` and ``self.conv``; does not
            return a value.
        """
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=scale, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2, ksize=ksize)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, ksize=ksize)

    def forward(self, x1, x2):
        """Upsample ``x1``, align it spatially with the skip-connection
        feature map ``x2`` via zero-padding, concatenate the two along the
        channel axis, and apply the ``DoubleConv`` block.

        Args:
            x1 (torch.Tensor): Lower-resolution feature map from the
                previous decoder stage (or the bottleneck), of shape
                ``(N, in_channels, H1, W1)``, to be upsampled.
            x2 (torch.Tensor): Higher-resolution skip-connection feature
                map from the corresponding encoder stage, of shape
                ``(N, C2, H2, W2)``, that ``x1`` is aligned to and
                concatenated with (``H2 >= H1*scale_eff``,
                ``W2 >= W1*scale_eff`` up to off-by-one rounding).

        Returns:
            torch.Tensor: Output feature map of shape ``(N, out_channels,
            H2, W2)`` produced by the ``DoubleConv`` applied to the
            channel-concatenated ``[x2, upsampled-and-padded x1]`` tensor.
        """
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """The U-Net's final 1x1 convolutional projection from the last
    decoder feature map to the desired number of output channels.

    A thin wrapper around a single ``nn.Conv2d`` with ``kernel_size=1``
    (a per-pixel linear channel projection that does not mix spatial
    neighborhoods), used to map the decoder's feature channels to the
    network's output channels (e.g. the 3 physical parameter maps).

    Args:
        in_channels (int): Number of input feature-map channels (the last
            decoder stage's output channel count).
        out_channels (int): Number of output channels (e.g. the number of
            physical parameter maps to predict).

    Attributes:
        conv (nn.Conv2d): The ``1x1`` convolution applied by ``forward``.
    """
    def __init__(self, in_channels, out_channels):
        """Build the ``1x1`` output projection convolution.

        Args:
            in_channels (int): Number of input feature-map channels.
            out_channels (int): Number of output channels.

        Returns:
            None: Initializes ``self.conv``; does not return a value.
        """
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        """Apply the ``1x1`` channel-projection convolution.

        Args:
            x (torch.Tensor): Input feature map of shape ``(N,
                in_channels, H, W)``.

        Returns:
            torch.Tensor: Output map of shape ``(N, out_channels, H, W)``.
        """
        return self.conv(x)
