""" Full assembly of the parts to form the complete network """

import torch.nn as nn
from ssrecon.networks.unet_parts import DoubleConv,Up,Down,OutConv

class UNet(nn.Module):
    """A configurable encoder-decoder U-Net assembled from the building
    blocks in ``ssrecon.networks.unet_parts`` (``DoubleConv``, ``Down``,
    ``Up``, ``OutConv``), used as the end-to-end neural solver that maps
    multi-order slitless measurements directly to physical parameter maps
    (intensity, Doppler velocity, line width).

    The network has a single input ``DoubleConv`` stem (``self.inc``),
    ``numlayers`` symmetric encoder/decoder stage pairs
    (``self.down{1..numlayers}`` / ``self.up{1..numlayers}``, each halving
    /doubling spatial resolution by a factor of 2 via ``(2, 2)`` max-pool /
    upsampling), skip connections from each encoder stage to its
    matching decoder stage, and a final ``1x1`` ``OutConv`` projection to
    ``out_channels``. The number of channels doubles at each encoder
    downscaling step starting from ``start_filters`` and mirrors back down
    through the decoder (adjusted by ``factor = 2`` when ``bilinear`` is
    True, since bilinear upsampling does not itself reduce channel count,
    vs. ``factor = 1`` for the channel-halving transposed-convolution
    path). Optionally wraps the network in a residual connection
    (``output = input - logits``), useful when the network is intended to
    predict a residual/correction relative to its input rather than the
    full target directly.

    Args:
        in_channels (int): Number of input channels (e.g. the number of
            simulated detector/diffraction-order measurement planes).
        out_channels (int): Number of output channels (e.g. 3 for the
            stacked intensity/velocity/width parameter maps).
        numlayers (int): Number of encoder/decoder stage pairs (network
            depth). Defaults to 4.
        start_filters (int): Number of feature channels produced by the
            input stem ``DoubleConv``; the base unit that all subsequent
            encoder/decoder channel counts are derived from by powers of
            2. Defaults to 16.
        ksizes (list[tuple[int, int]]): List of convolution kernel sizes,
            one per layer depth. If a single-element list is given, it is
            broadcast to all ``numlayers`` layers (``ksizes * numlayers``).
            Otherwise its length should be ``numlayers`` (or ``numlayers +
            1``, given how indices ``ksizes[i]``/``ksizes[i+1]`` are used
            across the encoder construction loop). Defaults to
            ``[(3, 3)]``.
        bilinear (bool): If True, decoder stages upsample via bilinear
            interpolation (with channel reduction folded into the
            subsequent ``DoubleConv``, ``factor = 2``); if False, they
            upsample via a learned transposed convolution that itself
            halves the channel count (``factor = 1``). Forwarded to every
            ``Up`` stage. Defaults to True.
        residual (bool): If True, ``forward`` returns ``x0 - logits``
            (the input minus the network's raw output) instead of
            ``logits`` directly -- i.e. the network is trained to predict
            a correction/residual relative to its input. Defaults to
            False.

    Attributes:
        in_channels (int): As given.
        out_channels (int): As given.
        numlayers (int): Network depth (number of encoder/decoder stage
            pairs).
        ksizes (list[tuple[int, int]]): Per-layer convolution kernel
            sizes, as given (note: stored before the single-element
            broadcast expansion, which only affects the local variable
            used during construction).
        bilinear (bool): Whether decoder stages use bilinear upsampling.
        residual (bool): Whether ``forward`` wraps the output in a
            residual (input-minus-prediction) connection.
        inc (DoubleConv): Input stem mapping ``in_channels`` to
            ``start_filters`` channels.
        down1, ..., down{numlayers} (Down): Encoder downscaling stages,
            each halving spatial resolution and (generally) doubling the
            channel count.
        up1, ..., up{numlayers} (Up): Decoder upscaling stages, each
            doubling spatial resolution, consuming a skip connection from
            the matching encoder stage, and (generally) halving the
            channel count.
        outc (OutConv): Final ``1x1`` convolution projecting from
            ``start_filters`` channels to ``out_channels``.
    """
    def __init__(self, in_channels, out_channels, numlayers=4, start_filters=16, ksizes=[(3,3)], bilinear=True, residual=False):
        """Construct the input stem, the symmetric stack of encoder
        (``down``) and decoder (``up``) stages with mirrored channel
        counts, and the final output projection.

        The encoder/decoder construction loop assigns dynamically-named
        attributes ``down{i+1}``/``up{i+1}`` for ``i`` in
        ``range(numlayers)``, with channel counts following powers of 2
        scaled by ``start_filters`` (``sf``): encoder stage ``i`` maps
        ``sf * 2**i`` to ``2 * sf * 2**i`` channels (divided by ``factor``
        at the bottleneck, ``i == numlayers - 1``), and the matching
        decoder stage mirrors this back down, ultimately reaching
        ``start_filters`` channels before the final ``OutConv``.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            numlayers (int): Network depth (number of stage pairs).
                Defaults to 4.
            start_filters (int): Base feature-channel count. Defaults to
                16.
            ksizes (list[tuple[int, int]]): Per-layer kernel sizes (or a
                single-element list to broadcast to all layers). Defaults
                to ``[(3, 3)]``.
            bilinear (bool): Whether decoder stages use bilinear
                upsampling (``factor = 2``) or transposed-convolution
                upsampling (``factor = 1``). Defaults to True.
            residual (bool): Whether ``forward`` should wrap its output in
                a residual (input-minus-prediction) connection. Defaults
                to False.

        Returns:
            None: Initializes all of the module's submodules and
            configuration attributes (see class docstring); does not
            return a value.
        """
        super(UNet, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.numlayers = numlayers
        self.ksizes = ksizes
        self.bilinear = bilinear
        self.residual = residual
        sf = start_filters

        if len(ksizes)==1:
            ksizes = ksizes * numlayers

        self.inc = DoubleConv(in_channels, sf, ksize=ksizes[0])
        factor = 2 if bilinear else 1
        for i in range(numlayers):
            if i==numlayers-1:
                setattr(self, f'down{i+1}', Down(sf*2**i, 2*sf*2**i//factor, (2,2), ksize=ksizes[i]))
                setattr(self, f'up{i+1}', Up(sf*2, sf, (2,2), bilinear, ksize=ksizes[numlayers-i-1]))
                continue
            setattr(self, f'down{i+1}', Down(sf*2**i, 2*sf*2**i, (2,2), ksize=ksizes[i+1]))
            setattr(self, f'up{i+1}', Up(sf*2**(numlayers-i), sf*2**(numlayers-i-1)//factor, (2,2), bilinear, ksize=ksizes[numlayers-i-1]))
        self.outc = OutConv(sf, out_channels)

    def forward(self, x0):
        """Run the encoder-decoder forward pass with skip connections,
        and optionally wrap the result in a residual (input-minus-
        prediction) connection.

        Applies the input stem, then each encoder stage in sequence
        (collecting every intermediate feature map in ``xs`` for later use
        as skip connections), then each decoder stage in sequence -- the
        first (``up1``) consuming the bottleneck output and the
        second-to-last encoder feature map, and each subsequent decoder
        stage ``up{i+2}`` consuming the previous decoder output and the
        progressively shallower encoder feature map ``xs[-3-i]`` -- and
        finally the ``1x1`` output projection ``outc``.

        Args:
            x0 (torch.Tensor): Input tensor of shape ``(N, in_channels,
                H, W)`` (e.g. a batch of simulated multi-order slitless
                measurements).

        Returns:
            torch.Tensor: Output tensor of shape ``(N, out_channels, H,
            W)``. If ``self.residual`` is True, returns ``x0 - logits``
            (requiring ``in_channels == out_channels`` for the subtraction
            to be well-defined); otherwise returns ``logits`` -- the raw
            output of the final ``OutConv`` projection -- directly.
        """
        xs=[self.inc(x0)]
        for i in range(self.numlayers):
            xs.append(getattr(self, f'down{i+1}')(xs[i]))
        x = self.up1(xs[-1], xs[-2])
        for i in range(self.numlayers-1):
            x = getattr(self, f'up{i+2}')(x, xs[-3-i])
        logits = self.outc(x)

        if self.residual:
            return x0 - logits
        else:
            return logits

