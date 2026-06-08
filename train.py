"""Train a U-Net to invert slitless measurements into spectral line parameters,
as in the paper "Solar Slitless Spectroscopy with Learned Reconstruction".

This reproduces the training of the checkpoints shipped in ``models/``. It expects
a dataset built by ``build_dataset/`` (train/val/test splits + ``norm_stats.npy``).
Each published model corresponds to one (K, gamma) configuration; set
``numdetectors`` (= K) and the noise settings in the CONFIG block accordingly:

  - noiseless models (gamma = inf):  NOISE_MODEL = None
  - noisy models (gamma in {10,20,30}): NOISE_MODEL = 'poisson', DBSNR = gamma

Runs are written to ``training_runs/<name>/`` with ``best_model.pth`` + a
``summary.txt`` compatible with ``ssrecon.evaluate.net_loader`` (so a freshly
trained model can be dropped straight into ``models/`` and evaluated).
"""
import os
import sys
import time
import logging
import datetime
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ssrecon.data_loader import (BasicDataset, meas_transform, param_transform)
from ssrecon.networks.unet import UNet
from ssrecon.measure import nmse_torch, combine_losses, cycle_loss, compare_ssim
from ssrecon.evaluate import meanest_errcalc
from ssrecon.plotting import scatter_hexbin, plot_recons, plot_val_stats


def train_net(net, device, trainloader, valloader, epochs, optimizer,
              criterion, save_dir, start_epoch=0, prev_best_valloss=1e6):
    """Run the main supervised training loop for the U-Net end-to-end
    solver: iterate over epochs, optimize the combined loss on the
    training set, periodically evaluate on the validation set, checkpoint
    the best model, and collect per-epoch loss/SSIM/RMSE history for
    later plotting.

    Each epoch puts ``net`` in training mode and iterates ``trainloader``,
    computing ``criterion(truth=true_outputs, out=outputs, meas=inputs)``
    (a combined parameter-domain + measurement-domain loss, e.g. as built
    by ``combine_losses``), backpropagating, and stepping ``optimizer``;
    the running average training loss is logged every epoch. Every
    ``modnum=5`` epochs (indexed by the absolute epoch ``start_epoch +
    epoch``), it additionally: computes training-set RMSE/SSIM diagnostics
    on the last mini-batch seen (``last_inputs``/``last_true_outputs``,
    in eval/no-grad mode); runs a full no-grad pass over ``valloader``
    accumulating validation loss, per-channel MSE (later converted to
    RMSE), and SSIM; logs the validation loss; saves ``net``'s weights to
    ``best_model.pth`` whenever the validation loss improves on the
    running ``best_valloss``; appends all four epoch's worth of metrics
    (train/val loss, SSIM, RMSE) to the running history lists; and writes
    a resumable ``checkpoint.pth`` (epoch number, model/optimizer state
    dicts, and current best validation loss) to ``save_dir``.

    Args:
        net (torch.nn.Module): The U-Net (or compatible) network to train
            and evaluate; moved into train/eval modes as appropriate and
            whose state dict is checkpointed.
        device (torch.device or str): The compute device (e.g. ``'cuda'``
            or ``'cpu'``) that input/target tensors are moved to before
            being passed through ``net``.
        trainloader (torch.utils.data.DataLoader): DataLoader yielding
            ``(inputs, true_outputs)`` batches of training measurements
            and ground-truth parameter maps, iterated once per epoch for
            the optimization step.
        valloader (torch.utils.data.DataLoader): DataLoader yielding
            ``(inputs, true_outputs)`` validation batches, iterated (in
            no-grad eval mode) every ``modnum`` epochs to compute
            validation loss/RMSE/SSIM and decide on checkpointing.
        epochs (int): Number of epochs to run in this call (relative to
            ``start_epoch`` -- the loop runs ``range(epochs)`` and computes
            ``abs_epoch = start_epoch + epoch`` for logging/checkpointing,
            supporting resumed/multi-stage training).
        optimizer (torch.optim.Optimizer): The optimizer used to update
            ``net``'s parameters; its state dict is also included in the
            saved ``checkpoint.pth``.
        criterion (Callable[..., torch.Tensor]): The (combined) loss
            function, called as ``criterion(truth=true_outputs,
            out=outputs, meas=inputs)`` and expected to return a scalar
            ``torch.Tensor`` (e.g. the ``combined`` closure returned by
            ``combine_losses``).
        save_dir (str): Directory where ``best_model.pth`` (best
            validation-loss model weights) and ``checkpoint.pth``
            (resumable full training state) are written.
        start_epoch (int): The absolute epoch index to offset the local
            loop counter by, for logging and checkpoint metadata when
            resuming a previously-started training run. Defaults to 0.
        prev_best_valloss (float): The best validation loss achieved so
            far (e.g. from a previous training stage being resumed),
            used to initialize ``best_valloss`` so that checkpointing
            only triggers on genuine further improvement. Defaults to
            ``1e6``.

    Returns:
        tuple: A 7-tuple ``(train_loss_over_epochs, val_loss_over_epochs,
        train_ssim_over_epochs, val_ssim_over_epochs,
        train_rmse_over_epochs, val_rmse_over_epochs, net)`` where:
        ``train_loss_over_epochs``/``val_loss_over_epochs`` are Python
        lists of per-checkpoint-interval scalar loss values;
        ``train_ssim_over_epochs``/``val_ssim_over_epochs`` and
        ``train_rmse_over_epochs``/``val_rmse_over_epochs`` are
        ``numpy.ndarray`` stacks of per-checkpoint-interval, per-channel
        SSIM and RMSE values (one row per recorded interval, one column
        per output channel); and ``net`` is the trained network (with its
        final-epoch weights -- note this is not necessarily the
        best-validation-loss checkpoint, which is saved separately to
        ``best_model.pth``).
    """
    train_loss_over_epochs, val_loss_over_epochs = [], []
    train_ssim_over_epochs, val_ssim_over_epochs = [], []
    train_rmse_over_epochs, val_rmse_over_epochs = [], []
    best_valloss = prev_best_valloss
    modnum = 5  # log/validate every N epochs

    for epoch in range(epochs):
        abs_epoch = start_epoch + epoch

        net.train()
        running_loss = 0.0
        last_inputs = last_true_outputs = None
        for data in trainloader:
            inputs = data[0].to(device=device, dtype=torch.float, non_blocking=True)
            true_outputs = data[1].to(device=device, dtype=torch.float, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = net(inputs)
            loss = criterion(truth=true_outputs, out=outputs, meas=inputs)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            last_inputs, last_true_outputs = inputs, true_outputs

        running_loss /= len(trainloader)
        logging.info('[%d] Train loss: %.7f' % (abs_epoch + 1, running_loss))

        if (abs_epoch + 1) % modnum == 0:
            net.eval()
            with torch.no_grad():
                outputs = net(last_inputs)
                running_rmse_train = torch.sqrt(torch.mean((last_true_outputs - outputs) ** 2, dim=(0, 2, 3))).cpu().numpy()
                running_ssim_train = compare_ssim(truth=last_true_outputs.cpu().numpy(),
                                                  estimate=outputs.cpu().numpy()).mean(axis=0)

            running_valloss = running_rmse_val = running_ssim_val = 0.0
            for data in valloader:
                inputs = data[0].to(device=device, dtype=torch.float, non_blocking=True)
                true_outputs = data[1].to(device=device, dtype=torch.float, non_blocking=True)
                with torch.no_grad():
                    outputs = net(inputs)
                    loss = criterion(truth=true_outputs, out=outputs, meas=inputs)
                    running_valloss += loss.item()
                    running_rmse_val += torch.mean((true_outputs - outputs) ** 2, dim=(0, 2, 3)).cpu().numpy()
                    running_ssim_val += compare_ssim(truth=true_outputs.cpu().numpy(),
                                                     estimate=outputs.cpu().numpy()).mean(axis=0)
            running_valloss /= len(valloader)
            running_rmse_val = np.sqrt(running_rmse_val / len(valloader))
            running_ssim_val /= len(valloader)
            logging.info('Validation loss: %.7f' % running_valloss)

            if running_valloss < best_valloss:
                best_valloss = running_valloss
                torch.save(net.state_dict(), os.path.join(save_dir, 'best_model.pth'))

            train_loss_over_epochs.append(running_loss)
            val_loss_over_epochs.append(running_valloss)
            train_ssim_over_epochs.append(running_ssim_train)
            val_ssim_over_epochs.append(running_ssim_val)
            train_rmse_over_epochs.append(running_rmse_train)
            val_rmse_over_epochs.append(running_rmse_val)
            torch.save({'epoch': abs_epoch + 1, 'model_state_dict': net.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_valloss': best_valloss}, os.path.join(save_dir, 'checkpoint.pth'))

    return (train_loss_over_epochs, val_loss_over_epochs,
            np.array(train_ssim_over_epochs), np.array(val_ssim_over_epochs),
            np.array(train_rmse_over_epochs), np.array(val_rmse_over_epochs), net)


if __name__ == '__main__':
    # ===================== CONFIG =====================
    numdetectors = 3           # = K (number of detector orders / input channels)
    NUM_FILT = 64
    numlayers = 4
    LR = 2e-4
    EPOCHS = 200
    BATCH_SIZE = 32
    BILINEAR = True
    ksizes = [(3, 1)]
    OPTIMIZER = 'ADAM'
    LOSS = 'MSE'
    CYC_LOSS = False
    cyc_lam = 1

    # Noise configuration of the training measurements:
    #   noiseless model (gamma=inf): NOISE_MODEL=None
    #   noisy model: NOISE_MODEL='poisson', DBSNR in {10,20,30}
    NOISE_MODEL = None
    DBSNR = 100

    # Dataset built by build_dataset/ (override to point elsewhere).
    DSET_ROOT = os.path.join(REPO_ROOT, 'data', 'eis_build', 'dset')

    # Optional warm start.
    LOAD = False
    LOADED_MODEL_PATH = None
    # ==================================================

    dataset_path = os.path.join(DSET_ROOT, 'data') + os.sep
    stats_path = os.path.join(DSET_ROOT, 'norm_stats.npy')
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            f"{stats_path} not found. Build the dataset first with build_dataset/*.py.")
    dset_stats = np.load(stats_path, allow_pickle=True).item()

    now = datetime.datetime.now().strftime('%Y_%m_%d__%H_%M_%S')
    name = (f'{now}_unet_NF_{NUM_FILT}_LR_{LR}_EP_{EPOCHS}_{LOSS}'
            f'_dbsnr_{DBSNR}_{NOISE_MODEL}_K_{numdetectors}_logzscale')
    save_dir = os.path.join(REPO_ROOT, 'training_runs', name)
    os.makedirs(save_dir, exist_ok=True)

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fh = logging.FileHandler(os.path.join(save_dir, 'output.log'))
    fh.setFormatter(logging.Formatter('%(asctime)s; %(message)s', '%Y-%m-%d %H:%M:%S'))
    logger.addHandler(fh)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    _meas_tf = partial(meas_transform, stats=dset_stats)
    _param_tf = partial(param_transform, stats=dset_stats)
    common_kw = dict(transform=_meas_tf, target_transform=_param_tf,
                     dbsnr=DBSNR, noise_model=NOISE_MODEL, numdetectors=numdetectors)
    trainset = BasicDataset(data_dir=dataset_path, fold='train', **common_kw)
    valset = BasicDataset(data_dir=dataset_path, fold='val', **common_kw)
    testset = BasicDataset(data_dir=dataset_path, fold='test', **common_kw)
    loader_kw = dict(num_workers=4, persistent_workers=True, pin_memory=True)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, **loader_kw)
    valloader = DataLoader(valset, batch_size=64, shuffle=True, **loader_kw)
    testloader = DataLoader(testset, batch_size=64, shuffle=True, **loader_kw)

    trainmeans = torch.zeros(3)
    for data in trainloader:
        trainmeans += data[1].mean(dim=(0, 2, 3))
    trainmeans /= len(trainloader)
    ssim_cnst_train, rmse_cnst_train, mae_cnst_train = meanest_errcalc(trainmeans, trainloader)
    ssim_cnst_val, rmse_cnst_val, mae_cnst_val = meanest_errcalc(trainmeans, valloader)
    ssim_cnst_test, rmse_cnst_test, mae_cnst_test = meanest_errcalc(trainmeans, testloader)

    net = UNet(in_channels=numdetectors, out_channels=3, numlayers=numlayers,
               start_filters=NUM_FILT, bilinear=BILINEAR,
               ksizes=ksizes, residual=False).to(device)

    if LOAD and LOADED_MODEL_PATH:
        net.load_state_dict(torch.load(LOADED_MODEL_PATH))

    optimizer = (optim.Adam(net.parameters(), lr=LR) if OPTIMIZER == 'ADAM'
                 else optim.SGD(net.parameters(), lr=LR, momentum=0.9))
    losses_param = {'MSE': [nn.MSELoss()], 'L1': [nn.L1Loss()], 'NMSE': [nmse_torch]}[LOSS]
    losses_meas = [cycle_loss] if CYC_LOSS else []
    lam = [1, cyc_lam] if CYC_LOSS else [1]
    criterion = combine_losses(losses_param=losses_param, losses_meas=losses_meas, lam=lam)

    # summary.txt compatible with ssrecon.evaluate.net_loader.
    summary = [
        '############## Network Parameters ############## \n',
        f'Number of starting filters = {NUM_FILT} \n',
        f'Bilinear Interpolation for Upsampling (if False, use transposed convolution) = {BILINEAR} \n',
        f'Kernel Size = {ksizes} \n',
        f'Number of Layers = {numlayers} \n',
        f'Number of Detectors = {numdetectors} \n',
        f'Noise Model / dbsnr = {NOISE_MODEL} / {DBSNR} \n',
        'Int Normalization = log_zscore \n',
        '\n############## Optimization Parameters ############## \n',
        f'Optimizer = {OPTIMIZER} \n',
        f'Loss = {LOSS} \n',
        f'Learning Rate = {LR} \n',
        f'Num Epochs = {EPOCHS} \n',
        f'Training Batch Size = {BATCH_SIZE} \n',
        '\n############## Data Parameters ############## \n',
        f'Num of Tranining Images = {len(trainset)} \n',
        f'Num of Validation Images = {len(valset)} \n',
        f'Dataset Path = {os.path.abspath(dataset_path)} \n',
    ]
    with open(os.path.join(save_dir, 'summary.txt'), 'w') as f:
        f.writelines(summary)

    try:
        t0 = time.time()
        (trainloss, valloss, train_ssim_eps, val_ssim_eps, train_rmse_eps,
         val_rmse_eps, net) = train_net(
            net=net, device=device, trainloader=trainloader,
            valloader=valloader, epochs=EPOCHS, optimizer=optimizer,
            criterion=criterion, save_dir=save_dir)
        train_time = datetime.timedelta(seconds=int(time.time() - t0))
    except KeyboardInterrupt:
        torch.save(net.state_dict(), os.path.join(save_dir, 'INTERRUPTED.pth'))
        sys.exit(0)

    # Final-epoch weights. 'model.pth' is what net_loader prefers and what the
    # published checkpoints correspond to (the paper used the final-epoch model,
    # not the best-validation-loss one in 'best_model.pth').
    torch.save(net.state_dict(), os.path.join(save_dir, 'model.pth'))
    torch.save(net.state_dict(), os.path.join(save_dir, f'nf_{NUM_FILT}_LR_{LR}_EP_{EPOCHS}.pth'))

    plt.figure()
    plt.semilogy(trainloss, label='Training Loss')
    plt.semilogy(valloss, label='Validation Loss')
    plt.title('Convergence Plot'); plt.grid(which='both'); plt.legend()
    plt.savefig(os.path.join(save_dir, 'convergence_plot.png')); plt.close()

    net.load_state_dict(torch.load(os.path.join(save_dir, 'best_model.pth')))
    net.eval()
    savedir = save_dir + os.sep
    ssims, rmses, yvec, outvec = plot_val_stats(net, testloader, savedir, stats=dset_stats)
    scatter_hexbin(yvec, outvec, method_name=name, save=True,
                   savepath=savedir + 'hexbin_scatter.png', show=False)
    plot_recons(net, testloader, numim=32, savedir=savedir + 'figures/',
                denormalize=True, stats=dset_stats)

    summary += [
        '\n############## Results ############## \n',
        'Final Validation Loss: {:.7f} \n'.format(valloss[-1]),
        'Minimum Validation Loss: {:.7f} \n'.format(np.min(valloss)),
        'Final Training Loss: {:.7f} \n'.format(trainloss[-1]),
        f'Training Time: {train_time} \n',
    ]
    with open(os.path.join(save_dir, 'summary.txt'), 'w') as f:
        f.writelines(summary)
    logging.info(f'Done. Model + summary in {save_dir}')
