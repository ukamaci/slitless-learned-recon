import numpy as np
import torch, os
from ssrecon.measure import compare_ssim
from ssrecon.networks.unet import UNet

def predict(net, meas):
    """Run a trained U-Net forward on one or more measurement cubes and
    return the predicted parameter map(s) as a plain ``numpy`` array.

    Moves both the network and the input to the available device (CUDA if
    present, else CPU), adds a batch dimension to ``meas`` if it is given
    as a single unbatched ``(C, H, W)`` array, runs inference under
    ``torch.no_grad()``, and squeezes the output back down (collapsing the
    batch dimension when the input was unbatched) before converting to
    ``numpy``.

    Args:
        net (torch.nn.Module): Trained network (e.g. a ``UNet`` instance)
            to run inference with. It is moved to the active device but is
            not set to eval mode by this function -- callers should ensure
            ``net.eval()`` has been called beforehand if deterministic
            behavior (e.g. disabling dropout/batchnorm updates) is desired.
        meas (numpy.ndarray): Input measurement array, either a single
            unbatched cube of shape ``(C, H, W)`` or a batch of shape
            ``(N, C, H, W)``. Unbatched input is automatically promoted to
            a batch of size 1 before being converted to a ``float``
            ``torch.Tensor``.

    Returns:
        numpy.ndarray: The network's prediction(s), moved to CPU,
        squeezed (removing size-1 dimensions -- in particular the batch
        dimension for unbatched input), and converted to a ``numpy``
        array.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if len(meas.shape)==3:
        meas = meas[np.newaxis]
    meas = torch.from_numpy(meas)
    meas = meas.to(device=device, dtype=torch.float)
    net = net.to(device)
    with torch.no_grad():
        pred = net(meas)
    pred = pred.squeeze().cpu().numpy()
    return pred

def net_loader(path):
    """Reconstruct a ``UNet`` with the architecture recorded in a trained
    run's ``summary.txt`` and load its saved weights, ready for
    evaluation.

    Parses the run's ``summary.txt`` for the architecture hyperparameters
    that are not otherwise recoverable from the checkpoint file
    (``Number of starting`` filters, ``Number of Detectors`` -- used as
    ``in_channels``, ``Kernel Size`` -- a list whose length determines
    ``numlayers``, and ``Bilinear Interpolation``), instantiates a
    ``UNet`` with ``out_channels=3`` and ``residual=False`` accordingly,
    loads the checkpoint weights via ``state_dict``, moves the network to
    the available device (CUDA if present, else CPU), and switches it to
    evaluation mode. Published checkpoints are the final-epoch
    (``model.pth``) weights, which is what the paper used; if that file is
    absent, ``best_model.pth`` (the lowest-validation-loss checkpoint) is
    loaded instead. As a special case, if the parsed kernel-size list has
    length 1 (an older summary-file convention), ``numlayers`` is forced
    to 4.

    Args:
        path (str): Path to the trained-model run directory, expected to
            contain ``summary.txt`` and either ``model.pth`` or
            ``best_model.pth``.

    Returns:
        UNet: The reconstructed network with weights loaded from the
        checkpoint, moved to the active device (CUDA if available, else
        CPU), and set to evaluation mode (``net.eval()``).
    """
    # Published checkpoints are the final-epoch ('model.pth') weights, which the
    # paper used; fall back to 'best_model.pth' (best validation loss) if absent.
    modpath = os.path.join(path, 'model.pth')
    if not os.path.exists(modpath):
        modpath = os.path.join(path, 'best_model.pth')

    with open(path+'/summary.txt', 'r') as summary_text:
        lines = summary_text.readlines()
    parser = lambda key: [i for i in lines if key in i][0].split('= ')[-1].split(' \n')[0]
    start_filters = int(parser('Number of starting'))
    in_channels = int(parser('Number of Detectors'))
    ksizes = eval(parser('Kernel Size'))
    bilinear = eval(parser('Bilinear Interpolation'))
    numlayers = len(ksizes)
    numlayers = 4 if numlayers == 1 else numlayers

    net = UNet(
        in_channels=in_channels,
        out_channels=3,
        numlayers=numlayers,
        start_filters=start_filters,
        bilinear=bilinear,
        ksizes=ksizes,
        residual=False)
    net.load_state_dict(torch.load(modpath))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.to(device)
    net.eval()
    return net


def load_model_stats(model_path):
    """Locate and load the dataset normalization statistics dict
    associated with a trained model, trying progressively less direct
    sources until one is found.

    Resolution order:
      1. ``norm_stats.npy`` shipped directly inside ``model_path`` (a
         self-contained run folder).
      2. ``norm_stats.npy`` in the parent directory of ``model_path``
         (the repo-level ``models/`` directory, shared across all
         published U-Nets since they were all trained on the same
         dset_v5 statistics).
      3. Legacy fallback: parse the ``Dataset Path`` recorded in the
         model's ``summary.txt`` (resolving it relative to a sibling
         ``scripts/`` directory if it is not absolute), and load
         ``norm_stats.npy`` from that dataset's parent directory.

    Args:
        model_path (str): Path to the trained-model run directory whose
            associated normalization statistics should be loaded.

    Returns:
        dict: The normalization statistics dictionary (as saved by
        ``compute_norm_stats`` / the dataset-generation pipeline),
        loaded via ``numpy.load(..., allow_pickle=True).item()``. Its
        keys depend on the normalization mode used at training time (see
        ``ssrecon.data_loader`` for the expected ``log_zscore`` /
        ``linear`` key sets).

    Raises:
        ValueError: If none of the first two ``norm_stats.npy`` locations
            exist and ``summary.txt`` does not contain a ``'Dataset
            Path'`` entry.
        FileNotFoundError: If the legacy fallback's resolved
            ``summary.txt`` or ``norm_stats.npy`` path does not exist.
    """
    local_stats = os.path.join(model_path, 'norm_stats.npy')
    if os.path.exists(local_stats):
        return np.load(local_stats, allow_pickle=True).item()

    models_dir = os.path.dirname(os.path.normpath(model_path))
    shared_stats = os.path.join(models_dir, 'norm_stats.npy')
    if os.path.exists(shared_stats):
        return np.load(shared_stats, allow_pickle=True).item()

    # Legacy fallback for the original training-tree layout.
    summary_path = os.path.join(model_path, 'summary.txt')
    with open(summary_path) as f:
        lines = f.readlines()
    matches = [l for l in lines if 'Dataset Path' in l]
    if not matches:
        raise ValueError(f"'Dataset Path' not found in {summary_path}")
    dataset_path = matches[0].split('= ')[-1].strip()
    if not os.path.isabs(dataset_path):
        scripts_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts')
        dataset_path = os.path.join(scripts_dir, dataset_path)
    stats_path = os.path.normpath(os.path.join(dataset_path, '..', 'norm_stats.npy'))
    return np.load(stats_path, allow_pickle=True).item()


def meanest_errcalc(trainmeans, dataloader):
    """Compute the per-channel SSIM, RMSE, and MAE of a trivial
    "predict-the-training-mean" baseline against the ground-truth
    parameter maps in ``dataloader``.

    For every batch ``data`` (where ``data[1]`` is the ground-truth
    parameter-map batch of shape ``(N, 3, H, W)``), constructs a constant
    estimate ``estt`` by broadcasting ``trainmeans`` (one scalar per
    channel) to the batch's shape, then accumulates the per-channel
    squared error, absolute error, and SSIM (via ``compare_ssim``)
    between ``data[1]`` and ``estt``. The accumulated sums are averaged
    over the number of batches in ``dataloader`` (note: this is a
    per-batch average, not weighted by batch size, so it is exact only
    when all batches are the same size), and RMSE is obtained by taking
    the square root of the averaged mean-squared error.

    Args:
        trainmeans (torch.Tensor): 1D tensor of length 3 holding the
            per-channel training-set mean values (in normalized units,
            matching the scale of the ground truth in ``dataloader``)
            used to build the constant baseline estimate.
        dataloader (torch.utils.data.DataLoader): Loader yielding batches
            ``data`` where ``data[1]`` is the ground-truth parameter-map
            tensor of shape ``(N, 3, H, W)`` to compare the baseline
            against. ``data[0]`` (the measurement batch) is not used
            except to determine the broadcast shape via ``next(iter(...))``
            in the initial (overwritten) ``estt`` assignment.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ``(ssim, rmse,
        mae)``, three length-3 tensors holding the dataset-averaged
        per-channel structural similarity, root-mean-squared error, and
        mean absolute error of the constant-mean baseline against the
        ground truth.
    """
    rmse = torch.zeros(3)
    mae = torch.zeros(3)
    ssim = torch.zeros(3)
    estt = trainmeans[None,:,None,None]*torch.ones_like(next(iter(dataloader))[1])
    for data in dataloader:
        estt = trainmeans[None,:,None,None]*torch.ones_like(data[1])
        rmse += torch.mean((data[1]-estt)**2, dim=(0,2,3))
        mae += torch.mean(torch.abs(data[1]-estt), dim=(0,2,3))
        ssim += compare_ssim(truth=data[1], estimate=estt).mean(axis=0)
    ssim /= len(dataloader)
    rmse /= len(dataloader)
    rmse = torch.sqrt(rmse)
    mae /= len(dataloader)
    return ssim, rmse, mae
