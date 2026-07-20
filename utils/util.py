"""
General utility functions shared across data loading, training, and logging.
"""
import logging
import numpy as np
from sklearn import metrics


def get_logger(log_name='log.txt'):
    """Create (or retrieve) a logger that writes to both console and file."""
    logger = logging.getLogger('mylogger')
    logger.setLevel(level=logging.DEBUG)
    formatter = logging.Formatter(
        '%(asctime)s - function:%(funcName)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M'
    )

    if not logger.handlers:
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(formatter)
        logger.addHandler(console)

        if log_name is not None:
            handler = logging.FileHandler(log_name)
            handler.setLevel(logging.DEBUG)
            handler.setFormatter(formatter)
            logger.addHandler(handler)

    return logger


class AverageMeter(object):
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def eval_metrix(true_label, pred_label):
    """Return [MAE, MAPE, MSE, RMSE] for a pair of prediction arrays."""
    MAE = metrics.mean_absolute_error(true_label, pred_label)
    MAPE = metrics.mean_absolute_percentage_error(true_label, pred_label)
    MSE = metrics.mean_squared_error(true_label, pred_label)
    RMSE = np.sqrt(MSE)
    return [MAE, MAPE, MSE, RMSE]


def count_parameters(model):
    """Print and return the number of trainable parameters in a model."""
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print('The model has {} trainable parameters'.format(count))
    return count


def write_to_txt(txt_name, txt):
    """Append a line of text to a log file."""
    with open(txt_name, 'a') as f:
        f.write(txt)
        f.write('\n')


class LR_Scheduler(object):
    """
    Linear warmup followed by cosine annealing decay,
    used to schedule the learning rate of the Data Expert.
    """

    def __init__(self, optimizer, warmup_epochs, warmup_lr, num_epochs,
                 base_lr, final_lr, iter_per_epoch=1):
        self.base_lr = base_lr
        warmup_iter = iter_per_epoch * warmup_epochs
        warmup_lr_schedule = np.linspace(warmup_lr, base_lr, warmup_iter)
        decay_iter = iter_per_epoch * (num_epochs - warmup_epochs)

        if decay_iter > 0:
            cosine_lr_schedule = final_lr + 0.5 * (base_lr - final_lr) * (
                1 + np.cos(np.pi * np.arange(decay_iter) / decay_iter)
            )
            self.lr_schedule = np.concatenate((warmup_lr_schedule, cosine_lr_schedule))
        else:
            self.lr_schedule = warmup_lr_schedule

        self.optimizer = optimizer
        self.iter = 0
        self.current_lr = 0

    def step(self):
        if self.iter < len(self.lr_schedule):
            lr = self.lr_schedule[self.iter]
        else:
            lr = self.lr_schedule[-1]

        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr

        self.iter += 1
        self.current_lr = lr
        return lr

    def get_lr(self):
        return self.current_lr
