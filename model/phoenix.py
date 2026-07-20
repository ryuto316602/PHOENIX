"""
PHOENIX: A Physics-Integrated Mixture-of-Experts Framework
for High-Fidelity Battery SOH Estimation.

This module contains the four sub-networks described in the paper
(Data Expert, Monotonicity Expert, Gating Network, PDE Expert) and the
PINN wrapper class that implements the two-phase decoupled optimization
strategy.
"""
import os
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad

from utils.util import get_logger, AverageMeter, eval_metrix, LR_Scheduler

device = 'cuda' if torch.cuda.is_available() else 'cpu'


# -----------------------------------------------------------------------------
# Shared building blocks
# -----------------------------------------------------------------------------

class Sin(nn.Module):
    """Sinusoidal activation function."""

    def forward(self, x):
        return torch.sin(x)


class MLP(nn.Module):
    """A simple configurable multilayer perceptron with Sin activations."""

    def __init__(self, input_dim=17, output_dim=1, layers_num=4, hidden_dim=50, dropout=0.2):
        super(MLP, self).__init__()
        assert layers_num >= 2, "layers_num must be >= 2"

        layers = []
        for i in range(layers_num):
            if i == 0:
                layers.append(nn.Linear(input_dim, hidden_dim))
                layers.append(Sin())
            elif i == layers_num - 1:
                layers.append(nn.Linear(hidden_dim, output_dim))
            else:
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                layers.append(Sin())
                layers.append(nn.Dropout(p=dropout))

        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------------------------
# MoE Components
# -----------------------------------------------------------------------------

class Expert_Data(nn.Module):
    """Data Expert: prioritizes high-fidelity fitting of observed SOH."""

    def __init__(self, input_dim=17):
        super(Expert_Data, self).__init__()
        self.encoder = MLP(input_dim=input_dim, output_dim=32, layers_num=3,
                            hidden_dim=48, dropout=0.2)
        self.head = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(32, 32),
            Sin(),
            nn.Linear(32, 1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        emb = self.encoder(x)
        return self.head(emb)


class Expert_Mono(nn.Module):
    """Monotonicity Expert: enforces non-increasing degradation trends."""

    def __init__(self, input_dim=17):
        super(Expert_Mono, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.net(x)


class GatingNetwork(nn.Module):
    """Gating Network: outputs normalized weights for the Data and Monotonicity Experts."""

    def __init__(self, input_dim=17, temperature=1.0):
        super(GatingNetwork, self).__init__()
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 2)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Small initial variance keeps the gate near-uniform at the start of training.
                nn.init.xavier_normal_(m.weight, gain=0.1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        logits = self.net(x)
        return torch.softmax(logits / self.temperature, dim=1)


class MoE_Solution(nn.Module):
    """Container that combines the Data Expert and Monotonicity Expert via the Gating Network."""

    def __init__(self, input_dim=17):
        super(MoE_Solution, self).__init__()
        self.expert_data = Expert_Data(input_dim)
        self.expert_mono = Expert_Mono(input_dim)
        self.gate = GatingNetwork(input_dim)

    def forward(self, x):
        u_data = self.expert_data(x)
        u_mono = self.expert_mono(x)

        weights = self.gate(x)  # [batch, 2]
        w_data = weights[:, 0:1]
        w_mono = weights[:, 1:2]

        u_final = w_data * u_data + w_mono * u_mono
        return u_final, u_data, u_mono


class Dynamical_F(nn.Module):
    """
    PDE Expert: approximates the unknown system dynamics g(.) directly from data,
    without assuming any predetermined closed-form governing equation.
    Input: concatenation of [x, t, u, u_x, u_t].
    """

    def __init__(self, args):
        super(Dynamical_F, self).__init__()
        self.net = MLP(
            input_dim=35,  # 17 (x, t) + 1 (u) + 16 (u_x) + 1 (u_t)
            output_dim=1,
            layers_num=args.F_layers_num,
            hidden_dim=args.F_hidden_dim,
            dropout=0.2
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------------------------------------------------
# Main PHOENIX (PINN) class
# -----------------------------------------------------------------------------

class PINN(nn.Module):
    """
    Wraps the MoE solution network and the PDE Expert, and implements the
    two-phase decoupled optimization strategy described in the paper:

      Phase 1: the Data Expert and Monotonicity Expert are optimized
               independently using L_data and L_mono.
      Phase 2: the Gating Network and PDE Expert are jointly optimized
               using L_pde, with the pre-trained experts' outputs detached
               from the computational graph (stop-gradient).
    """

    def __init__(self, args):
        super(PINN, self).__init__()
        self.args = args

        if args.save_folder is not None and not os.path.exists(args.save_folder):
            os.makedirs(args.save_folder)
        log_dir = args.log_dir if args.save_folder is None else os.path.join(args.save_folder, args.log_dir)
        self.logger = get_logger(log_dir)
        self._save_args()

        # Networks
        self.solution_moe = MoE_Solution(input_dim=17).to(device)
        self.dynamical_F = Dynamical_F(args).to(device)

        # Separate optimizers for each phase of the decoupled training strategy
        self.opt_data = torch.optim.Adam(self.solution_moe.expert_data.parameters(), lr=args.warmup_lr)
        self.opt_mono = torch.optim.Adam(self.solution_moe.expert_mono.parameters(), lr=args.warmup_lr)
        self.opt_pde = torch.optim.Adam(
            list(self.solution_moe.gate.parameters()) + list(self.dynamical_F.parameters()),
            lr=args.lr_F
        )

        # Learning-rate schedule (applies to the Data Expert, which carries the bulk of fitting)
        self.scheduler = LR_Scheduler(
            optimizer=self.opt_data,
            warmup_epochs=args.warmup_epochs,
            warmup_lr=args.warmup_lr,
            num_epochs=args.epochs,
            base_lr=args.lr,
            final_lr=args.final_lr
        )

        self.loss_func = nn.MSELoss()
        self.loss_func_l1 = nn.L1Loss()
        self.relu = nn.ReLU()
        self.best_model = None

        self.alpha = self.args.alpha  # weight of the physics residual loss (L_pde)
        self.beta = self.args.beta    # weight of the monotonicity penalty (L_mono)

    def _save_args(self):
        if self.args.log_dir is not None:
            self.logger.info("Args:")
            for k, v in self.args.__dict__.items():
                self.logger.info(f"\t{k}:{v}")

    def clear_logger(self):
        if len(self.logger.handlers) > 0:
            self.logger.removeHandler(self.logger.handlers[0])

    def load_model(self, model_path):
        checkpoint = torch.load(model_path)
        self.solution_moe.load_state_dict(checkpoint['solution_moe'])
        self.dynamical_F.load_state_dict(checkpoint['dynamical_F'])

    def predict(self, xt):
        """Return only the gated final SOH prediction."""
        u_final, _, _ = self.solution_moe(xt)
        return u_final

    def get_residuals(self, xt, detach_experts=False):
        """
        Compute the gated prediction u, and the physics residual f = u_t - F(.).

        Args:
            xt: [batch, features + 1], where the last column is time.
            detach_experts: if True, the Data/Monotonicity Expert outputs are
                detached from the graph so gradients only flow to the Gating
                Network and PDE Expert (used during Phase 2 of training).
        """
        xt = xt.clone().detach().requires_grad_(True)
        x = xt[:, 0:-1]
        t = xt[:, -1:]
        gate_input = torch.cat((x, t), dim=1)

        if detach_experts:
            with torch.no_grad():
                u_data = self.solution_moe.expert_data(gate_input)
                u_mono = self.solution_moe.expert_mono(gate_input)
            u_data = u_data.detach()
            u_mono = u_mono.detach()
        else:
            u_data = self.solution_moe.expert_data(gate_input)
            u_mono = self.solution_moe.expert_mono(gate_input)

        # The Gating Network always receives gradients.
        weights = self.solution_moe.gate(gate_input)
        w_data = weights[:, 0:1]
        w_mono = weights[:, 1:2]
        u = w_data * u_data + w_mono * u_mono

        u_t = grad(u.sum(), t, create_graph=True, only_inputs=True)[0]
        u_x = grad(u.sum(), x, create_graph=True, only_inputs=True)[0]

        F = self.dynamical_F(torch.cat([xt, u, u_x, u_t], dim=1))
        f = u_t - F

        return u, f

    def train_one_epoch(self, epoch, dataloader):
        self.train()
        loss_data_meter = AverageMeter()
        loss_pde_meter = AverageMeter()
        loss_mono_meter = AverageMeter()

        for it, (x1, x2, y1, y2) in enumerate(dataloader):
            x1, x2, y1, y2 = x1.to(device), x2.to(device), y1.to(device), y2.to(device)

            # -----------------------------------------------------------
            # Phase 1a: Data Fitting Loss (updates Expert_Data only)
            # -----------------------------------------------------------
            u1_data = self.solution_moe.expert_data(x1)
            u2_data = self.solution_moe.expert_data(x2)
            loss_data = 0.5 * self.loss_func(u1_data, y1) + 0.5 * self.loss_func(u2_data, y2)

            self.opt_data.zero_grad()
            loss_data.backward()
            self.opt_data.step()

            # -----------------------------------------------------------
            # Phase 1b: Monotonicity Constraint Loss (updates Expert_Mono only)
            # -----------------------------------------------------------
            u1_mono = self.solution_moe.expert_mono(x1)
            u2_mono = self.solution_moe.expert_mono(x2)

            # Penalize non-physical increases between consecutive steps.
            mono_penalty = self.relu(u2_mono - u1_mono).mean()
            anchor_loss = 0.5 * self.loss_func_l1(u1_mono, y1) + 0.5 * self.loss_func_l1(u2_mono, y2)
            loss_mono = self.beta * mono_penalty + 0.1 * anchor_loss  # lambda_anchor = 0.1

            self.opt_mono.zero_grad()
            loss_mono.backward()
            self.opt_mono.step()

            # -----------------------------------------------------------
            # Phase 2: Physics Residual Loss (updates Gating Network & PDE Expert only)
            # Expert outputs are detached (stop-gradient).
            # -----------------------------------------------------------
            _, f1 = self.get_residuals(x1, detach_experts=True)
            _, f2 = self.get_residuals(x2, detach_experts=True)

            loss_pde = 0.5 * self.loss_func(f1, torch.zeros_like(f1)) + \
                       0.5 * self.loss_func(f2, torch.zeros_like(f2))
            loss_pde_total = self.alpha * loss_pde

            self.opt_pde.zero_grad()
            loss_pde_total.backward()
            self.opt_pde.step()

            loss_data_meter.update(loss_data.item())
            loss_pde_meter.update(loss_pde.item())
            loss_mono_meter.update(loss_mono.item())

            if (it + 1) % 50 == 0:
                print("[epoch:{} iter:{}] Data Loss:{:.6f}, PDE Loss:{:.6f}, Mono Loss:{:.6f}".format(
                    epoch, it + 1, loss_data.item(), loss_pde.item(), loss_mono.item()))

        return loss_data_meter.avg, loss_pde_meter.avg, loss_mono_meter.avg

    @torch.no_grad()
    def Valid(self, validloader):
        self.eval()
        true_label, pred_label = [], []
        for x1, _, y1, _ in validloader:
            x1 = x1.to(device)
            u1 = self.predict(x1)
            true_label.append(y1)
            pred_label.append(u1.cpu().numpy())

        pred_label = torch.tensor(np.concatenate(pred_label, axis=0))
        true_label = torch.tensor(np.concatenate(true_label, axis=0))
        mse = self.loss_func(pred_label, true_label)
        return mse.item()

    @torch.no_grad()
    def Test(self, testloader):
        self.eval()
        true_label, pred_label = [], []
        for x1, _, y1, _ in testloader:
            x1 = x1.to(device)
            u1 = self.predict(x1)
            true_label.append(y1)
            pred_label.append(u1.cpu().numpy())

        pred_label = np.concatenate(pred_label, axis=0)
        true_label = np.concatenate(true_label, axis=0)
        return true_label, pred_label

    def Train(self, trainloader, testloader=None, validloader=None):
        min_valid_mse = float('inf')
        valid_mse = float('inf')
        early_stop = 0

        for e in range(1, self.args.epochs + 1):
            early_stop += 1
            loss_data, loss_pde, loss_mono = self.train_one_epoch(e, trainloader)
            current_lr = self.scheduler.step()

            total_loss = loss_data + self.alpha * loss_pde + self.beta * loss_mono
            self.logger.info('[Train] epoch:{}, lr:{:.6f}, total loss:{:.6f}'.format(e, current_lr, total_loss))

            if validloader is not None:
                valid_mse = self.Valid(validloader)
                self.logger.info('[Valid] epoch:{}, MSE: {}'.format(e, valid_mse))

            if valid_mse < min_valid_mse and testloader is not None:
                min_valid_mse = valid_mse
                true_label, pred_label = self.Test(testloader)
                MAE, MAPE, MSE, RMSE = eval_metrix(pred_label, true_label)
                self.logger.info(
                    '[Test] MSE: {:.8f}, MAE: {:.6f}, MAPE: {:.6f}, RMSE: {:.6f}'.format(MSE, MAE, MAPE, RMSE)
                )
                early_stop = 0

                self.best_model = {
                    'solution_moe': self.solution_moe.state_dict(),
                    'dynamical_F': self.dynamical_F.state_dict()
                }
                if self.args.save_folder is not None:
                    np.save(os.path.join(self.args.save_folder, 'true_label.npy'), true_label)
                    np.save(os.path.join(self.args.save_folder, 'pred_label.npy'), pred_label)

            if self.args.early_stop is not None and early_stop > self.args.early_stop:
                self.logger.info('Early stop at epoch {}'.format(e))
                break

        self.clear_logger()
        if self.args.save_folder is not None and self.best_model is not None:
            torch.save(self.best_model, os.path.join(self.args.save_folder, 'model.pth'))
        return e
