import torch
from utils import Coef
from torch.distributions import Normal
import numpy as np
from networks.egnn import remove_mean

def b_loss(x1: torch.Tensor, x2: torch.Tensor, alpha: Coef, beta: Coef, gamma: Coef, vector_field: callable, 
           center_noise: bool = False, n_particles: int = None, n_dim: int = None):
    device = x1.device
    batch_size = x1.shape[0]
    dim_size = [1 for _ in x1.shape[1:]]

    t = torch.clip(torch.rand(batch_size).to(device), 0, 1)
    
    z = torch.randn_like(x1)
    if center_noise:
        z = remove_mean(z, n_particles, n_dim)
    
    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 + gamma.t(t).reshape(-1, *dim_size) * z
    dt_x_int = alpha.dt(t).reshape(-1, *dim_size) * x1 + beta.dt(t).reshape(-1, *dim_size) * x2
    b_t = vector_field(x_int, t)
    target = dt_x_int + gamma.dt(t).reshape(-1, *dim_size) * z
    loss = 1/2 * (b_t**2).reshape(batch_size, -1).sum(-1) - (target * b_t).reshape(batch_size, -1).sum(-1)


    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 - gamma.t(t).reshape(-1, *dim_size) * z
    b_t = vector_field(x_int, t)
    target = dt_x_int - gamma.dt(t).reshape(-1, *dim_size) * z
    loss += 1/2 * (b_t**2).reshape(batch_size, -1).sum(-1) - (target * b_t).reshape(batch_size, -1).sum(-1)

    return loss.mean()


def v_loss(x1: torch.Tensor, x2: torch.Tensor, alpha: Coef, beta: Coef, gamma: Coef, vector_field: callable,
           center_noise: bool = False, n_particles: int = None, n_dim: int = None):
    device = x1.device
    batch_size = x1.shape[0]
    dim_size = [1 for _ in x1.shape[1:]]

    t = torch.clip(torch.rand(batch_size).to(device), 0, 1)

    z = torch.randn_like(x1)
    if center_noise:
        z = remove_mean(z, n_particles, n_dim)

    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 + gamma.t(t).reshape(-1, *dim_size) * z
    dt_x_int = alpha.dt(t).reshape(-1, *dim_size) * x1 + beta.dt(t).reshape(-1, *dim_size) * x2
    b_t = vector_field(x_int, t)
    target = dt_x_int
    loss = 1/2 * (b_t**2).reshape(batch_size, -1).sum(-1) - (target * b_t).reshape(batch_size, -1).sum(-1)

    return loss.mean()


def eta_loss(x1, x2, alpha: Coef, beta: Coef, gamma: Coef, score_net: callable,
             center_noise: bool = False, n_particles: int = None, n_dim: int = None):
    device = x1.device
    batch_size = x1.shape[0]
    dim_size = [1 for _ in x1.shape[1:]]

    t = torch.rand(batch_size).to(device)

    z = torch.randn_like(x1)
    if center_noise:
        z = remove_mean(z, n_particles, n_dim)

    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 + gamma.t(t).reshape(-1, *dim_size) * z
    score = score_net.score(x_int, t)
    eta = -score
    loss = gamma.t(t).flatten() * 1/2 * (eta**2).reshape(batch_size, -1).sum(-1) - (z * eta).reshape(batch_size, -1).sum(-1)


    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 - gamma.t(t).reshape(-1, *dim_size) * z
    score = score_net.score(x_int, t)
    eta = -score
    loss += gamma.t(t).flatten() * 1/2 * (eta**2).reshape(batch_size, -1).sum(-1) + (z * eta).reshape(batch_size, -1).sum(-1)

    return loss.mean()




def tsm_loss(x1: torch.Tensor, x2: torch.Tensor, s1: torch.Tensor, s2: torch.Tensor, alpha: Coef, beta: Coef, gamma: Coef, score_net: callable,
             center_noise: bool = False, n_particles: int = None, n_dim: int = None):
    device = x1.device
    batch_size = x1.shape[0]
    dim_size = [1 for _ in x1.shape[1:]]

    t = torch.rand(batch_size).to(device) * 0.5
    z = torch.randn_like(x1)
    if center_noise:
        z = remove_mean(z, n_particles, n_dim)

    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 + gamma.t(t).reshape(-1, *dim_size) * z
    score = score_net.score(x_int, t)
    target = s1 
    loss =  alpha.t(t).flatten() * 1/2 * (score**2).reshape(batch_size, -1).sum(-1) - (target * score).reshape(batch_size, -1).sum(-1)

    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 - gamma.t(t).reshape(-1, *dim_size) * z
    score = score_net.score(x_int, t)
    target = s1
    loss += (alpha.t(t).flatten() * 1/2 * (score**2).reshape(batch_size, -1).sum(-1) - (target * score).reshape(batch_size, -1).sum(-1))

    t = torch.rand(batch_size).to(device) * 0.5 + 0.5
    z = torch.randn_like(x1)
    if center_noise:
        z = remove_mean(z, n_particles, n_dim)
        
    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 + gamma.t(t).reshape(-1, *dim_size) * z
    score = score_net.score(x_int, t)
    target = s2
    loss += (beta.t(t).flatten() * 1/2 * (score**2).reshape(batch_size, -1).sum(-1) - (target * score).reshape(batch_size, -1).sum(-1))

    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 - gamma.t(t).reshape(-1, *dim_size) * z
    score = score_net.score(x_int, t)
    target = s2
    loss += (beta.t(t).flatten() * 1/2 * (score**2).reshape(batch_size, -1).sum(-1) - (target * score).reshape(batch_size, -1).sum(-1))

    return loss.mean()





def _w_from_t(t: torch.Tensor, gamma: Coef, c_base: float = 0.1, eps: float = 1e-8):
    gamma_t = gamma.t(t)
    a_val = gamma.a if hasattr(gamma, 'a') else 0.05
    gamma_max_sq = a_val * 0.25
    return 1.0 - (gamma_t ** 2) / (gamma_max_sq + eps) + c_base


def _repap_time_weight(gamma: Coef, batch_size: int, device, c_base: float = 0.1,
                       eps: float = 1e-8):
    t = torch.rand(batch_size, device=device)
    return t, _w_from_t(t, gamma, c_base, eps)


def repap_loss(hidden_features: dict, proj_heads, u_t: torch.Tensor,
               gamma: Coef, c_base: float = 0.1, eps: float = 1e-8,
               t_override=None, w_t_override=None, w_mode='u_shaped', w_const=None):
    device = u_t.device
    batch_size = u_t.shape[0]

    if w_t_override is not None:
        w_t = w_t_override
    elif w_mode == 'constant':
        w_t = torch.full((batch_size,), w_const, device=device)
    elif t_override is not None:
        w_t = _w_from_t(t_override, gamma, c_base, eps)
    else:
        _, w_t = _repap_time_weight(gamma, batch_size, device, c_base, eps)

    total_loss = 0.0
    n_layers = 0
    for layer_idx, h in hidden_features.items():
        proj = proj_heads[str(layer_idx)]
        v_hat = proj(h)
        n_particles = v_hat.shape[0] // batch_size
        v_hat_flat = v_hat.view(batch_size, -1)
        per_sample_mse = ((v_hat_flat - u_t) ** 2).view(batch_size, -1).mean(dim=1)
        total_loss += (per_sample_mse * w_t).mean()
        n_layers += 1
    return total_loss / max(n_layers, 1)


def repap_force_loss(hidden_features: dict, proj_heads, s1: torch.Tensor,
                     s2: torch.Tensor, gamma: Coef, c_base: float = 0.1,
                     eps: float = 1e-8, t_override=None, w_mode='u_shaped', w_const=None):
    device = s1.device
    batch_size = s1.shape[0]
    if t_override is not None:
        t = t_override
    else:
        t, _ = _repap_time_weight(gamma, batch_size, device, c_base, eps)
    if w_mode == 'constant':
        w_t = torch.full((batch_size,), w_const, device=device)
    else:
        w_t = _w_from_t(t, gamma, c_base, eps)

    dim_size = [1 for _ in s1.shape[1:]]
    f_t = (1 - t).reshape(-1, *dim_size) * s1 + t.reshape(-1, *dim_size) * s2

    total_loss = 0.0
    n_layers = 0
    for layer_idx, h in hidden_features.items():
        proj = proj_heads[str(layer_idx)]
        f_hat = proj(h)
        n_particles = f_hat.shape[0] // batch_size
        f_hat_flat = f_hat.view(batch_size, -1)
        per_sample_mse = ((f_hat_flat - f_t) ** 2).view(batch_size, -1).mean(dim=1)
        total_loss += (per_sample_mse * w_t).mean()
        n_layers += 1
    return total_loss / max(n_layers, 1)


def ti_loss(x1: torch.Tensor, x2: torch.Tensor, alpha: Coef, beta: Coef, gamma: Coef, score_net: callable,
             center_noise: bool = False, n_particles: int = None, n_dim: int = None):
    device = x1.device
    batch_size = x1.shape[0]
    dim_size = [1 for _ in x1.shape[1:]]

    t = torch.rand(batch_size).to(device)
    z = torch.randn_like(x1)
    if center_noise:
        z = remove_mean(z, n_particles, n_dim)

    x_int = alpha.t(t).reshape(-1, *dim_size) * x1 + beta.t(t).reshape(-1, *dim_size) * x2 + gamma.t(t).reshape(-1, *dim_size) * z
    t = t.requires_grad_()
    a = torch.autograd.grad(-score_net(x_int, t, False).sum(), t)[0]
    t = t.detach()

    return (a**2).mean()


def repap_score_loss(hidden_features: dict, proj_heads, s1: torch.Tensor,
                     s2: torch.Tensor, gamma: Coef, c_base: float = 0.1,
                     eps: float = 1e-8):
    device = s1.device
    batch_size = s1.shape[0]
    t, w_t = _repap_time_weight(gamma, batch_size, device, c_base, eps)

    mask = (t < 0.5).float().reshape(-1, 1)
    target = mask * s1 + (1 - mask) * s2

    total_loss = 0.0
    n_layers = 0
    for layer_idx, h in hidden_features.items():
        proj = proj_heads[str(layer_idx)]
        s_hat = proj(h)
        n_particles = s_hat.shape[0] // batch_size
        s_hat_flat = s_hat.view(batch_size, -1)
        per_sample_mse = ((s_hat_flat - target) ** 2).view(batch_size, -1).mean(dim=1)
        total_loss += (per_sample_mse * w_t).mean()
        n_layers += 1
    return total_loss / max(n_layers, 1)
