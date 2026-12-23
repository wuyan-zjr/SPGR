import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from networks.egnn import EGNN_dynamics_AD4, remove_mean
from energy.a4 import A4


def em_solve_reverse(model, start_samples, ts, n_particles, verbose=False):
    W = torch.zeros(start_samples.shape[0], device=start_samples.device)
    all_samples = []
    
    with torch.no_grad():
        samples = remove_mean(start_samples, n_particles, 3)
        all_samples.append(samples)
        
        for i in range(len(ts) - 1, 0, -1):
            t = torch.ones(samples.shape[0], 1, device=samples.device) * ts[i]
            t_prev = torch.ones(samples.shape[0], 1, device=samples.device) * ts[i - 1]

            delta_t = (t - t_prev).abs()
            x_hat = remove_mean(model(samples, t.squeeze(-1)), n_particles, 3)

            mean = t_prev ** 2 / t ** 2 * samples + (1 - t_prev ** 2 / t ** 2) * x_hat
            std = torch.sqrt(t_prev ** 2 / t ** 2 * (t ** 2 - t_prev ** 2))

            new_samples = mean + std * remove_mean(torch.randn_like(samples), n_particles, 3)

            fwd = torch.distributions.Normal(mean, std).log_prob(new_samples)
            fwd = fwd.sum(-1)

            new_mean = new_samples
            new_std = torch.sqrt(t ** 2 - t_prev ** 2)
            bwd = torch.distributions.Normal(new_mean, new_std).log_prob(samples)
            bwd = bwd.sum(-1)

            W = W - fwd + bwd
            
            if verbose:
                print(f"Step {i}: fwd={fwd.mean().item():.4f}, bwd={bwd.mean().item():.4f}")
            
            all_samples.append(new_samples)
            samples = new_samples
            
    return samples, W, all_samples


def em_solve_forward(model, start_samples, ts, n_particles, verbose=False):
    W = torch.zeros(start_samples.shape[0], device=start_samples.device)
    
    with torch.no_grad():
        samples = remove_mean(start_samples, n_particles, 3)
        
        for i in range(len(ts) - 1):
            t = torch.ones(samples.shape[0], 1, device=samples.device) * ts[i]
            t_next = torch.ones(samples.shape[0], 1, device=samples.device) * ts[i + 1]

            std = torch.sqrt(t_next ** 2 - t ** 2)
            mean = samples
            new_samples = mean + std * remove_mean(torch.randn_like(samples), n_particles, 3)

            fwd = torch.distributions.Normal(mean, std).log_prob(new_samples)
            fwd = fwd.sum(-1)

            x_hat = remove_mean(model(new_samples, t_next.squeeze(-1)), n_particles, 3)
            new_mean = t ** 2 / t_next ** 2 * new_samples + (1 - t ** 2 / t_next ** 2) * x_hat
            new_std = torch.sqrt(t ** 2 / t_next ** 2 * (t_next ** 2 - t ** 2))
            
            bwd = torch.distributions.Normal(new_mean, new_std).log_prob(samples)
            bwd = bwd.sum(-1)

            W = W - fwd + bwd
            
            if verbose:
                print(f"Step {i}: fwd={fwd.mean().item():.4f}, bwd={bwd.mean().item():.4f}")

            samples = new_samples
            
    return samples, W


def compute_free_energy_difference(W1, W2, n_iter=10000, tol=1e-4):
    df1 = torch.logsumexp(W1, 0).item() - np.log(W1.shape[0])
    df2 = -torch.logsumexp(W2, 0).item() + np.log(W2.shape[0])
    df_mean = (df1 + df2) / 2
    
    df_bar = df_mean
    for _ in range(n_iter):
        df_bar_new = (
            torch.logsumexp(torch.nn.LogSigmoid()(W1 - df_bar), 0) -
            torch.logsumexp(torch.nn.LogSigmoid()(W2 + df_bar), 0) + df_bar
        ).item()
        
        if np.abs(df_bar_new - df_bar) < tol:
            df_bar = df_bar_new
            break
        df_bar = df_bar_new
    
    return df1, df2, df_mean, df_bar


def main():
    parser = argparse.ArgumentParser(
        description='Inference with diffusion model using Jarzynski equality',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python inference_dm.py --model_path checkpoints/ema_net_final.pt --n_particles 43
  
  python inference_dm.py --model_path checkpoints/ema_net_final.pt --n_particles 43 \\
      --data_path data/4A_0.0_align.pt --data_scaling 5.0 --n_samples 1000
  
  python inference_dm.py --model_path checkpoints/ema_net_final.pt --n_particles 43 \\
      --tmax 100 --tmin 1e-3 --rho 7 --steps 1000
        """
    )
    
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint (.pt)')
    parser.add_argument('--n_particles', type=int, required=True,
                        help='Number of particles in the system')
    
    parser.add_argument('--data_path', type=str, default=None,
                        help='Path to data file for forward path (optional)')
    parser.add_argument('--data_scaling', type=float, default=5.0,
                        help='Scaling factor for data (default: 5.0)')
    
    parser.add_argument('--hidden_nf', type=int, default=256,
                        help='Hidden dimension size (default: 256)')
    parser.add_argument('--n_layers', type=int, default=5,
                        help='Number of EGNN layers (default: 5)')
    parser.add_argument('--recurrent', action='store_true', default=True,
                        help='Use recurrent EGNN layers')
    parser.add_argument('--attention', action='store_true', default=True,
                        help='Use attention in EGNN')
    parser.add_argument('--tanh', action='store_true', default=True,
                        help='Use tanh activation')
    
    parser.add_argument('--n_samples', type=int, default=100,
                        help='Number of samples per batch (default: 100)')
    parser.add_argument('--n_batches', type=int, default=10,
                        help='Number of batches to run (default: 10)')
    
    parser.add_argument('--tmax', type=float, default=100.0,
                        help='Maximum time for reverse diffusion (default: 100.0)')
    parser.add_argument('--tmin', type=float, default=1e-3,
                        help='Minimum time for reverse diffusion (default: 1e-3)')
    parser.add_argument('--rho', type=float, default=7.0,
                        help='Time schedule parameter rho (default: 7.0)')
    parser.add_argument('--steps', type=int, default=1000,
                        help='Number of reverse diffusion steps (default: 1000)')
    
    parser.add_argument('--output_dir', type=str, default='./',
                        help='Directory to save results (default: ./)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print detailed progress during sampling')
    
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (default: cuda)')
    
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() and args.device == 'cuda' else 'cpu'
    print(f'Using device: {device}')
    
    ts = args.tmin ** (1 / args.rho) + np.arange(args.steps) / (args.steps - 1) * (
        args.tmax ** (1 / args.rho) - args.tmin ** (1 / args.rho)
    )
    ts = ts ** args.rho
    ts = torch.tensor(ts, device=device)
    print(f'Time schedule: tmin={args.tmin:.2e}, tmax={args.tmax:.2f}, steps={args.steps}')
    
    data = None
    if args.data_path and os.path.exists(args.data_path):
        print(f'Loading data from {args.data_path}...')
        data = torch.load(args.data_path) * args.data_scaling
        print(f'Data shape: {data.shape}')
    
    energy = A4(300, 'cuda', scaling=args.data_scaling, sample_path=args.data_path, score_path=args.data_path.replace('.pt', '_grad.pkl'), lamb=0, device=device)

    print('Initializing model...')
    data_std = 1.0
    
    model = EGNN_dynamics_AD4(
        n_particles=args.n_particles,
        n_dimension=3,
        hidden_nf=args.hidden_nf,
        device=device,
        act_fn=nn.SiLU(),
        n_layers=args.n_layers,
        recurrent=args.recurrent,
        attention=args.attention,
        condition_time=True,
        tanh=args.tanh,
        mode='egnn_dynamics',
        agg='sum',
        data_sigma=data_std
    ).to(device)
    
    print(f'Loading model from {args.model_path}...')
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    model.requires_grad_(False)
    
    if hasattr(model, 'data_sigma'):
        print(f'Model data_sigma: {model.data_sigma:.4f}')
    
    print(f'Model loaded successfully. Running inference...')
    
    print('\n=== Reverse Path (Noise -> Data) ===')
    W1s = []
    
    for batch_idx in range(args.n_batches):
        print(f'Batch {batch_idx + 1}/{args.n_batches}...')
        start_samples = remove_mean(
            torch.randn(args.n_samples, 3 * args.n_particles, device=device) * ts[-1],
            args.n_particles, 3
        )
        
        samples, W, _ = em_solve_reverse(
            model, start_samples.clone(), ts, args.n_particles, verbose=args.verbose
        )
        
        W -= torch.distributions.Normal(0, ts[-1]).log_prob(start_samples).sum(-1)
        
        W += energy.log_prob(samples)
        
        W1s.append(W.flatten())
    
    W1s = torch.cat(W1s, 0)
    print(f'Reverse path: {W1s.shape[0]} work values collected')
    print(f'  Mean: {W1s.mean().item():.4f}, Std: {W1s.std().item():.4f}')
    
    W2s = []
    if data is not None:
        print('\n=== Forward Path (Data -> Noise) ===')
        
        for batch_idx in range(args.n_batches):
            print(f'Batch {batch_idx + 1}/{args.n_batches}...')
            indices = np.random.choice(data.shape[0], args.n_samples, replace=False)
            start_samples = remove_mean(
                data[indices].to(device), args.n_particles, 3
            )
            
            samples, W = em_solve_forward(
                model, start_samples.clone(), ts, args.n_particles, verbose=args.verbose
            )
            
            W += torch.distributions.Normal(0, ts[-1]).log_prob(samples).sum(-1)
            
            W -= energy.log_prob(start_samples)
            
            W2s.append(W.flatten())
        
        W2s = torch.cat(W2s, 0)
        print(f'Forward path: {W2s.shape[0]} work values collected')
        print(f'  Mean: {W2s.mean().item():.4f}, Std: {W2s.std().item():.4f}')
        
        print('\n=== Free Energy Estimates ===')
        df1, df2, df_mean, df_bar = compute_free_energy_difference(W1s, W2s)
        
        print(f'Reverse path (DF1): {df1:.4f}')
        print(f'Forward path (DF2): {df2:.4f}')
        print(f'Mean (DF1 + DF2)/2: {df_mean:.4f}')
        print(f'Bennett acceptance ratio (BAR): {df_bar:.4f}')
        
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            results = {
                'W1': W1s.cpu().numpy(),
                'W2': W2s.cpu().numpy(),
                'df1': df1,
                'df2': df2,
                'df_mean': df_mean,
                'df_bar': df_bar,
                'n_samples': W1s.shape[0],
                'tmax': args.tmax,
                'tmin': args.tmin,
                'rho': args.rho,
                'steps': args.steps,
            }
            results_path = os.path.join(args.output_dir, 'free_energy_results.npz')
            np.savez(results_path, **results)
            print(f'\nResults saved to {results_path}')
    else:
        print('\nNote: Forward path skipped (no data provided)')
        print(f'Reverse path work values: {W1s.shape[0]} samples')
        print(f'  Mean: {W1s.mean().item():.4f}, Std: {W1s.std().item():.4f}')
        
        if args.output_dir:
            os.makedirs(args.output_dir, exist_ok=True)
            results_path = os.path.join(args.output_dir, 'reverse_path_work.npz')
            np.savez(results_path, W1=W1s.cpu().numpy())
            print(f'Results saved to {results_path}')
    
    print('\nInference completed!')


if __name__ == '__main__':
    main()
