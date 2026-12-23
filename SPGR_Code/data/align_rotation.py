import argparse
import torch
import numpy as np


def center_of_mass_batch(positions, masses=None):
    if masses is None:
        return positions.mean(dim=1, keepdim=True)
    return (positions * masses[:, :, None]).sum(dim=1, keepdim=True) / masses.sum(dim=1, keepdim=True)


def kabsch_alignment_batch(A, B):
    H = torch.einsum("ni,bnj->bij", A, B)

    U, _, Vt = torch.linalg.svd(H)

    det_sign = torch.det(U @ Vt)
    Vt[det_sign < 0, -1, :] *= -1

    R = U @ Vt

    return R


def superimpose_B_onto_A(A, B, masses=None):
    A_com = A.mean(dim=0, keepdim=True)
    B_com = center_of_mass_batch(B, masses)

    A_centered = A - A_com
    B_centered = B - B_com

    R = kabsch_alignment_batch(A_centered, B_centered)

    B_aligned = torch.einsum("bij,bnj->bni", R, B_centered) + A_com

    return B_aligned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Align configurations to a reference structure')
    parser.add_argument('--ref_conf_file', type=str, required=True,
                        help='Path to reference configuration file')
    parser.add_argument('--ref_idx', type=int, default=0,
                        help='Index of reference configuration in the file (default: 0)')
    parser.add_argument('--align_file_path', type=str, required=True,
                        help='Path to save the aligned configurations')
    parser.add_argument('--target_file', type=str, required=True,
                        help='Path to target configuration file to align')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (default: cuda)')
    
    args = parser.parse_args()
    
    data = torch.load(args.ref_conf_file).to(args.device).reshape(-1, 66)
    ref = data[args.ref_idx].reshape(22, 3)

    data = torch.load(args.target_file).to(args.device)
    b = data.reshape(-1, 22, 3).clone()
    align = superimpose_B_onto_A(ref, b).reshape(-1, 22*3)
    torch.save(align, args.align_file_path)