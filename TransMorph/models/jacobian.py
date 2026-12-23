"""Canonical Jacobian determinant for the project D/H/W flow convention."""

import numpy as np
import torch


def jacobian_determinant_dhw(flow):
    """Return det(d(Id + flow)/d(D,H,W)) for channels [u_D,u_H,u_W]."""
    if torch.is_tensor(flow):
        if flow.ndim != 5 or flow.shape[1] != 3:
            raise ValueError(f"Expected Torch flow [B,3,D,H,W], got {tuple(flow.shape)}")
        flow = flow.float()
        du_d, du_h, du_w = torch.gradient(flow, dim=(2, 3, 4), edge_order=1)
        j11, j12, j13 = 1.0 + du_d[:, 0], du_h[:, 0], du_w[:, 0]
        j21, j22, j23 = du_d[:, 1], 1.0 + du_h[:, 1], du_w[:, 1]
        j31, j32, j33 = du_d[:, 2], du_h[:, 2], 1.0 + du_w[:, 2]
    else:
        flow = np.asarray(flow, dtype=np.float64)
        if flow.ndim != 4 or flow.shape[0] != 3:
            raise ValueError(f"Expected NumPy flow [3,D,H,W], got {flow.shape}")
        u_d, u_h, u_w = flow
        ud_d, ud_h, ud_w = np.gradient(u_d)
        uh_d, uh_h, uh_w = np.gradient(u_h)
        uw_d, uw_h, uw_w = np.gradient(u_w)
        j11, j12, j13 = 1.0 + ud_d, ud_h, ud_w
        j21, j22, j23 = uh_d, 1.0 + uh_h, uh_w
        j31, j32, j33 = uw_d, uw_h, 1.0 + uw_w
    return (
        j11 * (j22 * j33 - j23 * j32)
        - j12 * (j21 * j33 - j23 * j31)
        + j13 * (j21 * j32 - j22 * j31)
    )


def torch_jacobian_det(flow):
    """Backward-compatible alias for historical callers."""
    return jacobian_determinant_dhw(flow)
