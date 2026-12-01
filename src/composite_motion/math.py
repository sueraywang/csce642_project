"""Internal quaternions use Isaac Lab's scalar-first (w,x,y,z) convention."""
import torch


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def multiply(a, b):
    w1, v1 = a[..., :1], a[..., 1:]
    w2, v2 = b[..., :1], b[..., 1:]
    return torch.cat((w1*w2 - (v1*v2).sum(-1, keepdim=True),
                      w1*v2 + w2*v1 + torch.linalg.cross(v1, v2, dim=-1)), -1)


def rotate(q, v):
    qv, v = torch.broadcast_tensors(q[..., 1:], v)
    t = 2 * torch.linalg.cross(qv, v, dim=-1)
    return v + q[..., :1]*t + torch.linalg.cross(qv, t, dim=-1)


def heading_inverse(q):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    out = torch.zeros_like(q)
    out[..., 0] = torch.cos(yaw/2)
    out[..., 3] = -torch.sin(yaw/2)
    return out


def slerp(a, b, frac):
    dot = (a*b).sum(-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    dot = dot.abs().clamp(max=1)
    angle = torch.acos(dot.clamp(max=1-1e-7))
    denom = torch.sin(angle).clamp_min(1e-7)
    out = torch.sin((1-frac)*angle)/denom*a + torch.sin(frac*angle)/denom*b
    out = torch.where(dot > .9995, (1-frac)*a + frac*b, out)
    return torch.nn.functional.normalize(out, dim=-1)
