"""Geometry in the depth input's raw code units; ROS metric geometry lives separately."""
import numpy as np
from scipy.spatial import cKDTree


def neighbor_points(depth,intr,u,v,radius):
    h,w=depth.shape
    xs=np.arange(max(0,u-radius),min(w,u+radius+1))
    ys=np.arange(max(0,v-radius),min(h,v+radius+1))
    yy,xx=np.meshgrid(ys,xs,indexing="ij")
    depth_values=depth[yy,xx].astype(float)
    valid=depth_values>0
    z=depth_values[valid]
    if len(z)<20:
        return None
    # Use detector coordinates and raw depth codes. Global scale cancels in the eigenvectors.
    points=np.c_[(xx[valid]-intr["cx"])*z/intr["fx"],(yy[valid]-intr["cy"])*z/intr["fy"],z]
    tree=cKDTree(points)
    center=np.array([(u-intr["cx"])*np.median(z)/intr["fx"],(v-intr["cy"])*np.median(z)/intr["fy"],np.median(z)])
    nn=points[tree.query(center,k=min(len(points),160))[1]]
    nn=nn[np.abs(nn[:,2]-np.median(nn[:,2]))<35]
    if len(nn)<20:
        return None
    return nn, center, valid.mean()


def neighborhood(depth,intr,u,v,radius):
    points = neighbor_points(depth, intr, u, v, radius)
    if points is None:
        return None
    nn, center, valid_fraction = points
    eig,axis=np.linalg.eigh(np.cov(nn.T))
    normal=axis[:,0]
    if normal@center>0:
        normal=-normal
    return normal,np.sqrt(max(eig[0],0)),max(eig[0],0)/eig.clip(min=0).sum(),len(nn),valid_fraction


def backproject_depth_code(depth, pixel, intrinsics):
    u, v = pixel
    x, y = round(u), round(v)
    h, w = depth.shape
    if not (0 <= x < w and 0 <= y < h):
        return None
    window = depth[max(0, y - 2):y + 3, max(0, x - 2):x + 3]
    valid = window[window > 0]
    if not len(valid):
        return None
    z = float(np.median(valid))
    return [(u - intrinsics["cx"]) * z / intrinsics["fx"],
            (v - intrinsics["cy"]) * z / intrinsics["fy"], z]
