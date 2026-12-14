"""FP32 rotated anisotropic Gaussian splat, sharing the original 3-sigma support.

Coordinates and sigmas are in 25 m voxel units. R maps principal axes to world axes.
The derivative is piecewise, holding the hard support constant, as in revision3.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _kernel(C,S,R,A,V,DC,DS,DR,DA,BACK:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)
    j=tl.program_id(1)*B+tl.arange(0,B)
    cx,cy,cz=tl.load(C+3*i),tl.load(C+3*i+1),tl.load(C+3*i+2)
    sx,sy,sz=tl.load(S+3*i),tl.load(S+3*i+1),tl.load(S+3*i+2)
    r00,r01,r02=tl.load(R+9*i),tl.load(R+9*i+1),tl.load(R+9*i+2)
    r10,r11,r12=tl.load(R+9*i+3),tl.load(R+9*i+4),tl.load(R+9*i+5)
    r20,r21,r22=tl.load(R+9*i+6),tl.load(R+9*i+7),tl.load(R+9*i+8)
    x=tl.floor(cx).to(tl.int32)+j//289-8
    y=tl.floor(cy).to(tl.int32)+j//17%17-8
    z=tl.floor(cz).to(tl.int32)+j%17-8
    dx,dy,dz=x+.5-cx,y+.5-cy,z+.5-cz
    qx=dx*r00+dy*r10+dz*r20
    qy=dx*r01+dy*r11+dz*r21
    qz=dx*r02+dy*r12+dz*r22
    nx,ny,nz=qx/sx,qy/sy,qz/sz
    dist=nx*nx+ny*ny+nz*nz
    valid=(j<4913)&(x>=0)&(x<200)&(y>=0)&(y<200)&(z>=0)&(z<160)&(dist<=9.)
    k=(x*200+y)*160+z
    kernel=tl.exp(-.5*dist)
    amp=tl.load(A+i)
    if BACK:
        u=tl.load(V+k,mask=valid,other=0.)*kernel
        tl.atomic_add(DA+i,tl.sum(u,0),sem='relaxed')
        t=u*amp
        ax,ay,az=qx/(sx*sx),qy/(sy*sy),qz/(sz*sz)
        tl.atomic_add(DC+3*i,tl.sum(t*(r00*ax+r01*ay+r02*az),0),sem='relaxed')
        tl.atomic_add(DC+3*i+1,tl.sum(t*(r10*ax+r11*ay+r12*az),0),sem='relaxed')
        tl.atomic_add(DC+3*i+2,tl.sum(t*(r20*ax+r21*ay+r22*az),0),sem='relaxed')
        tl.atomic_add(DS+3*i,tl.sum(t*qx*qx/(sx*sx*sx),0),sem='relaxed')
        tl.atomic_add(DS+3*i+1,tl.sum(t*qy*qy/(sy*sy*sy),0),sem='relaxed')
        tl.atomic_add(DS+3*i+2,tl.sum(t*qz*qz/(sz*sz*sz),0),sem='relaxed')
        tl.atomic_add(DR+9*i,tl.sum(-t*dx*ax,0),sem='relaxed')
        tl.atomic_add(DR+9*i+1,tl.sum(-t*dx*ay,0),sem='relaxed')
        tl.atomic_add(DR+9*i+2,tl.sum(-t*dx*az,0),sem='relaxed')
        tl.atomic_add(DR+9*i+3,tl.sum(-t*dy*ax,0),sem='relaxed')
        tl.atomic_add(DR+9*i+4,tl.sum(-t*dy*ay,0),sem='relaxed')
        tl.atomic_add(DR+9*i+5,tl.sum(-t*dy*az,0),sem='relaxed')
        tl.atomic_add(DR+9*i+6,tl.sum(-t*dz*ax,0),sem='relaxed')
        tl.atomic_add(DR+9*i+7,tl.sum(-t*dz*ay,0),sem='relaxed')
        tl.atomic_add(DR+9*i+8,tl.sum(-t*dz*az,0),sem='relaxed')
    else:
        tl.atomic_add(V+k,amp*kernel,mask=valid,sem='relaxed')

class RotatedSplat(torch.autograd.Function):
    @staticmethod
    def forward(ctx,center,sigma,rotation,amplitude):
        tensors=(center,sigma,rotation,amplitude)
        if any(t.dtype!=torch.float32 or not t.is_cuda for t in tensors):
            raise TypeError('Gaussian decoder requires CUDA FP32')
        c,s,r,a=(t.contiguous() for t in tensors)
        v=a.new_zeros((200,200,160))
        grid=(len(a),triton.cdiv(4913,256))
        if len(a): _kernel[grid](c,s,r,a,v,c,s,r,a,False,256)
        ctx.save_for_backward(c,s,r,a)
        ctx.grid=grid
        return v
    @staticmethod
    def backward(ctx,upstream):
        c,s,r,a=ctx.saved_tensors
        grads=[torch.zeros_like(t) for t in (c,s,r,a)]
        if len(a): _kernel[ctx.grid](c,s,r,a,upstream.contiguous(),*grads,True,256)
        return tuple(grads)

def rotation_matrix(vector):
    """Smooth unit quaternion centered on identity, no singular zero-angle branch."""
    q=torch.nn.functional.normalize(torch.cat((torch.ones_like(vector[:,:1]),vector),-1),dim=-1)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).reshape(-1,3,3)

def continuous(parameters,points,chunk=2048):
    """Analytic density at physical query positions expressed in voxel coordinates.

    Includes the same 3-sigma support. No grid interpolation and no extra half voxel.
    Caller supplies the chosen endpoint gate-pruned parameters and applies a separately
    locked density cutoff, if required by its scoring protocol.
    """
    c,s,r,a=(parameters[k] for k in ('center','sigma','rotation','amplitude'))
    values=points.new_zeros(len(points),dtype=torch.float32)
    for start in range(0,len(a),chunk):
        d=points[None,:,:]-c[start:start+chunk,None,:]
        q=torch.einsum('kpi,kij->kpj',d,r[start:start+chunk])
        dist=(q/s[start:start+chunk,None,:]).square().sum(-1)
        values=values+(torch.where(dist<=9,torch.exp(-.5*dist),0)*a[start:start+chunk,None]).sum(0)
    return values

def verify():
    c=torch.tensor([[1.21,2.34,2.15],[1.65,2.05,1.85],[199.1,199.23,159.12]],device='cuda',requires_grad=True)
    s=torch.tensor([[1.3,2.4,2.1],[2.58,1.11,2.1],[2.5,2.52,2.59]],device='cuda',requires_grad=True)
    v=torch.tensor([[.1,.3,-.2],[-.3,.2,.1],[.2,-.1,.4]],device='cuda',requires_grad=True)
    a=torch.tensor([.3,.6,.9],device='cuda',requires_grad=True)
    r=rotation_matrix(v)
    inputs=(c,s,v,a)
    actual=RotatedSplat.apply(c,s,r,a)
    signal=torch.linspace(-1,1,actual.numel(),device='cuda').reshape_as(actual)
    got=torch.autograd.grad((actual*signal).sum(),inputs,retain_graph=True)
    expected=torch.zeros_like(actual); loss=0.
    for mu,sd,rot,amp in zip(c,s,r,a):
        axes=[torch.arange(max(0,int(x)-10),min(n,int(x)+11),device='cuda') for x,n in zip(mu,(200,200,160))]
        ix=torch.meshgrid(*axes,indexing='ij')
        q=(torch.stack(ix,-1)+.5-mu)@rot
        dist=(q/sd).square().sum(-1)
        val=torch.where(dist<=9,amp*torch.exp(-.5*dist),0)
        expected[ix]+=val.detach()
        loss=loss+(val*signal[ix]).sum()
    want=torch.autograd.grad(loss,inputs)
    torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
    for g,w in zip(got,want): torch.testing.assert_close(g,w,rtol=2e-4,atol=8e-5)
    from stage2_3dgs.ops.splat import Splat
    identity=torch.eye(3,device='cuda').expand(3,3,3).contiguous()
    flat=RotatedSplat.apply(c.detach(),s.detach(),identity,a.detach())
    old=Splat.apply(c.detach(),s.detach(),a.detach())
    torch.testing.assert_close(flat,old,rtol=2e-5,atol=2e-6)
    points=torch.tensor([[.5,.5,.5],[2.5,2.5,2.5],[199.5,199.5,159.5]],device='cuda')
    density=continuous(dict(center=c,sigma=s,rotation=r,amplitude=a),points)
    idx=(points-.5).long().T
    torch.testing.assert_close(density,actual[tuple(idx)],rtol=2e-5,atol=2e-6)
    return dict(forward_max_abs=float((actual-expected).detach().abs().max()),
                gradient_max_abs=[float((g-w).abs().max()) for g,w in zip(got,want)],
                identity_parity_max_abs=float((flat-old).abs().max()),continuous_grid_center_parity=True)
