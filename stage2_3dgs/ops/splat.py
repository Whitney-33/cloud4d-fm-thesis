"""FP32 local splat. Centres and standard deviations are measured in 25 m voxels."""
import torch
import triton
import triton.language as tl


@triton.jit
def _splat(C, S, A, VOL, DC, DS, DA, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cx, cy, cz = tl.load(C+3*i), tl.load(C+3*i+1), tl.load(C+3*i+2)
    sx, sy, sz = tl.load(S+3*i), tl.load(S+3*i+1), tl.load(S+3*i+2)
    x = tl.floor(cx).to(tl.int32) + j//289 - 8
    y = tl.floor(cy).to(tl.int32) + j//17%17 - 8
    z = tl.floor(cz).to(tl.int32) + j%17 - 8
    dx, dy, dz = (x+.5-cx)/sx, (y+.5-cy)/sy, (z+.5-cz)/sz
    dist = dx*dx + dy*dy + dz*dz
    valid = (j<4913)&(x>=0)&(x<200)&(y>=0)&(y<200)&(z>=0)&(z<160)&(dist<=9.)
    k = (x*200+y)*160+z
    kernel = tl.exp(-.5*dist)
    amp = tl.load(A+i)
    if BACKWARD:
        upstream = tl.load(VOL+k, mask=valid, other=0.) * kernel
        tl.atomic_add(DA+i, tl.sum(upstream,0), sem="relaxed")
        term = upstream * amp
        tl.atomic_add(DC+3*i, tl.sum(term*dx/sx,0), sem="relaxed")
        tl.atomic_add(DC+3*i+1, tl.sum(term*dy/sy,0), sem="relaxed")
        tl.atomic_add(DC+3*i+2, tl.sum(term*dz/sz,0), sem="relaxed")
        tl.atomic_add(DS+3*i, tl.sum(term*dx*dx/sx,0), sem="relaxed")
        tl.atomic_add(DS+3*i+1, tl.sum(term*dy*dy/sy,0), sem="relaxed")
        tl.atomic_add(DS+3*i+2, tl.sum(term*dz*dz/sz,0), sem="relaxed")
    else:
        tl.atomic_add(VOL+k, amp*kernel, mask=valid, sem="relaxed")


class Splat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, center, sigma, amp):
        if any(t.dtype != torch.float32 for t in (center, sigma, amp)):
            raise TypeError('Native Gaussian splatting requires FP32 centers, scales and amplitudes')
        center, sigma, amp = (t.contiguous() for t in (center, sigma, amp))
        vol = amp.new_zeros((200,200,160))
        grid = (len(amp), triton.cdiv(17**3,256))
        _splat[grid](center,sigma,amp,vol,center,sigma,amp,False,256)
        ctx.save_for_backward(center,sigma,amp)
        ctx.grid = grid
        return vol

    @staticmethod
    def backward(ctx, grad):
        center,sigma,amp = ctx.saved_tensors
        grads = [torch.zeros_like(t) for t in (center,sigma,amp)]
        _splat[ctx.grid](center,sigma,amp,grad.contiguous(),*grads,True,256)
        return tuple(grads)


def verify_splat():
    # Includes overlapping kernels and two domain edges. Compare analytic derivatives
    # against ordinary autograd, treating the hard 3-sigma support as piecewise fixed.
    mu = torch.tensor([[1.21,2.34,2.15],[1.65,2.05,1.85],[199.1,199.23,159.12]],device='cuda')
    s = torch.tensor([[1.3,2.4,2.1],[2.58,1.11,2.1],[2.5,2.52,2.59]],device='cuda')
    a = torch.tensor([.3,.6,.9],device='cuda')
    inputs = [t.requires_grad_() for t in (mu,s,a)]
    volume = Splat.apply(*inputs)
    signal = torch.linspace(-1.,1.,volume.numel(),device='cuda').reshape_as(volume)
    actual = torch.autograd.grad((volume*signal).sum(),inputs)
    loss = 0.
    reference = torch.zeros_like(volume)
    for m,sg,am in zip(*inputs):
        # Independent 21-cubed stencil, wider than the implementation.
        axes = [torch.arange(max(0,int(v)-10),min(n,int(v)+11),device='cuda') for v,n in zip(m,(200,200,160))]
        ix = torch.meshgrid(*axes,indexing='ij')
        d = ((torch.stack(ix,-1)+.5-m)/sg).square().sum(-1)
        value = torch.where(d<=9,am*torch.exp(-.5*d),0.)
        reference[ix] += value.detach()
        loss = loss+(value*signal[ix]).sum()
    expected = torch.autograd.grad(loss,inputs)
    torch.testing.assert_close(volume,reference,atol=1e-6,rtol=1e-5)
    for x,y in zip(actual,expected):
        torch.testing.assert_close(x,y,atol=3e-5,rtol=3e-5)
    return {'forward_max_abs':float((volume-reference).abs().max()),
            'gradient_max_abs':[float((x-y).abs().max()) for x,y in zip(actual,expected)]}
