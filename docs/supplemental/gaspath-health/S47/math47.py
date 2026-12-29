"""Check alternate implementations of the same causal convolution and its derivative."""
from learner47 import *
import time
def nopad(self,x):
 v=self.start(x.transpose(1,2))
 for layer in self.layers:
  d=2*layer.dilation[0]
  u=layer(torch.cat([v.new_zeros((*v.shape[:2],d)),v],dim=2))
  v=v+.5*F.gelu(u)
 return self.out(v[:,:,-1])
def shifted(self,x):
 v=F.linear(x,self.start.weight[:,:,0],self.start.bias)
 for layer in self.layers:
  l=v.shape[1];d=layer.dilation[0]
  a=torch.cat([v.new_zeros((len(v),2*d,32)),v],dim=1)
  z=torch.cat([a[:,k*d:k*d+l] for k in range(3)],dim=-1)
  u=F.linear(z,layer.weight.transpose(1,2).reshape(32,96),layer.bias)
  v=v+.5*F.gelu(u)
 return self.out(v[:,-1])
def main():
 rows=[]
 for n in (320,64):
  torch.manual_seed(42)
  net=TCN(n).cuda();x=torch.randn(256,n,3,device='cuda',requires_grad=True)
  target=torch.randn(256,90,device='cuda')
  for i,func in enumerate([TCN.forward,nopad,shifted]):
   def step():
    net.zero_grad(set_to_none=True);x.grad=None
    y=func(net,x);((y-target)**2).mean().backward()
    return y.detach()
   out=step();grad=torch.cat([p.grad.ravel() for p in list(net.parameters())+[x]])
   if i==0:ref=out;g0=grad
   torch.cuda.synchronize()
   start=time.monotonic()
   for j in range(4):step()
   torch.cuda.synchronize()
   rows.append([n,i,(time.monotonic()-start)/4,(ref-out).abs().max().item(),(grad-g0).abs().max().item()])
   print(rows[-1],flush=True)
 write('timing',rows,'length variant seconds forward_error gradient_error')
if __name__=='__main__':main()
