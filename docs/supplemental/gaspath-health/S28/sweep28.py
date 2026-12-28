"""Lag sensitivity and missed versus compensated measurements. Exploratory checks."""
from evaluate28 import *
def main():
 w,g,f,t=load();x,y=signals(w);Y=block(center(y));tr=f==0;b=f==2
 sweep=[];out={};weight=[]
 for delay in [0,4,7,9,12,16,24]:
  xx=x.copy();xx[:,:,1:]=x[:,np.maximum(0,np.arange(160)-delay),1:]
  B=solve(bank(xx[tr]),y[tr],g[tr])
  m=np.concatenate([block(bank(xx[i:i+512]))@B for i in range(0,len(xx),512)])
  for i,s in enumerate([32,96]):
   val=stats((Y-m)[b,i],g[b])
   if not delay:out[s]=val.copy()
   delta=val[:,0]-out[s][:,0];sweep.append([delay,s,*val.mean(0),delta.mean(),*ci(delta)])
 save('lag_sensitivity',sweep,'lag horizon mean local probe delta_mean low high')
 # Numerical sensitivity to possible reference contamination. Not a thermodynamic fault model.
 # Use observed interquartile differences of final changes in fit windows only.
 u=center(x[tr])[:,-16:,1:].mean(1)
 B=solve(bank(x[tr]),y[tr],g[tr]);scale=np.quantile(u,.75,axis=0)-np.quantile(u,.25,axis=0)
 row=[]
 for tag,a in [('speed',[1,0]),('pressure',[0,1]),('both',[1,1])]:
  perturb=np.zeros((1,160,3))
  perturb[:,64:,1:]=np.array(a)*scale*((np.arange(96)+.5)/96)[:,None]
  response=block(bank(perturb)@B)[0]
  for i,h in enumerate([32,96]):
   row.append([tag,h,*(scale*a),response[i,0],abs(response[i,1:]).max()])
 save('conditioning',row,'changed horizon speed_delta pressure_delta mean_prediction_shift max_local_shift')
 print('COMPLETE sweep')
if __name__=='__main__':main()
