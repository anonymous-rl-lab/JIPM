"""Literal row_features extraction from the archived Costanzo implementation."""
import numpy as np
EPS = .05

def row_features(a,b,z,sd,p,reported,n=1):
    ma,mb=not np.isfinite(a),not np.isfinite(b);complete=not(ma or mb)
    a=1. if ma else a;b=1. if mb else b
    da,db=a-1,b-1;scale=abs(da)+abs(db)+EPS;res=z-a*b if complete else 0.
    sa=np.array([a-b,np.log(a)-np.log(b),da*da-db*db,(a-b)/scale,da/np.sqrt(da*da+EPS**2)-db/np.sqrt(db*db+EPS**2),float(ma)-float(mb)])
    sy=np.array([(a+b)/2,abs(a-b),a*b,scale,float(ma)+float(mb)])
    raw=abs(z-a)-abs(z-b);raw_null=abs(a*b-a)-abs(a*b-b)
    retain=res*(db/(db*db+EPS**2)-da/(da*da+EPS**2))
    aa=np.array([raw,raw-raw_null,(raw-raw_null)/scale,retain,res*(a-b)/scale,res*(da/np.sqrt(da*da+EPS**2)-db/np.sqrt(db*db+EPS**2))]) if complete else np.zeros(6)
    ss=np.array([res,abs(res),z,sd,np.clip(reported/(sd+.01),-20,20),min(-np.log10(max(p,1e-100)),20),abs(reported-res) if complete else 0.,float(complete and abs(reported-res)>.00025),np.log1p(n),reported,abs(reported),float(not complete)])
    return sa,sy,aa,ss
