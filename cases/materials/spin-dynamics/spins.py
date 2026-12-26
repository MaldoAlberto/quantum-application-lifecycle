"""Magnetization of a 2D Ising magnet after a transverse field is switched on, four ways.

H = -sum_<ij> Z_i Z_j - h sum_i X_i on an open square lattice (J = 1). Start: all spins up. Output: mean <Z>.
sv   state vector            exact for the chosen Trotter steps; memory grows as 2^N
spd  sparse Pauli dynamics   evolves the observable and drops small Pauli strings; also models the noisy device
mps  matrix product state    TEBD with swaps; keeps at most chi numbers per bond
All use second-order Trotter with r field layers and r - 1 coupling layers: the outer half coupling layers act
trivially, because the start and the measurement are both in the Z basis.
"""
import time

import numpy as np


def lattice(nx,ny):
    q=lambda x,y:x*ny+y
    return nx*ny,[(q(x,y),q(x+1,y)) for x in range(nx-1) for y in range(ny)]+[(q(x,y),q(x,y+1)) for x in range(nx) for y in range(ny-1)]
def zz_diag(N,E):
    b=np.arange(2**N,dtype=np.int64);s=np.zeros(2**N,np.float32)
    for i,j in E: s+=1-2*(((b>>(N-1-i))^(b>>(N-1-j)))&1).astype(np.float32)
    return s
def mz_diag(N):
    b=np.arange(2**N,dtype=np.int64);return sum(1-2*((b>>i)&1).astype(np.float32) for i in range(N))/N
def rx(psi,N,q,c,s):
    t=psi.reshape(2**q,2,-1);a=t[:,0].copy();t[:,0]=c*a+s*t[:,1];t[:,1]=s*a+c*t[:,1]
def sv(N,E,h,t,r,D=None,p=0.,rng=None,dtype=np.complex64):
    """r X layers, r-1 ZZ layers (outer half ZZ layers act trivially). exp(-iHt), H=-sum ZZ - h sum X"""
    D=zz_diag(N,E) if D is None else D;dt=t/r;c,s=np.cos(h*dt),1j*np.sin(h*dt)
    psi=np.zeros(2**N,dtype);psi[0]=1;ph=np.exp(1j*dt*D).astype(dtype)
    for k in range(r):
        for q in range(N): rx(psi,N,q,c,s)
        if k<r-1:
            psi*=ph
            if p:
                for e in E:
                    for q in e:
                        if rng.random()<p:
                            v=psi.reshape(2**q,2,-1);w=rng.integers(3)
                            if w<2: v[:]=v[:,::-1].copy()          # X, or Y up to a phase
                            if w>0: v[:,1]*=-1                     # Z part
    return psi
def mag(psi,M): return float((np.abs(psi)**2)@M)
def spd(N,E,h,t,r,delta,cap=4_000_000,damp=1.,idle=None,measure=None):
    """Heisenberg picture of mean Z, Pauli strings (x,z) as bit masks with real coefficients for Hermitian strings.
    idle: optional (fx, fz), arrays with the factor per qubit and coupling layer on strings with X or Y, and with Z.
    measure: optional (x, z, c) to follow instead of mean Z. If any string has X, a last half coupling layer is added:
    it acts trivially only for measurements in the Z basis."""
    dt=t/r;x=np.zeros(N,np.uint64);z=np.array([1<<i for i in range(N)],np.uint64);c=np.full(N,1/N)
    if measure is not None: x,z,c=(np.asarray(a,d) for a,d in zip(measure,(np.uint64,np.uint64,float)))
    pc=lambda a:np.bitwise_count(a).astype(np.int64)
    def rot(x,z,c,gx,gz,th):
        # U^dag P U, U=exp(-i th G/2): P -> cos P + sin * i G P (Hermitian) for anticommuting P
        gx,gz=np.uint64(gx),np.uint64(gz);a=((pc(x&gz)+pc(z&gx))&1)==1
        if not a.any(): return x,z,c
        xa,za,ca=x[a],z[a],c[a];nx,nz=xa^gx,za^gz
        # P=i^{|x&z|} X^x Z^z ; i*G*P phase
        k=(1+pc(gx&gz)+pc(xa&za)+2*pc(gz&xa)-pc(nx&nz))%4
        assert not (k&1).any()
        cn=ca*np.sin(th)*np.where(k==0,1,-1);c=c.copy();c[a]*=np.cos(th)
        X=np.concatenate([x,nx]);Z=np.concatenate([z,nz]);C=np.concatenate([c,cn])
        key=(X<<np.uint64(N))|Z if N<=32 else None
        if key is None:
            o=np.lexsort((Z,X));X,Z,C=X[o],Z[o],C[o];new=np.r_[True,(X[1:]!=X[:-1])|(Z[1:]!=Z[:-1])];f=np.flatnonzero(new)
        else:
            o=np.argsort(key);key=key[o];X,Z,C=X[o],Z[o],C[o];f=np.flatnonzero(np.r_[True,key[1:]!=key[:-1]])
        C=np.add.reduceat(C,f);X,Z=X[f],Z[f];m=np.abs(C)>delta/N
        if m.sum()>cap: raise MemoryError
        return X[m],Z[m],C[m]
    def couple(x,z,c,th):
        for i,j in E[::-1]:
            if damp<1:                           # noise acts after the gate, so first in the Heisenberg picture
                for q in (i,j): c=c*np.where(((x|z)>>np.uint64(q))&np.uint64(1),damp,1.)
            x,z,c=rot(x,z,c,0,(1<<i)|(1<<j),th)
        return x,z,c
    n=N
    if x.any(): x,z,c=couple(x,z,c,-dt)
    for k in range(r):
        for q in range(N): x,z,c=rot(x,z,c,1<<q,0,-2*h*dt)
        if k<r-1:
            if idle is not None:
                for q in range(N):
                    bx,bz=(x>>np.uint64(q))&np.uint64(1),(z>>np.uint64(q))&np.uint64(1)
                    c=c*np.where(bx==1,idle[0][q],np.where(bz==1,idle[1][q],1.))
            x,z,c=couple(x,z,c,-2*dt)
        n=max(n,len(c))
    return float(c[x==0].sum()),n
def mps(nx,ny,h,t,r,chi):
    """TEBD on the lattice read column by column; bonds between columns use swaps."""
    N,E=lattice(nx,ny);dt=t/r;A=[np.array([1,0],complex).reshape(1,2,1) for _ in range(N)];cen=[0]
    U=np.array([[np.cos(h*dt),1j*np.sin(h*dt)],[1j*np.sin(h*dt),np.cos(h*dt)]])
    ZZ=np.exp(1j*dt*np.array([[1,-1],[-1,1]]))
    def move(k):
        while cen[0]<k:
            i=cen[0];a,b,d=A[i].shape;Q,R=np.linalg.qr(A[i].reshape(a*b,d));A[i]=Q.reshape(a,b,-1);A[i+1]=np.tensordot(R,A[i+1],1);cen[0]+=1
        while cen[0]>k:
            i=cen[0];a,b,d=A[i].shape;Q,R=np.linalg.qr(A[i].reshape(a,b*d).T);A[i]=Q.T.reshape(-1,b,d);A[i-1]=np.tensordot(A[i-1],R.T,1);cen[0]-=1
    def two(i,gate,swap):
        move(i);T=np.tensordot(A[i],A[i+1],1);T=T*ZZ[None,:,:,None] if gate else T
        if swap: T=T.transpose(0,2,1,3)
        a,_,_,d=T.shape;u,s,v=np.linalg.svd(T.reshape(2*a,2*d),full_matrices=False);k=min(chi,int((s>1e-10*s[0]).sum()));s=s[:k]/np.linalg.norm(s[:k])
        A[i]=u[:,:k].reshape(a,2,k);A[i+1]=(s[:,None]*v[:k]).reshape(k,2,d);cen[0]=i+1
    for k in range(r):
        for i in range(N): A[i]=np.einsum("ab,xby->xay",U,A[i])
        if k==r-1: break
        for x in range(nx):
            for y in range(ny-1): two(x*ny+y,True,False)
        for x in range(nx-1):                                   # pair (x,y)-(x+1,y): bring each site next to its partner
            for y in range(ny-1,-1,-1):
                i,j=x*ny+y,(x+1)*ny+y
                for s in range(i,j-1): two(s,False,True)
                two(j-1,True,False)
                for s in range(j-2,i-1,-1): two(s,False,True)
    m=0
    for i in range(N):
        move(i);p=np.sum(np.abs(A[i])**2,axis=(0,2));m+=(p[0]-p[1])/p.sum()
    return float(m/N)
