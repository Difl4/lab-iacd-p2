"""How often each seat collapses (24-25 Nov margin matches): a fair share >= 1.0 at its peak over turns 50-125 and a
drop of >= 0.6 by its low over turns 200-300 (Voronoi share over the living riders' mean, every 25 turns). Seats
labelled by their exact agent (the first version pooled every non-margin seat as sharp, wrong once other agents sat
in the match). usage: collapse.py GAMES_DIR"""
import sys, json, glob, numpy as np
from collections import deque
from tron.engine import TronGame
n=128; D=((1,0),(-1,0),(0,1),(0,-1)); CHECK=range(25,401,25); MV={'F':'forward','L':'left','R':'right'}
def voronoi(board, heads, alive, k):
    dist=np.full((n,n),-1,np.int32); own=np.full((n,n),-1,np.int32); q=deque()
    for i in np.flatnonzero(alive):
        r,c=heads[i]; dist[r,c]=0; own[r,c]=i; q.append((r,c))
    while q:
        r,c=q.popleft()
        for dr,dc in D:
            rr,cc=(r+dr)%n,(c+dc)%n
            if board[rr,cc]: continue
            if dist[rr,cc]==-1: dist[rr,cc]=dist[r,c]+1; own[rr,cc]=own[r,c]; q.append((rr,cc))
            elif dist[rr,cc]==dist[r,c]+1 and own[rr,cc]!=own[r,c]: own[rr,cc]=-2
    return np.bincount(own[own>=0].ravel(),minlength=k)
rows=[]
for f in sorted(glob.glob(sys.argv[1]+'/seed_*.json')):
    d=json.load(open(f)); lu=d['lineup']; k=len(lu); res=d['results'][0]; mv=d['moves'][0]
    g=TronGame(n_riders=k,size=n,max_turns=d['max_turns'],seed=d['seeds'][0]); traj={i:{} for i in range(k)}
    for t in range(1,401):
        if t-1>=len(mv) or len(g.alive)<=1: break
        s=mv[t-1]; g.step({r.index:MV[s[r.index]] for r in g.alive})
        if t in CHECK and g.alive:
            b=g.board!=0; heads=np.array([(r.row,r.col) for r in g.riders]); alive=np.array([r.alive for r in g.riders])   # every rider, in seat order
            v=voronoi(b,heads,alive,k); m=v[alive].mean()
            for i in np.flatnonzero(alive): traj[i][t]=v[i]/m
    for i in range(k):
        tr=traj[i]; e=[tr[t] for t in (50,75,100,125) if t in tr]; l=[tr[t] for t in (200,225,250,275,300) if t in tr]
        peak=max(e) if e else np.nan; low=min(l) if l else np.nan
        rows.append((lu[i].split('agents.')[-1], res[i]['rank'], peak, low, tr.get(100,np.nan), tr.get(200,np.nan)))
print(sys.argv[1], len(glob.glob(sys.argv[1]+'/seed_*.json')), "games")
for arm in sorted({r[0] for r in rows}):
    R=[r for r in rows if r[0]==arm]; col=[r for r in R if r[2]>=1.0 and r[2]-r[3]>=0.6]; rest=[r for r in R if r not in col]
    print(f"  {arm:28s} seats {len(R):3d}  collapses {len(col):3d} ({len(col)/len(R):.0%})  place in collapse {np.mean([r[1] for r in col]) if col else float('nan'):.2f} vs rest {np.mean([r[1] for r in rest]) if rest else float('nan'):.2f}")
