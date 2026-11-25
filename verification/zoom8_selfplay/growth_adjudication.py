"""Independent final checks; tail rule frozen before formal returns were accessed.

Lower-tail influence intervals are asymptotic diagnostic intervals, not a
distribution-free safety certificate. Training seeds are fixed, deck clusters
are the independent units. Point-only adverse changes cannot establish FAIL.
"""
import numpy as np
from .score import interval

def tail_contrast(left,right):
    left,right=np.asarray(left),np.asarray(right)
    if left.shape!=right.shape or left.ndim!=4 or left.shape[:2]!=(3,3) or left.shape[-1]!=8:
        raise ValueError('paired seed/source/deck/seat arrays required')
    def influence(a):
        ordered=np.sort(a.ravel());mass=len(ordered)*.1;whole=int(mass)
        q=float(ordered[min(whole,len(ordered)-1)])
        point=(ordered[:whole].sum()+(mass-whole)*q)/mass
        clipped=np.minimum(a,q)
        return float(point),(clipped-clipped.mean())/.1,q
    la,li,lq=influence(left);ra,ri,rq=influence(right)
    clusters=(li-ri).mean(axis=(0,1,3))
    stats=interval(clusters)
    half=1.96*stats['se_bb100']/100
    return dict(delta_cvar10_bb=la-ra,ci95=[la-ra-half,la-ra+half],
        left_cvar10_bb=la,right_cvar10_bb=ra,left_quantile=lq,right_quantile=rq,
        deck_clusters=len(clusters),method='paired deck-cluster asymptotic lower-tail influence interval; conditional on fixed3seeds; atoms at quantile limit regularity')

def tail_decision(result):
    if result['ci95'][1]<0:return 'SIGNIFICANT_REGRESSION'
    if result['delta_cvar10_bb']<0:return 'UNRESOLVED_ADVERSE_POINT'
    return 'NO_OBSERVED_REGRESSION'

def audit_formal_arm(manifest,protocol,*,seed,stage,digest,frozen_digest,clusters,deck):
    if (manifest.get('seed')!=seed or manifest.get('profile',{}).get('seed')!=seed
        or manifest.get('completed_boundary')!=stage):raise ValueError('arm seed/stage identity mismatch')
    if digest!=frozen_digest:raise ValueError('manifest changed after final freeze')
    if protocol.get('consumed_sha256',{}).get(protocol.get('arm'))!=digest:
        raise ValueError('runtime consumed another manifest')
    if (protocol.get('deck_seed')!=deck or protocol.get('clusters_per_field')!=clusters
        or protocol.get('game')!=manifest.get('game') or protocol.get('sizing')!=manifest.get('sizing')):
        raise ValueError('runtime deck/rules/menu differs')
    return True
