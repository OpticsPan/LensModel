"""Uncertainty of a success-rate difference on matched physical sample IDs."""
import numpy as np
from scipy.stats import beta

BOOTSTRAP_SEED = 248338
BOOTSTRAP_REPS = 50000


def cp_bounds(k,n,alpha):
    low=0. if k==0 else float(beta.ppf(alpha/2,k,n-k+1))
    high=1. if k==n else float(beta.ppf(1-alpha/2,k+1,n-k))
    return low,high


def paired_difference(a,b):
    a,b=np.asarray(a,dtype=bool),np.asarray(b,dtype=bool)
    if a.shape!=b.shape or a.ndim!=1 or not a.size:
        raise ValueError("Empty or unpaired success flags")
    n=len(a)
    only_a=int(np.sum(a&~b))
    only_b=int(np.sum(~a&b))
    equal=n-only_a-only_b
    # Resampling an observed paired outcome is equivalent to resampling one of
    # the three paired differences -1, 0, +1. Only the two counts affect delta.
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    categoricals=rng.multinomial(n,np.array([only_a,only_b,equal])/n,size=BOOTSTRAP_REPS)
    bootstrap=(categoricals[:,0]-categoricals[:,1])*100./n
    interval=np.quantile(bootstrap,[.025,.975],method="linear").tolist()
    # A second, conservative interval stays informative when all pairs agree:
    # bound the two discordant-cell probabilities simultaneously (Bonferroni).
    la,ua=cp_bounds(only_a,n,.025)
    lb,ub=cp_bounds(only_b,n,.025)
    return dict(n=n,both_pass=int(np.sum(a&b)),both_fail=int(np.sum(~a&~b)),
                A_pass_B_fail=only_a,B_pass_A_fail=only_b,
                A_yield_pct=float(100*np.mean(a)),B_yield_pct=float(100*np.mean(b)),
                A_minus_B_yield_difference_pp=(only_a-only_b)*100./n,
                paired_bootstrap_CI95_pp=interval,conservative_paired_CI95_pp=[100*(la-ub),100*(ua-lb)],
                bootstrap_seed=BOOTSTRAP_SEED,bootstrap_replicates=BOOTSTRAP_REPS)
