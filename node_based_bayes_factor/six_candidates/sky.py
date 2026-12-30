from pathlib import Path
import csv, sys, hashlib, urllib.request
import numpy as np
import healpy as hp

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/'data/multi_peak_grbs'
sys.path.insert(0,str(DATA))
from localize_episodes import EPISODES, Trigdat, compute_episode_localization

def episode_maps(event):
    trigger, windows = EPISODES[event]
    with open(DATA/'episode_maps.csv') as f:
        row = next(r for r in csv.DictReader(f) if r['event']==event)
    path = HERE.parent/'gbm_data'/Path(row['input_file']).name
    if not path.exists():
        url = f'https://nasa-heasarc.s3.amazonaws.com/fermi/data/gbm/bursts/20{trigger[:2]}/bn{trigger}/current/{path.name}'
        content = urllib.request.urlopen(url, timeout=60).read()
        assert hashlib.sha256(content).hexdigest()==row['input_sha256']
        path.write_bytes(content)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row['input_sha256']
    trigdat = Trigdat.open(path)
    maps = []
    for i,(source,background) in enumerate(windows,1):
        loc, sky = compute_episode_localization(trigdat,source,background,event)
        p = np.maximum(sky.prob.astype(float).ravel(),0)
        maps.append(p/p.sum())
        best = loc['best']
        print(event,i,source, np.degrees([best['ra'],best['dec']]).round(2),
              'reliable',best.get('loc_reliable'), 'nchi2', best.get('nchi2'))
    return np.array(maps)

def modes(p):
    """Assign each HEALPix pixel to the maximum reached by steepest ascent."""
    idx = np.arange(len(p))
    neighbours = hp.get_all_neighbours(hp.npix2nside(len(p)),idx)
    neighbours = np.where(neighbours < 0,idx,neighbours)
    # Break equal-height ties consistently so a flat peak is counted once.
    candidates = np.vstack([idx,neighbours])
    height = p[candidates].max(axis=0)
    root = np.where(p[candidates]==height,candidates,len(p)).min(axis=0)
    while np.any(root[root]!=root):
        root = root[root]
    # Ignore numerical ripples below 0.01% of the peak.
    peaks = idx[(root==idx) & (p>=1e-4*p.max())]
    if len(peaks)==1:
        return [p]
    return [np.where(root==peak,p,0.) for peak in peaks]

def overlap(maps):
    p,q = maps
    assert p.shape==q.shape and np.allclose(maps.sum(axis=1),1)
    a,b = modes(p),modes(q)
    # Select the largest contribution to the integral BEFORE conditioning.
    weights = np.array([[u @ v for v in b] for u in a])
    i,j = np.unravel_index(weights.argmax(),weights.shape)
    if weights[i,j]<=0:
        raise ValueError('No common sky support')
    mass = np.array([a[i].sum(),b[j].sum()])
    selected = np.array([a[i],b[j]])/mass[:,None]
    assert np.allclose(selected.sum(axis=1),1)
    print('Resolved modes',len(a),len(b),'| retained probability',mass.round(5))
    print('Sky BF, full and selected',round(len(p)*(p @ q),4),
          round(len(p)*(selected[0] @ selected[1]),4))
    return len(p)*(selected[0] @ selected[1]),selected

def plot_maps(maps):
    import matplotlib.pyplot as plt
    nside = hp.npix2nside(maps.shape[1])
    ra,dec = hp.pix2ang(nside,(maps[0]*maps[1]).argmax(),lonlat=True)
    fig,ax = plt.subplots(figsize=(5.4,3.1),layout='constrained')
    x = np.linspace(ra+min(100,32/np.cos(np.radians(dec))),ra-min(100,32/np.cos(np.radians(dec))),450)
    y = np.linspace(max(-89.9,dec-24),min(89.9,dec+24),280)
    for i,(p,c) in enumerate(zip(maps,['#007873','#c45317']),1):
        order = np.argsort(-p)
        levels = p[order[np.searchsorted(np.cumsum(p[order]),[.9,.5])]]
        z = hp.get_interp_val(p,*np.meshgrid(x,y),lonlat=True)
        ax.contour(x,y,z,levels=levels,colors=c,linestyles=['--','-'])
        ax.plot([],[],color=c,label=f'Episode {i}')
    ax.set(xlim=(x[0],x[-1]),xlabel='RA (deg)',ylabel='Dec (deg)',title='50% (solid) and 90% (dashed) sky contours')
    ax.legend(frameon=False,fontsize=8)
    plt.show()
